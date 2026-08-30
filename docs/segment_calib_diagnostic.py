"""v27 — v21 스태킹 확률의 행 독립 구간별 재보정 진단.

보정기는 각 rolling holdout arm에서 ``season < S`` 학습행의 10-fold OOF
스태킹 예측만 본다. 따라서 validation target, validation 예측, 또는 test.csv의
다른 행을 이용해 셀/경계를 만들지 않는다. 베이스 모델과 OOF는 arm별로 정확히
한 번만 학습하고, 네 사전 등록 보정기는 그 공통 예측 위에서만 비교한다.

실행:
  .venv311/bin/python -u docs/segment_calib_diagnostic.py \
      > docs/segment_calib.log 2>&1 &
"""

import argparse
import gc
import os
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from id_feature_diagnostic import score_raw  # noqa: E402
from season_decomp2_diagnostic import build_frame  # noqa: E402 -- v21 baseline frame
from tenfold_stacking_diagnostic import (  # noqa: E402
    CAT_COLS,
    CB_PARAMS,
    DATA_DIR,
    ID_COL,
    LGB_PARAMS,
    TARGET,
    TK_KEYS,
    kfold_oof,
)


BASELINE = "baseline"
VARIANTS = ("seg_count", "seg_count_outs", "seg_pbin", "seg_count_pbin")
HOLDOUT_SEASONS = (2022, 2024)
N_SPLITS = 10
SHRINK_K = 200.0
EXPECTED_BASELINE = {2022: 2430.82, 2024: 875.71}
REPRO_TOL = 0.05


def _count_code(frame):
    """(balls, strikes)의 고정 12-cell 코드. 행 자체 컬럼만 사용한다."""
    balls = frame["balls_before"].to_numpy(dtype=np.int64)
    strikes = frame["strikes_before"].to_numpy(dtype=np.int64)
    if not ((0 <= balls).all() and (balls <= 3).all() and
            (0 <= strikes).all() and (strikes <= 2).all()):
        raise AssertionError("balls/strikes가 12-cell 정의 범위를 벗어났다")
    return balls * 3 + strikes


def _count_outs_code(frame):
    """(balls, strikes, outs)의 고정 36-cell 코드. 행 자체 컬럼만 사용한다."""
    count = _count_code(frame)
    outs = frame["outs_before"].to_numpy(dtype=np.int64)
    if not ((0 <= outs).all() and (outs <= 2).all()):
        raise AssertionError("outs가 36-cell 정의 범위를 벗어났다")
    return count * 3 + outs


def _pbin_code(p, edges):
    """OOF에서 고정한 분위 경계로 한 행의 확률만 binning한다."""
    return np.searchsorted(edges[1:-1], np.asarray(p, dtype=float), side="right")


def make_segment_labels(variant, train_frame, val_frame, p_oof, p_val):
    """OOF로만 p-bin 경계를 fit하고 train/validation 셀 코드를 반환한다.

    반환되는 모든 코드가 고정 유한 범위의 정수라서, validation/test에서 타 행의
    분포를 집계하지 않는다. p-bin도 해당 행의 model probability 하나만 본다.
    """
    if variant == "seg_count":
        return _count_code(train_frame), _count_code(val_frame), 12, None
    if variant == "seg_count_outs":
        return _count_outs_code(train_frame), _count_outs_code(val_frame), 36, None

    bins = 20 if variant == "seg_pbin" else 10
    edges = np.quantile(np.asarray(p_oof, dtype=float), np.linspace(0.0, 1.0, bins + 1))
    if np.unique(edges).size != edges.size:
        raise RuntimeError(f"{variant}: OOF 확률 분위 경계가 중복되어 {bins}개 bin을 만들 수 없다")
    train_bin = _pbin_code(p_oof, edges)
    val_bin = _pbin_code(p_val, edges)
    if variant == "seg_pbin":
        return train_bin, val_bin, 20, edges
    if variant == "seg_count_pbin":
        return _count_code(train_frame) * 10 + train_bin, _count_code(val_frame) * 10 + val_bin, 120, edges
    raise ValueError(f"unknown variant: {variant}")


def fit_shrunk_shifts(labels, p, y, n_cells):
    """OOF 셀 평균 잔차를 k=200으로 0에 수축해 확률공간 이동량을 fit한다."""
    labels = np.asarray(labels, dtype=np.int64)
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(labels) != len(p) or len(p) != len(y):
        raise AssertionError("보정기 입력 길이가 다르다")
    if labels.min() < 0 or labels.max() >= n_cells:
        raise AssertionError("셀 코드가 선언된 셀 수 범위를 벗어났다")

    n = np.bincount(labels, minlength=n_cells).astype(float)
    sum_y = np.bincount(labels, weights=y, minlength=n_cells)
    sum_p = np.bincount(labels, weights=p, minlength=n_cells)
    raw_shift = np.divide(sum_y - sum_p, n, out=np.zeros(n_cells, dtype=float), where=n > 0)
    shift = n / (n + SHRINK_K) * raw_shift
    return shift, n, raw_shift


def apply_shifts(p, labels, shifts):
    """행별 셀 이동을 적용하고 공식 요구대로 [0, 1]로 clip한다."""
    return np.clip(np.asarray(p, dtype=float) + shifts[np.asarray(labels, dtype=np.int64)], 0.0, 1.0)


def run_arm(S, train, tk_raw, features, n_splits):
    """v21 baseline/OOF를 한 번 만들고 네 보정기를 재학습 없이 평가한다."""
    t0 = time.time()
    print(f"\n{'=' * 108}\n[arm S={S}] season < {S} train -> season == {S} validation\n{'=' * 108}", flush=True)
    fe, base_features, _tr_raw, _va_raw, _sub_idx = build_frame(S, train, tk_raw, features)
    if len(base_features) != 110:
        raise AssertionError(f"v21 baseline feature 수 불일치: {len(base_features)} != 110")

    is_val = fe["season"].to_numpy() == S
    train_frame = fe.loc[~is_val]
    val_frame = fe.loc[is_val]
    X_all = fe[base_features].copy()
    for col in CAT_COLS:
        X_all[col] = X_all[col].astype("category")
    X_tr, X_va = X_all.loc[~is_val], X_all.loc[is_val]
    y_tr = train_frame[TARGET]
    y_va = val_frame[TARGET]
    cat_idx = [base_features.index(col) for col in CAT_COLS]
    X_tr_cb, X_va_cb = X_tr.copy(), X_va.copy()
    for col in CAT_COLS:
        X_tr_cb[col] = X_tr_cb[col].astype(str)
        X_va_cb[col] = X_va_cb[col].astype(str)

    # Validation은 early stopping iteration 선택에만 사용한다. 보정기는 아래 OOF만 본다.
    model_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    model_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    best_lgb = int(model_lgb.best_iteration_)
    model_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    model_cb.fit(Pool(X_tr_cb, y_tr, cat_features=cat_idx),
                 eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True)
    best_cb = int(model_cb.get_best_iteration() + 1)
    p_lgb = model_lgb.predict_proba(X_va)[:, 1]
    p_cb = model_cb.predict_proba(X_va_cb)[:, 1]

    print(f"  v21 base fit :: LGB={best_lgb} trees, CB={best_cb} trees; 10-fold OOF 시작", flush=True)
    lgb_oof, cb_oof, y_oof = kfold_oof(
        X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, n_splits=n_splits
    )
    stack = LogisticRegression().fit(np.column_stack([lgb_oof, cb_oof]), y_oof)
    p_oof = stack.predict_proba(np.column_stack([lgb_oof, cb_oof]))[:, 1]
    p_val = stack.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]
    baseline_score, baseline_brier = score_raw(y_va, p_val)
    baseline_oof_score, baseline_oof_brier = score_raw(y_oof, p_oof)
    baseline_bias = float(p_val.mean() - y_va.mean())
    baseline_oof_bias = float(p_oof.mean() - y_oof.mean())

    expected = EXPECTED_BASELINE[S]
    if abs(baseline_score - expected) > REPRO_TOL:
        raise RuntimeError(
            f"baseline 재현 실패 @S={S}: got={baseline_score:.4f}, expected={expected:.2f}; 즉시 중단"
        )
    print(
        f"  baseline(v21) 재현 PASS :: holdout={baseline_score:.4f} (expected={expected:.2f}), "
        f"OOF={baseline_oof_score:.4f}, bias={baseline_bias:+.6f}",
        flush=True,
    )

    rows = [dict(
        holdout_season=S, variant=BASELINE, nominal_cells=0, observed_oof_cells=0,
        lgb_iter=best_lgb, cb_iter=best_cb,
        baseline_score=baseline_score, calibrated_score=baseline_score, holdout_gain=0.0,
        baseline_oof_score=baseline_oof_score, calibrated_oof_score=baseline_oof_score, oof_gain=0.0,
        baseline_brier=baseline_brier, calibrated_brier=baseline_brier,
        bias=baseline_bias, baseline_bias=baseline_bias,
        oof_bias=baseline_oof_bias, baseline_oof_bias=baseline_oof_bias,
        mean_abs_shift=0.0, max_abs_shift=0.0, elapsed_min=(time.time() - t0) / 60,
    )]

    for variant in VARIANTS:
        label_oof, label_val, nominal_cells, edges = make_segment_labels(
            variant, train_frame, val_frame, p_oof, p_val
        )
        shifts, n_by_cell, raw_shifts = fit_shrunk_shifts(label_oof, p_oof, y_oof, nominal_cells)
        p_oof_cal = apply_shifts(p_oof, label_oof, shifts)
        p_val_cal = apply_shifts(p_val, label_val, shifts)
        calibrated_oof_score, _ = score_raw(y_oof, p_oof_cal)
        calibrated_score, calibrated_brier = score_raw(y_va, p_val_cal)
        row = dict(
            holdout_season=S, variant=variant, nominal_cells=nominal_cells,
            observed_oof_cells=int((n_by_cell > 0).sum()), lgb_iter=best_lgb, cb_iter=best_cb,
            baseline_score=baseline_score, calibrated_score=calibrated_score,
            holdout_gain=calibrated_score - baseline_score,
            baseline_oof_score=baseline_oof_score, calibrated_oof_score=calibrated_oof_score,
            oof_gain=calibrated_oof_score - baseline_oof_score,
            baseline_brier=baseline_brier, calibrated_brier=calibrated_brier,
            bias=float(p_val_cal.mean() - y_va.mean()), baseline_bias=baseline_bias,
            oof_bias=float(p_oof_cal.mean() - y_oof.mean()), baseline_oof_bias=baseline_oof_bias,
            mean_abs_shift=float(np.average(np.abs(shifts), weights=n_by_cell)),
            max_abs_shift=float(np.abs(shifts).max()), elapsed_min=(time.time() - t0) / 60,
        )
        rows.append(row)
        edge_note = "" if edges is None else f" pbin=[{edges[0]:.4f},{edges[-1]:.4f}]"
        print(
            f"  {variant:<16} cells={row['observed_oof_cells']:3d}/{nominal_cells:3d} "
            f"holdout={row['holdout_gain']:+8.3f} OOF={row['oof_gain']:+8.3f} "
            f"bias={row['bias']:+.6f} shift|mean/max|={row['mean_abs_shift']:.5f}/{row['max_abs_shift']:.5f}"
            f"{edge_note}",
            flush=True,
        )

    del X_all, X_tr, X_va, X_tr_cb, X_va_cb, model_lgb, model_cb
    gc.collect()
    print(f"  arm S={S} 완료 :: {(time.time() - t0) / 60:.1f}분", flush=True)
    return rows


def print_summary(df):
    """사전 등록된 independent gate와 OOF-vs-holdout 괴리를 표로 출력한다."""
    work = df[df["variant"] != BASELINE].copy()
    hold = work.pivot(index="variant", columns="holdout_season", values="holdout_gain")
    oof = work.pivot(index="variant", columns="holdout_season", values="oof_gain")
    bias = work.pivot(index="variant", columns="holdout_season", values="bias")
    cells = work.pivot(index="variant", columns="holdout_season", values="observed_oof_cells")
    out = pd.DataFrame(index=list(VARIANTS))
    for S in HOLDOUT_SEASONS:
        out[f"holdout_{S}"] = hold[S]
        out[f"oof_{S}"] = oof[S]
        out[f"gap_{S}"] = oof[S] - hold[S]
        out[f"cells_{S}"] = cells[S].astype(int)
        out[f"bias_{S}"] = bias[S]
    out["holdout_mean"] = hold.loc[list(VARIANTS), list(HOLDOUT_SEASONS)].mean(axis=1)
    out["oof_mean"] = oof.loc[list(VARIANTS), list(HOLDOUT_SEASONS)].mean(axis=1)
    out["gap_mean"] = out["oof_mean"] - out["holdout_mean"]
    out["decision"] = np.where(
        (hold.loc[list(VARIANTS), list(HOLDOUT_SEASONS)] > 0).all(axis=1)
        & (out["holdout_mean"] >= 1.0),
        "CANDIDATE", "REJECT",
    )
    print(f"\n{'=' * 108}\nsegment recalibration: baseline 대비 score_raw 이득 / OOF 자기 자신 이득\n{'=' * 108}")
    print(out.to_string(float_format=lambda x: f"{x:+9.3f}"))
    print("\n해석: gap = OOF self-gain - holdout gain. 큰 양수 gap은 OOF 내 보정 과적합 신호다.")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", default="2022,2024")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--out", default="docs/segment_calib_results.csv")
    args = parser.parse_args()
    seasons = tuple(int(s) for s in args.seasons.split(","))
    if seasons != HOLDOUT_SEASONS:
        raise ValueError(f"이 사전 등록 진단은 holdout {HOLDOUT_SEASONS}만 허용한다: {seasons}")
    if args.n_splits != N_SPLITS:
        raise ValueError(f"이 사전 등록 진단은 n_splits={N_SPLITS} 고정이다")

    start = time.time()
    print("=" * 108)
    print("v27 — 구간별 재보정 (segment recalibration), v21 baseline 위")
    print(f"holdout={list(seasons)} | n_splits={args.n_splits} | shrink k={SHRINK_K:g}")
    print(f"variants={list(VARIANTS)} | baseline expected={EXPECTED_BASELINE}, tol={REPRO_TOL}")
    print("보정기는 OOF p/y와 행 독립 segment label만 fit; validation은 적용/평가만; argmax 선택 금지")
    print("=" * 108, flush=True)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig", usecols=features + [TARGET])
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season", *TK_KEYS, "pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed",
                 "rel_height", "rel_side"],
    )
    print(f"train={train.shape}, trackman={tk_raw.shape}", flush=True)

    rows = []
    for S in seasons:
        rows.extend(run_arm(S, train, tk_raw, features, args.n_splits))
    df = pd.DataFrame(rows)
    summary = print_summary(df)
    decision_map = summary["decision"].to_dict()
    df["decision"] = df["variant"].map(decision_map).fillna("BASELINE")
    df.to_csv(args.out, index=False)
    print(f"\n채택 후보: {', '.join(summary.index[summary.decision == 'CANDIDATE']) or '없음 — 전부 기각'}")
    print(f"총 소요: {(time.time() - start) / 60:.1f}분 | 결과 저장: {args.out}")


if __name__ == "__main__":
    main()
