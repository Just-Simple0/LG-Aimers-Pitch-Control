"""v25 — 비대칭 피처셋 스태킹 독립 진단.

가설:
  v21의 CatBoost는 110개 피처에 포화되어 있고 LightGBM에는 추가 흡수 여지가
  남아 있으므로, LGB arm에만 이미 측정된 확장 피처를 제공한다.

사전 등록 변형:
  asym_S1   : LGB = v21 110 + S1_reverse 3개, CB = v21 110
  asym_T4b  : LGB = v21 110 + T4b 3개, CB = v21 110
  asym_both : LGB = v21 110 + S1_reverse 3개 + T4b 3개, CB = v21 110

이번 실험은 비대칭 구조의 효과를 검증하므로 1단계 스크리닝을 사용하지 않고,
각 변형을 처음부터 10-fold OOF + LogisticRegression 스태킹까지 독립 실행한다.
기존 ``tenfold_stacking_diagnostic.kfold_oof``는 수정하지 않는다. 이 파일의
``kfold_oof_asym``만 LGB/CB 프레임의 컬럼 수가 달라도 동작하도록 확장한 원본이다.

안티리키지:
  * 홀드아웃 S마다 ``season < S`` 데이터로 build_frame/Trackman lookup/rate
    분해를 다시 만든다.
  * T4b lookup은 Trackman의 유효 카운트 셀만 사용하고 ``season < S``로 제한한다.
  * 2025 Trackman 데이터와 test.csv 내부 집계는 사용하지 않는다.

실행:
  .venv311/bin/python -u docs/asym_features_diagnostic.py \
      > docs/asym_features.log 2>&1 &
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
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from id_feature_diagnostic import score_raw  # noqa: E402
from season_decomp2_diagnostic import (  # noqa: E402
    RATE_SPECS,
    build_frame,
    make_rate_features,
)
from tenfold_stacking_diagnostic import (  # noqa: E402
    CAT_COLS,
    CB_PARAMS,
    DATA_DIR,
    ID_COL,
    LGB_PARAMS,
    TARGET,
    TK_KEYS,
)
from trackman_agg2_diagnostic import (  # noqa: E402
    T4B,
    T4B_EXTRA_AGGREGATES,
    make_variant_lookup,
    valid_count_mask,
)


BASELINE = "baseline"
VARIANTS = [BASELINE, "asym_S1", "asym_T4b", "asym_both"]
HOLDOUT_SEASONS = [2022, 2024]
N_SPLITS = 10

EXPECTED_BASELINE = {2022: 2430.82, 2024: 875.71}
EXPECTED_BASELINE_OOF = {2024: 2013.56}
BASELINE_TOL = 0.05

# season_decomp2_diagnostic의 S1_reverse를 그대로 호출하기 위한 사전 등록 키.
S1_RATE_KEYS = ["rev_p"]

# v21 프레임의 feature list는 build_frame()이 반환한 순서를 그대로 유지한다.
EXPECTED_BASE_FEATURES = 110

TK_USECOLS = [
    "season",
    *TK_KEYS,
    "pitch_type_group",
    "rel_speed",
    "spin_rate",
    "induced_vert_break",
    "horz_break",
    "extension",
    "rel_height",
    "rel_side",
    "zone_speed",
]


def kfold_oof_asym(
    X_lgb,
    X_cb,
    y,
    lgb_n_estimators,
    cb_iterations,
    cat_idx,
    n_splits=N_SPLITS,
    random_state=42,
):
    """LGB/CB가 서로 다른 feature frame을 사용하는 10-fold OOF 생성기.

    행 순서는 두 입력 프레임에서 동일해야 하지만 컬럼 수와 컬럼 목록은 달라도
    된다. 특히 cat_idx는 LGB frame이 아니라 X_cb frame의 위치로만 해석한다.
    모델 파라미터와 OOF 절차는 원본 ``kfold_oof``와 동일하게 유지한다.
    """
    if len(X_lgb) != len(X_cb) or len(X_lgb) != len(y):
        raise AssertionError("asymmetric OOF 입력의 행 수가 서로 다르다")
    if not (0 <= min(cat_idx, default=0)):
        raise AssertionError("cat_idx에 음수가 있다")
    if cat_idx and max(cat_idx) >= X_cb.shape[1]:
        raise AssertionError("cat_idx가 X_cb 컬럼 위치를 벗어났다")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X_lgb_r = X_lgb.reset_index(drop=True)
    X_cb_r = X_cb.reset_index(drop=True)
    y_r = y.reset_index(drop=True)

    lgb_oof = np.zeros(len(X_lgb_r), dtype=float)
    cb_oof = np.zeros(len(X_cb_r), dtype=float)
    for fold_i, (tr_idx, oof_idx) in enumerate(kf.split(X_lgb_r)):
        ft = time.time()

        m_lgb = lgb.LGBMClassifier(n_estimators=lgb_n_estimators, **LGB_PARAMS)
        m_lgb.fit(X_lgb_r.iloc[tr_idx], y_r.iloc[tr_idx])
        lgb_oof[oof_idx] = m_lgb.predict_proba(X_lgb_r.iloc[oof_idx])[:, 1]

        tp = Pool(X_cb_r.iloc[tr_idx], y_r.iloc[tr_idx], cat_features=cat_idx)
        m_cb = CatBoostClassifier(iterations=cb_iterations, **CB_PARAMS)
        m_cb.fit(tp)
        cb_oof[oof_idx] = m_cb.predict_proba(X_cb_r.iloc[oof_idx])[:, 1]

        print(
            f"    KFold {fold_i + 1}/{n_splits} :: "
            f"LGB {X_lgb.shape[1]}f / CB {X_cb.shape[1]}f :: "
            f"{time.time() - ft:.1f}s",
            flush=True,
        )
        del m_lgb, m_cb, tp
        gc.collect()

    return lgb_oof, cb_oof, y_r.to_numpy()


def make_t4b_extra_frame(sub, tk_raw, S):
    """홀드아웃 S용 T4b 3개 lookup 열을 sub 행 순서에 맞춰 만든다.

    ``make_variant_lookup``가 trackman_agg2의 T3 baseline과 t4b_extra 구현을
    재사용하므로 T4b 집계 정의를 이 파일에서 복제하지 않는다.
    """
    prior = tk_raw.loc[(tk_raw["season"] < S) & valid_count_mask(tk_raw)].copy()
    if prior.empty:
        raise AssertionError(f"S={S} 이전 유효 Trackman 행이 없다")
    if int(prior["season"].max()) >= S:
        raise AssertionError(f"T4b lookup에 홀드아웃 이후 시즌이 섞였다: S={S}")

    lookup = make_variant_lookup(prior, TK_KEYS, [T4B])
    lookup_cols = list(T4B_EXTRA_AGGREGATES)
    left = sub[TK_KEYS].copy()
    left["__row_number"] = np.arange(len(left), dtype=np.int64)
    right = lookup[TK_KEYS + lookup_cols].copy()
    for key in TK_KEYS:
        right[key] = right[key].astype(left[key].dtype)

    merged = left.merge(
        right,
        on=TK_KEYS,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    merged = merged.sort_values("__row_number", kind="stable")
    if not np.array_equal(
        merged["__row_number"].to_numpy(), np.arange(len(sub), dtype=np.int64)
    ):
        raise AssertionError("T4b lookup merge가 행 순서를 바꿨다")

    out = merged[lookup_cols].copy()
    out.index = sub.index
    missing = int(out.isna().all(axis=1).sum())
    print(
        f"  T4b extra lookup :: cells={lookup.groupby(TK_KEYS, sort=False).ngroups}/36 "
        f"rows={len(prior):,} all-missing-rows={missing:,}",
        flush=True,
    )
    return out


def make_context_extras(S, train, tk_raw, tr, va, sub_idx):
    """S1/T4b 확장 열을 한 번씩 만들고 모든 변형에서 재사용한다."""
    sub = train.loc[sub_idx]

    # RATE_SPECS를 통해 rev_p가 정확히 pitcher reverse rate인지 확인하고,
    # 실제 분해 계산은 season_decomp2_diagnostic.make_rate_features에 위임한다.
    rev_spec = RATE_SPECS["rev_p"]
    if rev_spec[:3] != (
        "pitcher_id",
        "asof_pitcher_n",
        "asof_pitcher_reverse_rate",
    ):
        raise AssertionError(f"rev_p RATE_SPECS가 예상과 다르다: {rev_spec}")
    s1_tr, s1_va = make_rate_features(tr, va, S1_RATE_KEYS, tr)
    s1 = pd.concat([s1_tr, s1_va], axis=0).loc[sub_idx]
    if len(s1.columns) != 3:
        raise AssertionError(f"S1_reverse 확장 열이 3개가 아니다: {list(s1.columns)}")

    t4b = make_t4b_extra_frame(sub, tk_raw, S)
    if list(t4b.columns) != list(T4B_EXTRA_AGGREGATES):
        raise AssertionError("T4b 확장 열 순서/정의가 trackman_agg2와 다르다")

    for name, frame in (("S1", s1), ("T4b", t4b)):
        if not frame.index.equals(sub_idx):
            raise AssertionError(f"{name} 확장 열의 행 인덱스가 v21 frame과 다르다")

    print(f"  asym extras :: S1={list(s1.columns)} | T4b={list(t4b.columns)}", flush=True)
    return {"S1": s1, "T4b": t4b}


def variant_extra(extras, variant):
    """변형별로 LGB에만 붙일 확장 열을 반환한다."""
    if variant == BASELINE:
        return pd.DataFrame(index=extras["S1"].index)
    if variant == "asym_S1":
        return extras["S1"]
    if variant == "asym_T4b":
        return extras["T4b"]
    if variant == "asym_both":
        return pd.concat([extras["S1"], extras["T4b"]], axis=1)
    raise ValueError(variant)


def run_variant(variant, fe, base_features, tr, va, sub_idx, extras, S, n_splits):
    """한 변형의 validation early stopping + 10-fold asymmetric OOF 실행."""
    t0 = time.time()
    extra = variant_extra(extras, variant)
    lgb_features = list(base_features) + list(extra.columns)
    cb_features = list(base_features)

    if len(base_features) != EXPECTED_BASE_FEATURES:
        raise AssertionError(
            f"v21 baseline feature 수가 {EXPECTED_BASE_FEATURES}가 아니다: {len(base_features)}"
        )
    if len(cb_features) != EXPECTED_BASE_FEATURES:
        raise AssertionError("CB arm은 v21 110 피처로 고정되어야 한다")
    if len(lgb_features) != EXPECTED_BASE_FEATURES + len(extra.columns):
        raise AssertionError("LGB 확장 피처 수가 예상과 다르다")
    if len(lgb_features) != len(set(lgb_features)):
        raise AssertionError("LGB feature list에 중복이 있다")

    X_lgb_all = fe[base_features].copy()
    if len(extra.columns):
        X_lgb_all = pd.concat([X_lgb_all, extra], axis=1)
    X_cb_all = fe[cb_features].copy()
    for c in CAT_COLS:
        X_lgb_all[c] = X_lgb_all[c].astype("category")
        X_cb_all[c] = X_cb_all[c].astype("category").astype(str)

    is_val = fe["season"].to_numpy() == S
    X_lgb_tr = X_lgb_all.loc[~is_val]
    X_lgb_va = X_lgb_all.loc[is_val]
    X_cb_tr = X_cb_all.loc[~is_val]
    X_cb_va = X_cb_all.loc[is_val]
    y_tr = fe.loc[~is_val, TARGET]
    y_va = fe.loc[is_val, TARGET]

    if not X_lgb_tr.index.equals(X_cb_tr.index) or not X_lgb_va.index.equals(X_cb_va.index):
        raise AssertionError("LGB/CB train 또는 validation 행 인덱스가 다르다")
    if not y_tr.index.equals(X_lgb_tr.index) or not y_va.index.equals(X_lgb_va.index):
        raise AssertionError("feature/target 행 인덱스가 다르다")

    # cat_idx는 반드시 CB 110-column frame 기준으로 계산한다.
    cat_idx = [cb_features.index(c) for c in CAT_COLS]
    if any(i >= X_cb_tr.shape[1] for i in cat_idx):
        raise AssertionError("CB 기준 cat_idx가 X_cb 컬럼 수를 벗어났다")

    print(
        f"  [{variant} @ S={S}] LGB features={len(lgb_features)} "
        f"CB features={len(cb_features)} extra={list(extra.columns) or 'none'}",
        flush=True,
    )

    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(
        X_lgb_tr,
        y_tr,
        eval_set=[(X_lgb_va, y_va)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_lgb = int(m_lgb.best_iteration_)

    m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(
        Pool(X_cb_tr, y_tr, cat_features=cat_idx),
        eval_set=Pool(X_cb_va, y_va, cat_features=cat_idx),
        use_best_model=True,
    )
    best_cb = int(m_cb.get_best_iteration() + 1)

    p_lgb = m_lgb.predict_proba(X_lgb_va)[:, 1]
    p_cb = m_cb.predict_proba(X_cb_va)[:, 1]
    lgb_solo, _ = score_raw(y_va, p_lgb)
    cb_solo, _ = score_raw(y_va, p_cb)

    print(
        f"    validation models :: lgb_it={best_lgb} cb_it={best_cb} "
        f"solo={lgb_solo:.2f}/{cb_solo:.2f}",
        flush=True,
    )

    lgb_oof, cb_oof, y_oof = kfold_oof_asym(
        X_lgb_tr,
        X_cb_tr,
        y_tr,
        best_lgb,
        best_cb,
        cat_idx,
        n_splits=n_splits,
    )
    stack = LogisticRegression().fit(np.column_stack([lgb_oof, cb_oof]), y_oof)
    p_final = stack.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]
    p_oof_stack = stack.predict_proba(np.column_stack([lgb_oof, cb_oof]))[:, 1]

    stacked, brier = score_raw(y_va, p_final)
    oof, oof_brier = score_raw(y_oof, p_oof_stack)
    pred_mean = float(p_final.mean())
    actual_mean = float(y_va.mean())
    elapsed_min = (time.time() - t0) / 60.0

    print(
        f"    {variant:<10} {len(lgb_features):3d}/{len(cb_features):3d}f "
        f"solo={lgb_solo:9.2f}/{cb_solo:9.2f} "
        f"stacked={stacked:9.2f} OOF={oof:9.2f} "
        f"bias={pred_mean - actual_mean:+.4f} "
        f"coef=({stack.coef_[0][0]:+.5f},{stack.coef_[0][1]:+.5f}) "
        f"intercept={stack.intercept_[0]:+.5f} elapsed={elapsed_min:.1f}분",
        flush=True,
    )

    row = {
        "holdout_season": int(S),
        "variant": variant,
        "lgb_features": int(len(lgb_features)),
        "cb_features": int(len(cb_features)),
        "extra_features": ",".join(extra.columns),
        "lgb_iter": best_lgb,
        "cb_iter": best_cb,
        "lgb_solo": float(lgb_solo),
        "cb_solo": float(cb_solo),
        "stacked": float(stacked),
        "oof": float(oof),
        "brier": float(brier),
        "oof_brier": float(oof_brier),
        "pred_mean": pred_mean,
        "actual_mean": actual_mean,
        "bias": pred_mean - actual_mean,
        "coef_lgb": float(stack.coef_[0][0]),
        "coef_cb": float(stack.coef_[0][1]),
        "intercept": float(stack.intercept_[0]),
        "elapsed_min": elapsed_min,
    }

    del (
        X_lgb_all,
        X_cb_all,
        X_lgb_tr,
        X_lgb_va,
        X_cb_tr,
        X_cb_va,
        y_tr,
        y_va,
        m_lgb,
        m_cb,
        lgb_oof,
        cb_oof,
        y_oof,
        stack,
        p_lgb,
        p_cb,
        p_final,
        p_oof_stack,
    )
    gc.collect()
    return row


def finalize_results(rows):
    """행별 baseline diff와 변형 독립 최종 판정을 붙인다."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    base = df.loc[df["variant"] == BASELINE].set_index("holdout_season")
    for col, out_col in (
        ("lgb_solo", "lgb_solo_diff_vs_baseline"),
        ("cb_solo", "cb_solo_diff_vs_baseline"),
        ("stacked", "stacked_diff_vs_baseline"),
        ("oof", "oof_diff_vs_baseline"),
    ):
        df[out_col] = df[col] - df["holdout_season"].map(base[col])

    stacked_diffs = df.loc[df["variant"] != BASELINE].groupby("variant")[
        "stacked_diff_vs_baseline"
    ]
    verdicts = {}
    mean_diffs = {}
    for variant, values in stacked_diffs:
        vals = values.to_numpy(dtype=float)
        mean_diffs[variant] = float(vals.mean())
        verdicts[variant] = "CANDIDATE" if bool((vals > 0).all() and vals.mean() >= 1.0) else "REJECT"
    verdicts[BASELINE] = "BASELINE"
    mean_diffs[BASELINE] = 0.0
    df["stacked_diff_mean"] = df["variant"].map(mean_diffs).fillna(0.0)
    df["verdict"] = df["variant"].map(verdicts)
    return df.sort_values(["variant", "holdout_season"]).reset_index(drop=True)


def write_results(rows, out_path):
    finalize_results(rows).to_csv(out_path, index=False)


def print_summary(df, elapsed_min):
    print("\n" + "=" * 110)
    print("v25 최종 요약 — 비대칭 피처셋 10-fold OOF 스태킹")
    print("=" * 110)

    stacked = df.pivot(index="variant", columns="holdout_season", values="stacked")
    stacked_diff = df.pivot(index="variant", columns="holdout_season", values="stacked_diff_vs_baseline")
    print("\nstacked score_raw")
    print(stacked.to_string(float_format=lambda x: f"{x:9.2f}"))
    print("\nbaseline 대비 stacked diff")
    print(stacked_diff.to_string(float_format=lambda x: f"{x:+9.2f}"))

    print("\n2-arm 상세 (LGB solo / CB solo / stacked / OOF)")
    detail = df[
        [
            "variant",
            "holdout_season",
            "lgb_features",
            "cb_features",
            "lgb_solo",
            "cb_solo",
            "stacked",
            "stacked_diff_vs_baseline",
            "oof",
            "bias",
            "coef_lgb",
            "coef_cb",
            "intercept",
            "verdict",
        ]
    ].copy()
    print(detail.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    print("\nOOF 게이트")
    print(df.pivot(index="variant", columns="holdout_season", values="oof").to_string(
        float_format=lambda x: f"{x:9.2f}"
    ))

    print("\n메타러너 계수 (baseline 대비 delta)")
    coef_cols = ["coef_lgb", "coef_cb", "intercept"]
    coef_base = df.loc[df["variant"] == BASELINE].set_index("holdout_season")
    for row in df.itertuples():
        if row.variant == BASELINE:
            print(
                f"  {row.variant:<10} S={row.holdout_season}: "
                f"coef=({row.coef_lgb:+.6f}, {row.coef_cb:+.6f}) "
                f"intercept={row.intercept:+.6f}"
            )
        else:
            b = coef_base.loc[row.holdout_season]
            print(
                f"  {row.variant:<10} S={row.holdout_season}: "
                f"coef=({row.coef_lgb:+.6f}, {row.coef_cb:+.6f}) "
                f"delta=({row.coef_lgb - b.coef_lgb:+.6f}, "
                f"{row.coef_cb - b.coef_cb:+.6f}, "
                f"{row.intercept - b.intercept:+.6f})"
            )

    print("\n독립 최종 판정: 2022/2024 stacked diff 모두 > 0 AND 평균 diff >= +1.0")
    for variant in VARIANTS:
        verdict = df.loc[df["variant"] == variant, "verdict"].iloc[0]
        mean_diff = df.loc[df["variant"] == variant, "stacked_diff_mean"].iloc[0]
        print(f"  {variant:<10} {verdict:<9} stacked_diff_mean={mean_diff:+.2f}")
    print(f"\n총 소요: {elapsed_min:.1f}분")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--out", default="docs/asym_features_results.csv")
    args = ap.parse_args()

    seasons = [int(x) for x in args.seasons.split(",")]
    if seasons != HOLDOUT_SEASONS:
        raise ValueError("v25는 2022,2024 두 홀드아웃만 사용한다(2023 제외).")
    if args.n_splits != N_SPLITS:
        raise ValueError(f"v25는 n_splits={N_SPLITS}만 사용한다.")

    t_all = time.time()
    print("=" * 110)
    print("v25 — asym features stacking (LGB 확장 / CatBoost v21 110피처 고정)")
    print(f"holdout={seasons} | variants={VARIANTS} | n_splits={args.n_splits}")
    print(f"baseline v21 재현 기준: {EXPECTED_BASELINE} (tol={BASELINE_TOL})")
    print(f"baseline OOF 참고 기준: {EXPECTED_BASELINE_OOF}")
    print("1단계 스크리닝 없음 / 각 변형 독립 실행 / argmax 선택 금지")
    print("Trackman cutoff=season<S / 2025 Trackman 금지 / test.csv 내부 집계 금지")
    print("=" * 110, flush=True)

    test_cols = pd.read_csv(
        os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0
    ).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train.csv"),
        encoding="utf-8-sig",
        usecols=features + [TARGET],
    )
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"),
        encoding="utf-8-sig",
        usecols=TK_USECOLS,
    )
    tk_seasons = set(tk_raw["season"].dropna().unique())
    if not tk_seasons.issubset(set(range(2019, 2025))):
        raise AssertionError(f"허용 범위 밖 Trackman season: {sorted(tk_seasons)}")
    if tk_raw["season"].max() >= 2025:
        raise AssertionError("2025 Trackman 데이터가 발견되었다")
    print(f"train={train.shape} | Trackman={tk_raw.shape} | seasons={sorted(tk_seasons)}", flush=True)

    rows = []
    for S in seasons:
        print(f"\n{'=' * 110}\n[공통 v21 프레임 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 110}", flush=True)
        # 요구사항의 baseline 경로: v21 110피처는 build_frame()에서 직접 얻는다.
        fe, base_features, tr, va, sub_idx = build_frame(S, train, tk_raw, features)
        if len(base_features) != EXPECTED_BASE_FEATURES:
            raise RuntimeError(
                f"build_frame v21 baseline 피처 수 불일치 @S={S}: "
                f"got={len(base_features)} expected={EXPECTED_BASE_FEATURES}"
            )
        extras = make_context_extras(S, train, tk_raw, tr, va, sub_idx)

        # baseline을 각 시즌의 첫 실행으로 두고, holdout score가 기준과 다르면
        # 나머지 변형을 실행하지 않는다.
        for variant in VARIANTS:
            row = run_variant(
                variant,
                fe,
                base_features,
                tr,
                va,
                sub_idx,
                extras,
                S,
                args.n_splits,
            )
            rows.append(row)
            write_results(rows, args.out)

            if variant == BASELINE:
                got = row["stacked"]
                expected = EXPECTED_BASELINE[S]
                ok = bool(np.isclose(got, expected, atol=BASELINE_TOL))
                print(
                    f"  baseline(v21) 재현 @S={S}: got={got:.4f} "
                    f"expected={expected:.2f} -> {'PASS' if ok else 'FAIL'}",
                    flush=True,
                )
                if not ok:
                    raise RuntimeError(
                        f"baseline 재현 실패 @S={S}: got={got:.4f}, "
                        f"expected={expected:.2f}. 즉시 중단."
                    )
                if S in EXPECTED_BASELINE_OOF:
                    oof_got = row["oof"]
                    oof_expected = EXPECTED_BASELINE_OOF[S]
                    print(
                        f"  baseline OOF 참고 @S={S}: got={oof_got:.4f} "
                        f"expected={oof_expected:.2f} "
                        f"-> {'MATCH' if np.isclose(oof_got, oof_expected, atol=BASELINE_TOL) else 'CHECK'}",
                        flush=True,
                    )

        del extras, fe, base_features, tr, va, sub_idx
        gc.collect()

    df = finalize_results(rows)
    df.to_csv(args.out, index=False)
    print_summary(df, (time.time() - t_all) / 60.0)
    print(f"결과 저장: {args.out}")
    print("=" * 110, flush=True)


if __name__ == "__main__":
    main()
