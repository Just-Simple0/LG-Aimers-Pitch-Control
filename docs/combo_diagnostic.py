"""채택 후보 T3 / slow_lr / A1의 조합 상호작용 확인 진단.

측정 대상은 다음 세 config뿐이다.

* baseline: 재현성 확인용
* T3+slow_lr: Trackman T3 9개 집계 + LGB learning_rate=0.015
* T3+slow_lr+A1: 위 조합 + 피처 목록에서 pitcher_id/batter_id만 제외

T3 lookup 생성은 반드시 trackman_expand_diagnostic의 원본 구현을 import해
사용한다. 2022/2024 각 arm은 season < S만으로 GLOBAL_MEAN, lookup, Season
Decomposition을 새로 만들며, frame은 config 간 공유한다.

실행:
  .venv311/bin/python -u docs/combo_diagnostic.py > docs/combo.log 2>&1 &
"""

import argparse
import gc
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tenfold_stacking_diagnostic as tenfold  # noqa: E402
from tenfold_stacking_diagnostic import (  # noqa: E402
    DATA_DIR, ID_COL, TARGET, CAT_COLS, LGB_PARAMS, CB_PARAMS, kfold_oof,
)
from id_feature_diagnostic import PLAYER_IDS, score_raw  # noqa: E402
from trackman_expand_diagnostic import (  # noqa: E402
    build_variant_frame, make_season_context, split_frame,
)


BASELINE = "baseline"
T3_VARIANT = "T3_aggregates"
SLOW_LR = 0.015
LGB_BASE_CAP = 2000
LGB_SLOW_CAP = 4000
CB_BASE_CAP = 3000
HOLDOUT_SEASONS = [2022, 2024]
EXPECTED_BASELINE_2024 = 856.42
T3_REFERENCE_DIFF = {2022: 7.35, 2024: 19.28}

CONFIGS = {
    BASELINE: dict(use_t3=False, slow_lr=False, drop_ids=False),
    "T3+slow_lr": dict(use_t3=True, slow_lr=True, drop_ids=False),
    "T3+slow_lr+A1": dict(use_t3=True, slow_lr=True, drop_ids=True),
}


def make_model_frame(fe, base_features, holdout_season, drop_ids):
    """원본 split_frame를 쓰되 A1은 최종 모델 피처 목록에서만 ID를 뺀다."""
    features = list(base_features)
    if drop_ids:
        features = [c for c in features if c not in PLAYER_IDS]
    # fe 원본에는 pitcher_id/batter_id를 계속 둔다. SeasonDecompositionEncoder가
    # 이미 이 원본 frame을 필요로 하며, A1은 모델 입력 목록만 바꾸는 실험이다.
    return split_frame(fe, features, holdout_season), features


def run_config(name, spec, fe, base_features, holdout_season, n_splits):
    """한 config를 validation early-stop + 10-fold OOF stacking으로 측정한다."""
    t0 = time.time()
    frame, features = make_model_frame(
        fe, base_features, holdout_season, drop_ids=spec["drop_ids"]
    )
    X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = frame

    lgb_params = dict(LGB_PARAMS)
    lgb_cap = LGB_BASE_CAP
    if spec["slow_lr"]:
        lgb_params["learning_rate"] = SLOW_LR
        lgb_cap = LGB_SLOW_CAP

    m_lgb = lgb.LGBMClassifier(n_estimators=lgb_cap, **lgb_params)
    m_lgb.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_lgb = int(m_lgb.best_iteration_)

    # CB_PARAMS는 candidate 조합들에서도 현행 설정을 그대로 고정한다.
    m_cb = CatBoostClassifier(
        iterations=CB_BASE_CAP, early_stopping_rounds=50, **CB_PARAMS
    )
    m_cb.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_idx),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx),
        use_best_model=True,
    )
    best_cb = int(m_cb.get_best_iteration() + 1)

    p_lgb = m_lgb.predict_proba(X_va)[:, 1]
    p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
    lgb_solo, _ = score_raw(y_va, p_lgb)
    cb_solo, _ = score_raw(y_va, p_cb)

    # 공용 원본 kfold_oof는 tenfold 모듈 전역 LGB_PARAMS를 참조한다. 해당 호출
    # 동안에만 불변 복사본으로 교체하고 반드시 복원해 config 간 간섭을 막는다.
    original_lgb_params = tenfold.LGB_PARAMS
    try:
        tenfold.LGB_PARAMS = lgb_params
        lgb_oof, cb_oof, y_oof = kfold_oof(
            X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, n_splits=n_splits,
        )
    finally:
        tenfold.LGB_PARAMS = original_lgb_params

    stack = LogisticRegression().fit(np.column_stack([lgb_oof, cb_oof]), y_oof)
    p_final = stack.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]
    p_oof = stack.predict_proba(np.column_stack([lgb_oof, cb_oof]))[:, 1]
    score, brier = score_raw(y_va, p_final)
    oof_score, oof_brier = score_raw(y_oof, p_oof)
    pred_mean = float(p_final.mean())
    actual_mean = float(y_va.mean())
    elapsed_min = (time.time() - t0) / 60.0

    row = dict(
        config=name,
        holdout_season=holdout_season,
        n_features=len(features),
        lgb_iter=best_lgb,
        cb_iter=best_cb,
        lgb_solo=lgb_solo,
        cb_solo=cb_solo,
        score_raw=score,
        brier=brier,
        oof_score_raw=oof_score,
        oof_brier=oof_brier,
        pred_mean=pred_mean,
        actual_mean=actual_mean,
        bias=pred_mean - actual_mean,
        coef_lgb=float(stack.coef_[0][0]),
        coef_cb=float(stack.coef_[0][1]),
        intercept=float(stack.intercept_[0]),
        elapsed_min=elapsed_min,
    )
    print(
        f"  {name:<16} S={holdout_season} n_feat={len(features):3d} "
        f"lgb_it={best_lgb:4d} cb_it={best_cb:4d} "
        f"solo={lgb_solo:8.2f}/{cb_solo:8.2f} "
        f"stacked={score:9.2f} OOF={oof_score:9.2f} "
        f"bias={row['bias']:+.4f} :: {elapsed_min:.1f}분"
    )

    del frame, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, m_lgb, m_cb
    del lgb_oof, cb_oof, y_oof, stack, p_lgb, p_cb, p_final, p_oof
    gc.collect()
    return row


def add_comparisons(df):
    """기준선/T3 단독 대비 diff와 사전 등록 조합 판정을 결과에 명시한다."""
    scores = df.pivot(index="config", columns="holdout_season", values="score_raw")
    baseline = scores.loc[BASELINE]
    out = df.copy()
    out["diff_vs_baseline"] = out.apply(
        lambda r: r["score_raw"] - baseline.loc[r["holdout_season"]], axis=1
    )
    out["t3_reference_diff"] = out["holdout_season"].map(T3_REFERENCE_DIFF)
    out["diff_vs_t3_alone"] = out["diff_vs_baseline"] - out["t3_reference_diff"]
    return out


def decision_table(df):
    piv = df.pivot(index="config", columns="holdout_season", values="score_raw")
    baseline = piv.loc[BASELINE]
    rows = []
    for config in piv.index:
        diff = piv.loc[config] - baseline
        vs_t3 = pd.Series({s: diff.loc[s] - T3_REFERENCE_DIFF[s] for s in HOLDOUT_SEASONS})
        positive_both = bool((diff.loc[HOLDOUT_SEASONS] > 0).all())
        better_t3_both = bool((vs_t3.loc[HOLDOUT_SEASONS] > 0).all())
        rows.append(dict(
            config=config,
            score_2022=float(piv.loc[config, 2022]),
            score_2024=float(piv.loc[config, 2024]),
            diff_2022=float(diff.loc[2022]),
            diff_2024=float(diff.loc[2024]),
            diff_mean=float(diff.loc[HOLDOUT_SEASONS].mean()),
            diff_vs_t3_2022=float(vs_t3.loc[2022]),
            diff_vs_t3_2024=float(vs_t3.loc[2024]),
            criterion_a_baseline_positive_both=positive_both if config != BASELINE else True,
            criterion_b_better_than_t3_both=better_t3_both if config != BASELINE else False,
            criterion_c_2024_positive=bool(diff.loc[2024] > 0) if config != BASELINE else True,
            verdict=(
                "IMPLEMENT_CANDIDATE" if (config != BASELINE and positive_both and better_t3_both)
                else ("BASELINE" if config == BASELINE else "KEEP_SIMPLER_T3")
            ),
        ))
    return pd.DataFrame(rows)


def persist(rows, out_path):
    df = pd.DataFrame(rows)
    df = add_comparisons(df)
    df.to_csv(out_path, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--out", default="docs/combo_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]
    if seasons != HOLDOUT_SEASONS:
        raise ValueError("이 진단의 정상 arm은 정확히 2022,2024다.")
    if args.n_splits != 10:
        raise ValueError("현행 v15와 같은 n_splits=10만 허용한다.")

    t_all = time.time()
    print("=" * 82)
    print("T3 + slow_lr + A1 조합 상호작용 확인 (10-fold OOF + raw stacking)")
    print("config: baseline, T3+slow_lr, T3+slow_lr+A1")
    print("중단 가드: baseline@2024는 856.42(±0.01)를 반드시 재현해야 한다.")
    print("=" * 82)

    test_cols = pd.read_csv(
        os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0
    ).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
        usecols=features + [TARGET],
    )
    # T3 원본 모듈이 요구하는 모든 Trackman 열을 frame 생성에 넘긴다.
    from trackman_expand_diagnostic import TK_USECOLS  # noqa: E402
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=TK_USECOLS,
    )
    print(f"train={train.shape}, trackman={tk_raw.shape}, n_splits={args.n_splits}")

    rows = []

    # 재현 실패 시 모든 후보 학습을 피하기 위해 2024 baseline을 가장 먼저 실행한다.
    print(f"\n{'=' * 82}\n[arm S=2024] baseline 재현성 선검증\n{'=' * 82}")
    context_2024 = make_season_context(2024, train, tk_raw, features)
    fe_base, base_features, _ = build_variant_frame(context_2024, tk_raw, BASELINE)
    baseline_2024 = run_config(
        BASELINE, CONFIGS[BASELINE], fe_base, base_features, 2024, args.n_splits
    )
    rows.append(baseline_2024)
    persist(rows, args.out)
    if not np.isclose(baseline_2024["score_raw"], EXPECTED_BASELINE_2024, atol=0.01):
        raise RuntimeError(
            f"2024 baseline 재현 실패: got={baseline_2024['score_raw']:.2f}, "
            f"expected={EXPECTED_BASELINE_2024:.2f}; 나머지 config를 중단한다."
        )
    print(f"  재현성 통과: baseline@2024={baseline_2024['score_raw']:.2f}")
    del fe_base, base_features
    gc.collect()

    # 같은 arm의 T3 feature frame을 한 번만 만들어 slow_lr/A1 두 config가 공유한다.
    fe_t3, t3_features, _ = build_variant_frame(context_2024, tk_raw, T3_VARIANT)
    for name in ("T3+slow_lr", "T3+slow_lr+A1"):
        rows.append(run_config(name, CONFIGS[name], fe_t3, t3_features, 2024, args.n_splits))
        persist(rows, args.out)
    del fe_t3, t3_features, context_2024
    gc.collect()

    # 2022 arm도 baseline/T3 frame을 arm별 한 번씩 만들어 공유한다.
    print(f"\n{'=' * 82}\n[arm S=2022] season < 2022 학습 -> season == 2022 검증\n{'=' * 82}")
    context_2022 = make_season_context(2022, train, tk_raw, features)
    fe_base, base_features, _ = build_variant_frame(context_2022, tk_raw, BASELINE)
    rows.append(run_config(BASELINE, CONFIGS[BASELINE], fe_base, base_features, 2022, args.n_splits))
    persist(rows, args.out)
    del fe_base, base_features
    gc.collect()

    fe_t3, t3_features, _ = build_variant_frame(context_2022, tk_raw, T3_VARIANT)
    for name in ("T3+slow_lr", "T3+slow_lr+A1"):
        rows.append(run_config(name, CONFIGS[name], fe_t3, t3_features, 2022, args.n_splits))
        persist(rows, args.out)
    del fe_t3, t3_features, context_2022, train, tk_raw
    gc.collect()

    df = persist(rows, args.out)
    decisions = decision_table(df)
    print("\n" + "=" * 82)
    print("2-arm stacked score_raw / diff 판정")
    print("=" * 82)
    print(decisions.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\nOOF gate score_raw")
    print(df.pivot(index="config", columns="holdout_season", values="oof_score_raw").to_string(
        float_format=lambda x: f"{x:.2f}"
    ))
    print(f"\n총 소요: {(time.time() - t_all) / 60.0:.1f}분")
    print(f"결과 저장: {args.out}")


if __name__ == "__main__":
    main()
