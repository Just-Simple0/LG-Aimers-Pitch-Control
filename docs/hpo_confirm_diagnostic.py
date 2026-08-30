"""HPO 스크리닝 통과 LightGBM config의 전체 파이프라인 확인.

가설:
  베이스 모델 단독 2-arm 스크리닝을 통과한 ``lgb_slow_lr`` 및
  ``lgb_capacity_dn``이 현행 v15의 10-fold OOF + 로지스틱 회귀 메타러너
  스태킹까지 포함한 전체 파이프라인에서도 개선을 유지한다. 두 가설이 바꾸는
  파라미터가 겹치지 않으므로 결합 config도 별도 가설로 함께 검증한다.

게이트:
  각 config는 2022 및 2024 홀드아웃에서 모두 baseline보다 ``score_raw``가
  양수이고, 두 arm 평균 diff가 +1.0 이상일 때만 CANDIDATE다. 여러 config 중
  최고점을 고르지 않으며, 각 config를 독립적으로 판정한다. 결합 config는
  스크리닝 미통과 신규 가설이므로 이 게이트를 스스로 통과해야 한다.

기각 기준:
  어느 한 arm이라도 baseline 대비 0 이하이거나, 2-arm 평균 diff가 +1.0 미만이면
  REJECT. 2023은 이미 베이스 모델 붕괴가 확인된 arm이므로 사용하지 않는다.

재현성 / 누수 방지:
  ``build_season_frame`` 및 ``score_raw``는 id_feature_diagnostic에서 직접
  import하고, 그 밖의 공용 파이프라인 요소는 tenfold_stacking_diagnostic에서
  직접 import한다. 특히 build_season_frame(S)는 season < S 정보만으로
  GLOBAL_MEAN, tk lookup, SeasonDecompositionEncoder를 매 arm 재생성한다.

한계:
  config별 early stopping이 해당 홀드아웃을 보므로 절대 점수는 낙관적이다.
  다만 baseline을 포함한 모든 config에 동일하게 적용되므로 config 간 상대 비교에만
  사용한다. 이는 main 학습의 2024 early-stopping 라운드 고정 재사용과 같은 프로토콜이다.

사용법:
  .venv311/bin/python -u docs/hpo_confirm_diagnostic.py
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
    DATA_DIR, ID_COL, TARGET, CAT_COLS, TK_KEYS, LGB_PARAMS, CB_PARAMS, kfold_oof,
)
from id_feature_diagnostic import build_season_frame, score_raw  # noqa: E402


BASELINE = "baseline"
LGB_BASE_CAP = 2000
CB_BASE_CAP = 3000

# 사전 등록한 확인 대상: CB는 스크리닝에서 현행값이 최적임이 확인되어 고정한다.
CONFIGS = {
    "baseline": dict(),
    "lgb_slow_lr": dict(learning_rate=0.015, _cap=4000),
    "lgb_capacity_dn": dict(num_leaves=31, min_child_samples=400, reg_lambda=5.0),
    "lgb_slow_lr+lgb_capacity_dn": dict(
        learning_rate=0.015, num_leaves=31, min_child_samples=400,
        reg_lambda=5.0, _cap=4000,
    ),
}


def split_frame(fe, base_features, holdout_season):
    """공통 season frame을 config별 모델 입력으로만 나눈다."""
    X_all = fe[base_features].copy()
    for c in CAT_COLS:
        X_all[c] = X_all[c].astype("category")

    is_val = fe["season"].to_numpy() == holdout_season
    X_tr, X_va = X_all.loc[~is_val], X_all.loc[is_val]
    y_tr, y_va = fe.loc[~is_val, TARGET], fe.loc[is_val, TARGET]

    cat_idx = [base_features.index(c) for c in CAT_COLS]
    X_tr_cb, X_va_cb = X_tr.copy(), X_va.copy()
    for c in CAT_COLS:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
    return X_all, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx


def run_config(name, overrides, frame, n_splits):
    """한 config를 early stopping, 공용 OOF, 로지스틱 스태킹까지 실행한다.

    tenfold.kfold_oof()는 원본 공용 함수라 LGB_PARAMS를 모듈 전역으로 참조한다.
    복붙으로 이를 바꾸지 않고, 호출 동안에만 해당 config의 불변 복사본으로 바꾼 뒤
    finally에서 원래 객체를 복구한다. CB_PARAMS는 모든 config에서 현행값 그대로다.
    """
    t0 = time.time()
    over = dict(overrides)
    lgb_cap = int(over.pop("_cap", LGB_BASE_CAP))
    lgb_params = {**LGB_PARAMS, **over}
    (X_all, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx) = frame

    m_lgb = lgb.LGBMClassifier(n_estimators=lgb_cap, **lgb_params)
    m_lgb.fit(
        X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_lgb = int(m_lgb.best_iteration_)

    m_cb = CatBoostClassifier(iterations=CB_BASE_CAP, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_idx),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True,
    )
    best_cb = int(m_cb.get_best_iteration() + 1)  # CatBoost는 0-based index를 돌려준다.

    p_lgb = m_lgb.predict_proba(X_va)[:, 1]
    p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
    lgb_solo, _ = score_raw(y_va, p_lgb)
    cb_solo, _ = score_raw(y_va, p_cb)

    # 원본 kfold_oof()를 그대로 사용하되, 그 내부 LGB 학습에만 사전 등록 config를 적용.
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
    score, brier = score_raw(y_va, p_final)
    pred_mean = float(p_final.mean())
    actual_mean = float(y_va.mean())
    elapsed_min = (time.time() - t0) / 60.0

    row = dict(
        config=name, n_features=len(X_all.columns), lgb_iter=best_lgb, cb_iter=best_cb,
        lgb_solo=lgb_solo, cb_solo=cb_solo, score_raw=score, brier=brier,
        pred_mean=pred_mean, actual_mean=actual_mean, bias=pred_mean - actual_mean,
        coef_lgb=float(stack.coef_[0][0]), coef_cb=float(stack.coef_[0][1]),
        intercept=float(stack.intercept_[0]), elapsed_min=elapsed_min,
    )
    print(f"    {name:<30} lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
          f"  solo(lgb/cb)={lgb_solo:8.2f}/{cb_solo:8.2f}"
          f"  stacked={score:9.2f} bias={row['bias']:+.4f} :: {elapsed_min:.1f}분")

    del m_lgb, m_cb, lgb_oof, cb_oof, y_oof, stack, p_lgb, p_cb, p_final
    gc.collect()
    return row


def decide(df):
    """사전 등록 gate: 두 arm 모두 양수 AND 평균 diff >= +1.0."""
    scores = df.pivot(index="config", columns="holdout_season", values="score_raw")
    diff = scores.subtract(scores.loc[BASELINE], axis=1)
    rows = []
    for config in scores.index:
        d = diff.loc[config]
        passed = config != BASELINE and bool((d > 0).all()) and float(d.mean()) >= 1.0
        rows.append(dict(
            config=config,
            score_2022=float(scores.loc[config, 2022]),
            score_2024=float(scores.loc[config, 2024]),
            diff_2022=float(d[2022]), diff_2024=float(d[2024]),
            diff_mean=float(d.mean()),
            verdict=("CANDIDATE" if passed else ("BASELINE" if config == BASELINE else "REJECT")),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--out", default="docs/hpo_confirm_results.csv")
    args = ap.parse_args()
    seasons = [int(x) for x in args.seasons.split(",")]
    if seasons != [2022, 2024]:
        raise ValueError("이 확인 실험은 정상 arm 2022,2024만 사용한다.")

    t_all = time.time()
    print("=" * 78)
    print("HPO 스크리닝 통과 config — 전체 파이프라인 확인")
    print(f"홀드아웃 {seasons} | config {list(CONFIGS)} | n_splits={args.n_splits}")
    print("게이트: 양쪽 arm diff > 0 AND 2-arm 평균 diff >= +1.0 (argmax 선택 금지)")
    print("2024 baseline 재현 기준: 10-fold=856.42 / 5-fold=856.56; 불일치 시 즉시 중단")
    print("=" * 78)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                        usecols=features + [TARGET])
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed"],
    )

    results = []
    for S in seasons:
        print(f"\n{'=' * 78}\n[홀드아웃 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 78}")
        # arm별 한 번만 만든 season-safe 프레임을 네 config가 공유한다.
        fe, base_features = build_season_frame(S, train, tk_raw, features)
        frame = split_frame(fe, base_features, S)

        # S=2024에서는 baseline을 반드시 먼저 실행해 하네스 재현성을 선검증한다.
        names = [BASELINE] + [n for n in CONFIGS if n != BASELINE]
        for name in names:
            row = run_config(name, CONFIGS[name], frame, args.n_splits)
            row["holdout_season"] = S
            results.append(row)
            if S == 2024 and name == BASELINE:
                expected = 856.42 if args.n_splits == 10 else (856.56 if args.n_splits == 5 else None)
                if expected is not None and not np.isclose(row["score_raw"], expected, atol=0.01):
                    raise RuntimeError(
                        f"2024 baseline 재현 실패: got={row['score_raw']:.2f}, expected={expected:.2f}. "
                        "원인 확인 전 나머지 config를 실행하지 않는다."
                    )
                print(f"  재현성 통과: baseline@2024={row['score_raw']:.2f} (기준 {expected:.2f})")

        del frame, fe
        gc.collect()

    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)
    verdict = decide(df)

    print("\n" + "=" * 78)
    print("전체 파이프라인 스태킹 score_raw 및 baseline 대비 diff")
    print("=" * 78)
    print(verdict.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\n한계: config별 홀드아웃 early stopping 때문에 절대 점수는 낙관적이며, 상대 비교에만 사용.")
    print(f"총 소요: {(time.time() - t_all) / 60.0:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
