"""pitcher_id / batter_id 수치형 투입 ablation — 롤링 홀드아웃 격리 진단.

배경:
  FEATURES는 test.csv 헤더로 결정되므로 `pitcher_id`(792종, 값 20700~24633)와
  `batter_id`(830종)가 **원본 정수 그대로** 모델에 들어간다. 이 둘은 CAT_COLS
  (top_bottom / game_type / base_state)에 없어서 LightGBM/CatBoost 모두 이 값을
  **연속형 수치로 취급하고 크기 기준으로 분기**한다. 익명화 ID의 숫자 크기에는
  서수적 의미가 전혀 없으므로, 이 분기는 잘해야 무의미하고 나쁘면 스퓨리어스
  과적합이다. 이 프로젝트에서 한 번도 검증된 적이 없다.

  선수 정체성 정보는 이미 asof_*(성적 이력)와 v14 Season Decomposition으로
  들어가 있으므로, 원본 ID는 중복이거나 노이즈일 가능성이 있다.

비교할 변형:
  A0_baseline    현행 main — ID 4종 전부 수치형 (101 피처)
  A1_drop_ids    pitcher_id / batter_id 제거 (99 피처)
  A2_cat_ids     pitcher_id / batter_id 를 범주형으로 선언
                 (LightGBM: category dtype / CatBoost: cat_features)

  A2는 사실상 선수 단위 target statistics다 — CatBoost의 ordered TS는 fold 내부에서
  계산되므로 리크가 아니며, LightGBM도 gradient 통계 기반이라 마찬가지다.

게이트:
  season_drift_diagnostic.py 에서 확립한 롤링 홀드아웃을 재사용한다.
  단 **2023 arm은 베이스 모델 자체가 붕괴한다**(레벨 시프트 -0.029로 early stopping이
  16트리에서 멈춰 판별력 상실, unclipped V0 = -1064.59). 따라서
    - 주 판정: 정상 arm(2022, 2024)의 평균
    - 2023: 참고용 스트레스 케이스로 별도 보고(판정에 미사용)
  점수는 항상 클리핑 없는 score_raw 로 비교한다.

  채택 후보 조건 (둘 다):
    (1) 정상 arm 평균이 A0 대비 +1.0점 이상
    (2) 2024 단독이 A0 대비 -0.5점 이상

주의 — 배포 시 고려사항(이 진단의 범위 밖):
  A2를 채택하면 2025 test.csv 에 학습 때 없던 신규 선수 ID가 등장할 수 있다.
  LightGBM/CatBoost 모두 미지 범주를 처리하지만, 실제 채택 전에는 그 경로를
  별도로 확인해야 한다.

사용법:
  .venv311/bin/python -u docs/id_feature_diagnostic.py [--seasons 2022,2023,2024]
                                                       [--n-splits 5]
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
from tenfold_stacking_diagnostic import (  # noqa: E402
    DATA_DIR,
    ID_COL,
    TARGET,
    CAT_COLS,
    TK_KEYS,
    LGB_PARAMS,
    CB_PARAMS,
    SeasonDecompositionEncoder,
    make_temporal_season_features,
    make_tk_lookup,
    build_features,
    kfold_oof,
)

BASELINE = "A0_baseline"
PLAYER_IDS = ["pitcher_id", "batter_id"]
DEGENERATE_SEASONS = {2023}   # season_drift 진단에서 베이스 모델 붕괴 확인


def score_raw(y_true, p):
    """대회 공식에서 max(0,...) 클리핑만 뺀 값 — 변형 간 비교용."""
    y = np.asarray(y_true, dtype=float)
    r = y.mean()
    brier = float(((np.asarray(p, dtype=float) - y) ** 2).mean())
    return 100000.0 * (1.0 - brier / (r * (1.0 - r))), brier


def build_season_frame(S, train, tk_raw, features):
    """홀드아웃 시즌 S용 피처 프레임을 만든다(변형과 무관하게 1회만).

    season < S 컷오프로 GLOBAL_MEAN / tk_lookup / SeasonDecompositionEncoder 를
    각각 다시 만든다 — season_drift_diagnostic.prepare_season() 과 동일한 원칙.
    """
    sub = train[train["season"] <= S]
    tr = train[train["season"] < S]
    va = train[train["season"] == S]

    global_mean = float(tr[TARGET].mean())
    tk_lookup = make_tk_lookup(tk_raw[tk_raw["season"] < S], TK_KEYS)

    fe = build_features(sub, global_mean, tk_lookup)
    sd_tr = make_temporal_season_features(tr, TARGET)
    sd_va = SeasonDecompositionEncoder().fit(tr, tr[TARGET]).transform(va)
    fe = pd.concat([fe, pd.concat([sd_tr, sd_va], axis=0).loc[sub.index]], axis=1)

    new_cols = [c for c in fe.columns if c not in sub.columns]
    base_features = CAT_COLS + [c for c in features if c not in CAT_COLS] + new_cols
    print(f"  프레임 준비 완료 | train={len(tr):,} val={len(va):,} | 피처 {len(base_features)}개")
    return fe, base_features


def run_variant(name, fe, base_features, S, n_splits):
    """하나의 변형에 대해 베이스 모델 + OOF + 스태킹까지 돌리고 결과를 돌려준다."""
    t0 = time.time()

    if name == "A0_baseline":
        feats, cat_cols = list(base_features), list(CAT_COLS)
    elif name == "A1_drop_ids":
        feats = [c for c in base_features if c not in PLAYER_IDS]
        cat_cols = list(CAT_COLS)
    elif name == "A2_cat_ids":
        feats, cat_cols = list(base_features), CAT_COLS + PLAYER_IDS
    else:
        raise ValueError(name)

    X_all = fe[feats].copy()
    for c in cat_cols:
        X_all[c] = X_all[c].astype("category")

    is_val = fe["season"].to_numpy() == S
    X_tr, X_va = X_all.loc[~is_val], X_all.loc[is_val]
    y_tr, y_va = fe.loc[~is_val, TARGET], fe.loc[is_val, TARGET]

    cat_idx = [feats.index(c) for c in cat_cols]
    X_tr_cb, X_va_cb = X_tr.copy(), X_va.copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)

    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    best_lgb = m_lgb.best_iteration_

    m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(Pool(X_tr_cb, y_tr, cat_features=cat_idx),
             eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True)
    best_cb = m_cb.get_best_iteration() + 1

    p_lgb = m_lgb.predict_proba(X_va)[:, 1]
    p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
    s_lgb, _ = score_raw(y_va, p_lgb)
    s_cb, _ = score_raw(y_va, p_cb)

    lgb_oof, cb_oof, y_oof = kfold_oof(
        X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, n_splits=n_splits)
    stack = LogisticRegression().fit(np.column_stack([lgb_oof, cb_oof]), y_oof)
    p_final = stack.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]

    s, brier = score_raw(y_va, p_final)
    pm = float(p_final.mean())
    actual = float(y_va.mean())
    print(f"    {name:<14} n_feat={len(feats):3d}  lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
          f"  solo(lgb/cb)={s_lgb:8.2f}/{s_cb:8.2f}"
          f"  stacked={s:9.2f}  bias={pm - actual:+.4f}  :: {(time.time() - t0) / 60:.1f}분")

    del X_all, X_tr, X_va, X_tr_cb, X_va_cb, m_lgb, m_cb
    gc.collect()
    return dict(holdout_season=S, variant=name, n_features=len(feats),
                lgb_iter=best_lgb, cb_iter=best_cb,
                lgb_solo=s_lgb, cb_solo=s_cb,
                score_raw=s, brier=brier, pred_mean=pm, actual_mean=actual,
                bias=pm - actual, elapsed_min=(time.time() - t0) / 60)


def decide(df, mean_gate=1.0, holdout_2024_gate=-0.5):
    piv = df.pivot(index="variant", columns="holdout_season", values="score_raw")
    healthy = [c for c in piv.columns if c not in DEGENERATE_SEASONS]
    base_healthy = piv.loc[BASELINE, healthy].mean()
    out = []
    for v in piv.index:
        d_mean = piv.loc[v, healthy].mean() - base_healthy
        d_2024 = (piv.loc[v, 2024] - piv.loc[BASELINE, 2024]) if 2024 in piv.columns else np.nan
        passed = (v != BASELINE) and (d_mean >= mean_gate) and (
            np.isnan(d_2024) or d_2024 >= holdout_2024_gate)
        out.append(dict(variant=v, healthy_mean=piv.loc[v, healthy].mean(),
                        diff_healthy_mean=d_mean, diff_2024=d_2024,
                        verdict=("CANDIDATE" if passed else
                                 ("BASELINE" if v == BASELINE else "REJECT"))))
    return pd.DataFrame(out).sort_values("diff_healthy_mean", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2023,2024")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--out", default="docs/id_feature_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]
    variants = ["A0_baseline", "A1_drop_ids", "A2_cat_ids"]

    t_all = time.time()
    print("=" * 78)
    print("pitcher_id / batter_id 수치형 투입 ablation — 롤링 홀드아웃")
    print(f"홀드아웃 {seasons} | 변형 {variants} | n_splits={args.n_splits}")
    print(f"판정 제외(베이스 모델 붕괴): {sorted(DEGENERATE_SEASONS)}")
    print("=" * 78)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                        usecols=features + [TARGET])
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed"])
    for c in PLAYER_IDS:
        print(f"  {c}: nunique={train[c].nunique()} range=[{train[c].min()}, {train[c].max()}]")

    rows = []
    for S in seasons:
        print(f"\n{'=' * 78}\n[홀드아웃 S={S}]\n{'=' * 78}")
        fe, base_features = build_season_frame(S, train, tk_raw, features)
        for v in variants:
            rows.append(run_variant(v, fe, base_features, S, args.n_splits))
        del fe
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    print("\n" + "=" * 78)
    print("스태킹 점수 (클리핑 없음)")
    print("=" * 78)
    piv = df.pivot(index="variant", columns="holdout_season", values="score_raw")
    print(piv.to_string(float_format=lambda x: f"{x:9.2f}"))
    print("\nA0 대비 diff")
    print((piv - piv.loc[BASELINE]).to_string(float_format=lambda x: f"{x:+9.2f}"))

    print("\nLightGBM 단독 / CatBoost 단독 (ID 효과는 베이스 모델에서 나온다)")
    for col in ("lgb_solo", "cb_solo"):
        p = df.pivot(index="variant", columns="holdout_season", values=col)
        print(f"\n[{col}] A0 대비 diff")
        print((p - p.loc[BASELINE]).to_string(float_format=lambda x: f"{x:+9.2f}"))

    verdict = decide(df)
    print("\n" + "=" * 78)
    print("판정 (정상 arm 평균 diff >= +1.0 AND 2024 단독 diff >= -0.5)")
    print("=" * 78)
    print(verdict.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    cands = verdict[verdict["verdict"] == "CANDIDATE"]
    print("\n" + "=" * 78)
    if len(cands):
        print(f"채택 후보 {len(cands)}건: {', '.join(cands['variant'])}")
        print("주의: 로컬 신호일 뿐이다. Dacon 재제출 실측 전까지 머지 금지.")
    else:
        print("채택 후보 없음 — 전부 기각.")
    print(f"총 소요: {(time.time() - t_all) / 60:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
