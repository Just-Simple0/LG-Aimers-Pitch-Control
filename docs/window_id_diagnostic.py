"""v24 — 학습창 축소 + player ID 제거 (v21 baseline 위, 격리 진단).

배경 — 왜 "빼는" 실험인가:
  v21(Dacon 995.78) 이후 피처를 추가하는 방향은 6/6으로 실패했다.
  T4a/T4b/T4c(trackman 집계 2차)와 S1/S2/S3(Season Decomposition 확장)이
  **예외 없이 같은 패턴**을 보였다: 2022 arm에서는 LightGBM이 오르지만
  2024 arm에서는 LGB/CatBoost 둘 다 무너진다.

  | 변형 | LGB@2022 | LGB@2024 | CB@2024 |
  |---|---|---|---|
  | T4b | +24.70 | -9.83  | -30.40 |
  | S1  | +33.26 | -17.64 | -30.60 |

  추가하는 피처가 trackman이든 시즌 분해든 무관했으므로, 개별 가설이 아니라
  **피처 추가 방향 자체가 v21에서 소진**된 것으로 판단했다. 이번 라운드는 반대로
  **빼는** 변경만 본다 — 피처를 줄이거나(A1), 학습 행을 줄이거나(학습창 축소).

사전 등록 변형 (각각 독립 가설, 독립 판정, argmax 선택 금지):

  A1_drop_ids
    `pitcher_id`/`batter_id` 를 피처 목록에서 제외(110 -> 108).
    v18에서 v15 baseline 기준 단독 +4.81/+3.40으로 게이트를 통과했으나,
    v21-combo의 T3+slow_lr+A1 조합에서 2024 CB가 -32.62로 무너져 배제됐다.
    다만 그 조합에는 slow_lr도 섞여 있었으므로 **T3+A1 단독은 한 번도 측정된 적이 없다.**
    이번에 그 공백을 메운다. (근거: 2025 test.csv 샘플의 pitcher_id 24745/24713,
    batter_id 24790/24742가 이미 train 최댓값 24633을 초과 — 신규 선수 ID의
    76~85%가 학습 범위 밖으로 나가 동일한 극단 말단 노드로 떨어진다.)

  drop_oldest1 / drop_oldest2
    **학습 행에서 가장 오래된 시즌 1개 / 2개를 제외**한다.
    가설: 추가 피처가 2024 arm에서만 무너진 것은 학습창(2019~2023)이 길어질수록
    이질적인 시즌을 평균내 대상 시즌과 멀어지기 때문이다. v17에서 확인한
    "마지막 학습 시즌과의 격차가 점수를 지배한다"(격차 -0.004 -> +2423,
    -0.014 -> +856, -0.029 -> -1065)는 관찰과 맞물린다.
    S=2022: 2019~2021 -> drop1은 2020~2021, drop2는 2021만.
    S=2024: 2019~2023 -> drop1은 2020~2023, drop2는 2021~2023.
    두 arm 모두 비퇴화(non-degenerate)다.

    **중요 — 피처 계산 창은 건드리지 않는다.** `GLOBAL_MEAN`/`tk_lookup`/
    `SeasonDecompositionEncoder` 는 계속 `season < S` 전체를 쓴다. 오직 모델이
    학습하는 **행**만 줄인다. 이렇게 해야 "오래된 학습 행이 해로운가"와
    "오래된 피처 이력이 해로운가"가 섞이지 않는다.
    (README v2의 "2019~2021만으로 학습한 모델이 2023 검증에서 상수 예측 미만"은
     최신 데이터가 부족한 경우였고, 이번은 최신 데이터를 유지한 채 과거만 자른다 —
     방향이 다르다.)

게이트:
  롤링 홀드아웃 2022 / 2024. **2023 제외**(베이스 모델 붕괴, unclipped -1064.59).
  점수는 클리핑 없는 score_raw.
  1단계 스크리닝: 베이스 모델 단독, composite=(LGB diff + CB diff)/2,
    **양 arm 모두 composite > 0** 이어야 2단계 진출.
  2단계 확인: n_splits=10, 현행과 동일한 10-fold OOF + raw LogisticRegression 스태킹.
  채택 후보: 양 arm 모두 diff > 0 AND 두 arm 평균 diff >= +1.0.
  이 저장소는 홀드아웃 argmax 선택으로 최소 4번 오판했다. 각 변형을 독립 판정한다.

baseline: v21(T3, trackman 집계 18개, 110 피처, 학습창 = season < S 전체).
  재현 기준 2022 = 2430.82, 2024 = 875.71 (n_splits=10). 불일치 시 즉시 중단.

사용법:
  .venv311/bin/python -u docs/window_id_diagnostic.py [--seasons 2022,2024] [--n-splits 10]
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
    DATA_DIR, ID_COL, TARGET, CAT_COLS, TK_KEYS, LGB_PARAMS, CB_PARAMS, kfold_oof,
)
from id_feature_diagnostic import score_raw  # noqa: E402
from season_decomp2_diagnostic import build_frame  # noqa: E402  (v21 baseline 프레임)

BASELINE = "baseline"
EXPECTED_BASELINE = {2022: 2430.82, 2024: 875.71}
REPRO_TOL = 0.05
PLAYER_IDS = ["pitcher_id", "batter_id"]

# name -> (제외할 피처, 제외할 '가장 오래된 학습 시즌' 개수)
VARIANTS = {
    "A1_drop_ids":  (PLAYER_IDS, 0),
    "drop_oldest1": ([], 1),
    "drop_oldest2": ([], 2),
}


def run(name, drop_feats, drop_seasons, ctx, n_splits, confirm):
    fe, base_feats, S = ctx
    t0 = time.time()

    feats = [c for c in base_feats if c not in drop_feats]
    X_all = fe[feats].copy()
    for c in CAT_COLS:
        X_all[c] = X_all[c].astype("category")

    seasons_col = fe["season"].to_numpy()
    is_val = seasons_col == S
    train_seasons = sorted(np.unique(seasons_col[~is_val]))
    keep = train_seasons[drop_seasons:] if drop_seasons else train_seasons
    tr_mask = (~is_val) & np.isin(seasons_col, keep)

    X_tr, X_va = X_all.loc[tr_mask], X_all.loc[is_val]
    y_tr, y_va = fe.loc[tr_mask, TARGET], fe.loc[is_val, TARGET]
    cat_idx = [feats.index(c) for c in CAT_COLS]
    X_tr_cb, X_va_cb = X_tr.copy(), X_va.copy()
    for c in CAT_COLS:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)

    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    best_lgb = int(m_lgb.best_iteration_)
    m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(Pool(X_tr_cb, y_tr, cat_features=cat_idx),
             eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True)
    best_cb = m_cb.get_best_iteration() + 1

    p_lgb = m_lgb.predict_proba(X_va)[:, 1]
    p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
    s_lgb, _ = score_raw(y_va, p_lgb)
    s_cb, _ = score_raw(y_va, p_cb)
    tag = f"{len(feats)}f/{len(keep)}시즌/{len(X_tr):,}행"
    row = dict(holdout_season=S, variant=name, n_features=len(feats),
               train_seasons=",".join(map(str, keep)), n_train_rows=int(len(X_tr)),
               lgb_iter=best_lgb, cb_iter=best_cb, lgb_solo=s_lgb, cb_solo=s_cb)

    if confirm:
        lo, co, yo = kfold_oof(X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, n_splits=n_splits)
        st = LogisticRegression().fit(np.column_stack([lo, co]), yo)
        pf = st.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]
        s, br = score_raw(y_va, pf)
        so, _ = score_raw(yo, st.predict_proba(np.column_stack([lo, co]))[:, 1])
        pm, act = float(pf.mean()), float(y_va.mean())
        row.update(stacked=s, brier=br, oof=so, pred_mean=pm, actual_mean=act, bias=pm - act,
                   coef_lgb=float(st.coef_[0][0]), coef_cb=float(st.coef_[0][1]),
                   intercept=float(st.intercept_[0]))
        print(f"    {name:<14} {tag:<26} lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
              f" solo={s_lgb:9.2f}/{s_cb:9.2f} stacked={s:9.2f} OOF={so:9.2f}"
              f" bias={pm-act:+.4f} :: {(time.time()-t0)/60:.1f}분")
    else:
        print(f"    {name:<14} {tag:<26} lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
              f" solo={s_lgb:9.2f}/{s_cb:9.2f} :: {time.time()-t0:.0f}s")

    del X_all, X_tr, X_va, X_tr_cb, X_va_cb, m_lgb, m_cb
    gc.collect()
    row["elapsed_min"] = (time.time() - t0) / 60
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--out", default="docs/window_id_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]

    t_all = time.time()
    print("=" * 100)
    print("v24 — 학습창 축소 + player ID 제거 (v21 baseline 위, '빼는' 변경만)")
    print(f"홀드아웃 {seasons} | 변형 {list(VARIANTS)} | n_splits={args.n_splits}")
    print(f"baseline = v21(110 피처, season<S 전체 학습). 재현 기준 {EXPECTED_BASELINE} (tol={REPRO_TOL})")
    print("게이트: 양 arm 모두 양수 AND 평균 >= +1.0 / argmax 선택 금지 / 2023 제외")
    print("피처 계산 창(GLOBAL_MEAN/tk_lookup/SeasonDecomp)은 항상 season<S 전체 — 학습 '행'만 줄인다")
    print("=" * 100)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                        usecols=features + [TARGET])
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed",
                 "rel_height", "rel_side"])

    screen = []
    for S in seasons:
        print(f"\n{'='*100}\n[1단계 스크리닝 S={S}]\n{'='*100}")
        fe, bf, _tr, _va, _idx = build_frame(S, train, tk_raw, features)
        ctx = (fe, bf, S)
        screen.append(run(BASELINE, [], 0, ctx, args.n_splits, confirm=False))
        for v, (df_, ds_) in VARIANTS.items():
            screen.append(run(v, df_, ds_, ctx, args.n_splits, confirm=False))
        del ctx, fe, bf, _tr, _va, _idx
        gc.collect()

    sc = pd.DataFrame(screen)
    print(f"\n{'='*100}\n1단계 스크리닝 — composite = (LGB diff + CB diff) / 2\n{'='*100}")
    comp = {}
    for S in seasons:
        b = sc[(sc.holdout_season == S) & (sc.variant == BASELINE)].iloc[0]
        for _, r in sc[(sc.holdout_season == S) & (sc.variant != BASELINE)].iterrows():
            comp.setdefault(r.variant, {})[S] = ((r.lgb_solo - b.lgb_solo) + (r.cb_solo - b.cb_solo)) / 2
    cdf = pd.DataFrame(comp).T[seasons]
    cdf["평균"] = cdf.mean(axis=1)
    cdf["판정"] = np.where((cdf[seasons] > 0).all(axis=1), "PASS", "REJECT")
    print(cdf.to_string(float_format=lambda x: f"{x:+9.2f}"))
    sc.to_csv(args.out.replace(".csv", "_screen.csv"), index=False)

    passers = cdf.index[cdf["판정"] == "PASS"].tolist()
    print(f"\n2단계 확인 대상: {[BASELINE] + passers}")

    confirm_rows = []
    for S in seasons:
        print(f"\n{'='*100}\n[2단계 확인 S={S}] KFold({args.n_splits}) OOF + LogisticRegression\n{'='*100}")
        fe, bf, _tr, _va, _idx = build_frame(S, train, tk_raw, features)
        ctx = (fe, bf, S)
        confirm_rows.append(run(BASELINE, [], 0, ctx, args.n_splits, confirm=True))
        got, exp = confirm_rows[-1]["stacked"], EXPECTED_BASELINE.get(S)
        if exp is not None:
            if abs(got - exp) > REPRO_TOL:
                pd.DataFrame(confirm_rows).to_csv(args.out, index=False)
                raise RuntimeError(f"baseline 재현 실패 @S={S}: got={got:.4f} expected={exp:.2f}. 중단.")
            print(f"  baseline(v21) 재현 @S={S}: got={got:.4f} expected={exp:.2f} -> PASS")
        for v in passers:
            confirm_rows.append(run(v, VARIANTS[v][0], VARIANTS[v][1], ctx, args.n_splits, confirm=True))
        del ctx, fe, bf, _tr, _va, _idx
        gc.collect()

    df = pd.DataFrame(confirm_rows)
    df.to_csv(args.out, index=False)

    print(f"\n{'='*100}\n2단계 — 스태킹 score_raw / baseline 대비 diff\n{'='*100}")
    piv = df.pivot(index="variant", columns="holdout_season", values="stacked")
    print(piv.to_string(float_format=lambda x: f"{x:9.2f}"))
    d = piv - piv.loc[BASELINE]
    d["평균"] = d.mean(axis=1)
    d["판정"] = np.where(d.index == BASELINE, "BASELINE",
                        np.where((d[seasons] > 0).all(axis=1) & (d["평균"] >= 1.0), "CANDIDATE", "REJECT"))
    print("\nbaseline 대비 diff")
    print(d.to_string(float_format=lambda x: f"{x:+9.2f}"))
    print("\nOOF 게이트")
    print(df.pivot(index="variant", columns="holdout_season", values="oof")
            .to_string(float_format=lambda x: f"{x:9.2f}"))

    cands = [v for v in d.index if d.loc[v, "판정"] == "CANDIDATE"]
    print(f"\n{'='*100}")
    print(f"채택 후보: {', '.join(cands) if cands else '없음 — 전부 기각'}")
    if cands:
        print("로컬 신호일 뿐이다. Dacon 재제출 실측 전까지 머지 금지.")
    print(f"총 소요: {(time.time()-t_all)/60:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 100)


if __name__ == "__main__":
    main()
