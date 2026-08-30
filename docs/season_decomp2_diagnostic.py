"""v23 — Season Decomposition을 success_rate 외의 누적 rate로 확장 (격리 진단).

배경:
  v14가 도입한 Season Decomposition(`season_*` 16개 피처)은 v21 모델 LightGBM
  gain의 **45.12%** 를 차지한다(단일 피처 `season_pitcher_current_posterior` 하나가
  30.95%). 그런데 실제로 분해된 것은 누적 rate 10개 중 **success_rate 2개**
  (투수/타자)뿐이다. 나머지는 원본 누적치 그대로 들어가 있어, 당해 시즌 폼과
  커리어 평균이 여전히 섞여 있다.

  미분해 rate 중 `asof_pitcher_reverse_rate`("의도 반대성 투구 비율")는 원본
  상태로도 전체 피처 중 **6위(gain 2.51%)** 다. 제구 실패의 직접 지표라
  분해 이득이 클 것으로 기대된다.

가설:
  success_rate에 통한 시즌 분해 기계를 다른 누적 rate에 적용하면 추가 이득이 있다.

수치적 근거 (사전 검증 완료):
  - `asof_*_rate` 는 해당 `asof_*_n` 에 대한 **정확한** 누적 평균이다.
    (success_rate는 control_success 러닝 평균과 일치율 100%, 오차 0.000000)
  - `round(n * rate)` 로 누적 카운트를 복원할 때 오차가 **모든 n 구간에서 정확히 0**.
  - 후보 5개 rate 전부 `round(n*rate)` 증분이 {0,1} 비율 100%
    (reverse/middle/ball/strike @ asof_pitcher_n, batter middle @ asof_batter_n).
  따라서 분해는 근사가 아니라 정확하다.

v14 인코더와의 설계 차이 (이번 구현의 핵심):
  v14의 `SeasonDecompositionEncoder.fit()` 은 history를 **타겟(control_success)**
  에서 만든다. 그런데 reverse/middle/ball/strike rate에는 대응하는 타겟 컬럼이
  없다. 대신 위 복원이 정확하므로, **직전 시즌에서 그 엔티티의 마지막 행
  (asof_n 최대)의 (n, rate)를 동결**해 history를 만든다. 복원 오차가 0이므로
  이 방식도 정확하다.
  (미세한 off-by-one: asof_* 는 "그 투구 직전까지"라 마지막 행의 asof는 그 마지막
   한 구를 제외한다. 수천 구 대비 1구이므로 무시 가능하며, alpha=50 수축이 추가로
   흡수한다.)

피처 설계 — 중복 제거:
  한 엔티티의 `history_n`/`current_n`/`history_confidence`/`current_confidence`/
  `current_cold_start` 는 **모든 rate에서 동일**하다(분모가 같은 asof_*_n 이므로).
  v14가 이미 그 5개를 만들어 두었으므로 추가 rate마다 새로 만들지 않는다.
  rate마다 다른 것은 3개뿐이다:
    `history_rate`, `current_posterior`, `current_history_gap`
  따라서 추가 rate 1개당 피처 3개만 늘어난다.

사전 등록 변형 (격자탐색 아님 — 각각 독립 가설, 독립 판정):
  S1_reverse   : 투수 reverse_rate           (+3 피처)
  S2_middle    : 투수 middle_rate + 타자 middle_rate (+6 피처)
  S3_ballstrike: 투수 ball_rate + strike_rate (+6 피처)
  (2개 이상 통과 시 결합 S4를 별도 게이트로 평가 — 결합은 스크리닝을 거치지 않은
   새 가설이므로 개별 최고보다 양 arm 모두에서 나아야 채택한다.)

게이트:
  롤링 홀드아웃 2022 / 2024. **2023 제외** — 베이스 모델이 붕괴한다
  (레벨 시프트 -0.029로 early stopping이 LGB 16트리/CB 6트리에서 멈춰 판별력 상실,
   unclipped -1064.59). 점수는 클리핑 없는 score_raw.
  1단계 스크리닝: 베이스 모델 단독, composite=(LGB diff + CB diff)/2,
    **양 arm 모두 composite > 0** 이어야 2단계 진출.
  2단계 확인: n_splits=10, 현행과 동일한 10-fold OOF + raw LogisticRegression 스태킹.
  채택 후보: 양 arm 모두 diff > 0 AND 두 arm 평균 diff >= +1.0.
  **argmax 선택 금지.** 이 저장소는 그 패턴으로 최소 4번 오판했다.

baseline: v21(=T3, trackman 집계 18개, 110 피처). 재현 기준
  2022 = 2430.82, 2024 = 875.71 (n_splits=10). 불일치 시 즉시 중단.

사용법:
  .venv311/bin/python -u docs/season_decomp2_diagnostic.py [--seasons 2022,2024]
                                                           [--n-splits 10]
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
    DATA_DIR, ID_COL, TARGET, CAT_COLS, TK_KEYS, LGB_PARAMS, CB_PARAMS,
    SEASON_ALPHA, SeasonDecompositionEncoder, make_temporal_season_features,
    build_features, kfold_oof,
)
from trackman_expand_diagnostic import make_t3_lookup  # noqa: E402  (v21 baseline lookup)
from id_feature_diagnostic import score_raw  # noqa: E402

BASELINE = "baseline"
EXPECTED_BASELINE = {2022: 2430.82, 2024: 875.71}   # n_splits=10, v21 확정치
REPRO_TOL = 0.05

# (엔티티, id컬럼, n컬럼, rate컬럼, 접두사)
RATE_SPECS = {
    "rev_p":   ("pitcher_id", "asof_pitcher_n", "asof_pitcher_reverse_rate", "sd2_pitcher_reverse_"),
    "mid_p":   ("pitcher_id", "asof_pitcher_n", "asof_pitcher_middle_rate",  "sd2_pitcher_middle_"),
    "mid_b":   ("batter_id",  "asof_batter_n",  "asof_batter_middle_rate",   "sd2_batter_middle_"),
    "ball_p":  ("pitcher_id", "asof_pitcher_n", "asof_pitcher_ball_rate",    "sd2_pitcher_ball_"),
    "strk_p":  ("pitcher_id", "asof_pitcher_n", "asof_pitcher_strike_rate",  "sd2_pitcher_strike_"),
}

VARIANTS = {
    "S1_reverse":    ["rev_p"],
    "S2_middle":     ["mid_p", "mid_b"],
    "S3_ballstrike": ["ball_p", "strk_p"],
}


# =======================
# rate 단위 시즌 분해 (타겟 없이 asof 컬럼만으로)
# =======================

def freeze_history(df_past, id_col, n_col, rate_col):
    """직전 시즌들에서 엔티티별 마지막 행(asof_n 최대)의 (n, count)를 동결한다.

    round(n*rate) 복원이 정확하므로(사전 검증) 누적 카운트를 오차 없이 얻는다.
    """
    w = df_past[[id_col, n_col, rate_col]].dropna(subset=[id_col])
    idx = w.groupby(id_col, sort=False)[n_col].idxmax()
    last = w.loc[idx]
    n = pd.to_numeric(last[n_col], errors="coerce").fillna(0.0).to_numpy(float)
    r = np.clip(pd.to_numeric(last[rate_col], errors="coerce").fillna(0.0).to_numpy(float), 0.0, 1.0)
    return pd.DataFrame(
        {"hist_n": np.clip(np.rint(n), 0.0, None), "hist_cnt": np.rint(np.clip(np.rint(n), 0.0, None) * r)},
        index=last[id_col].to_numpy(),
    )


def transform_rate(df, table, prior, id_col, n_col, rate_col, prefix, alpha=SEASON_ALPHA):
    """행 단위 당해 시즌 증거를 복원해 3개 피처를 만든다.

    v14와 동일한 구조지만 history를 타겟이 아니라 동결된 asof 누적치에서 가져온다.
    엔티티 단위 n/confidence/cold_start 는 v14가 이미 만들므로 여기서는 만들지 않는다.
    """
    hist_n = df[id_col].map(table["hist_n"]).fillna(0.0).to_numpy(float)
    hist_cnt = df[id_col].map(table["hist_cnt"]).fillna(0.0).to_numpy(float)
    hist_rate = np.divide(hist_cnt, hist_n, out=np.full(len(df), prior, dtype=float), where=hist_n > 0.0)

    cum_n = np.clip(np.rint(pd.to_numeric(df[n_col], errors="coerce").fillna(0.0).to_numpy(float)), 0.0, None)
    cum_rate = np.clip(pd.to_numeric(df[rate_col], errors="coerce").fillna(prior).to_numpy(float), 0.0, 1.0)
    cum_cnt = np.rint(cum_n * cum_rate)

    # v14와 동일한 방어: 동결 이력이 현재 누적치보다 클 수 없다
    hist_n_adj = np.minimum(hist_n, cum_n)
    hist_cnt_adj = np.minimum(hist_cnt, cum_cnt)
    cur_n = np.maximum(0.0, cum_n - hist_n_adj)
    cur_cnt = np.clip(cum_cnt - hist_cnt_adj, 0.0, cur_n)

    posterior = (cur_cnt + alpha * hist_rate) / (cur_n + alpha)
    return pd.DataFrame(
        {prefix + "history_rate": hist_rate,
         prefix + "current_posterior": posterior,
         prefix + "current_history_gap": posterior - hist_rate},
        index=df.index,
    )


def make_rate_features(train_lt, val_df, keys, prior_src):
    """학습행은 시즌별 strictly-이전 컷오프로, 검증행은 train_lt 전체로 인코딩한다.

    v14의 make_temporal_season_features / encoder_val 와 동일한 season-split 원칙.
    """
    out_tr, out_va = [], []
    for k in keys:
        id_col, n_col, rate_col, prefix = RATE_SPECS[k]
        prior = float(pd.to_numeric(prior_src[rate_col], errors="coerce").mean())

        chunks = []
        for s in sorted(train_lt["season"].unique()):
            cur = train_lt[train_lt["season"] == s]
            past = train_lt[train_lt["season"] < s]
            if len(past) == 0:   # 첫 시즌: 과거 이력 없음 -> 빈 동결표
                tbl = pd.DataFrame({"hist_n": pd.Series(dtype=float), "hist_cnt": pd.Series(dtype=float)})
            else:
                tbl = freeze_history(past, id_col, n_col, rate_col)
            chunks.append(transform_rate(cur, tbl, prior, id_col, n_col, rate_col, prefix))
        out_tr.append(pd.concat(chunks, axis=0).loc[train_lt.index])

        tbl_val = freeze_history(train_lt, id_col, n_col, rate_col)
        out_va.append(transform_rate(val_df, tbl_val, prior, id_col, n_col, rate_col, prefix))
    return pd.concat(out_tr, axis=1), pd.concat(out_va, axis=1)


# =======================
# arm 준비 / 실행
# =======================

def build_frame(S, train, tk_raw, features):
    """홀드아웃 S용 v21 baseline 프레임(110 피처). 변형과 무관하게 1회만 만든다."""
    sub = train[train["season"] <= S]
    tr = train[train["season"] < S]
    va = train[train["season"] == S]
    gm = float(tr[TARGET].mean())
    tk = make_t3_lookup(tk_raw[tk_raw["season"] < S], TK_KEYS)     # v21 lookup

    fe = build_features(sub, gm, tk)
    sd_tr = make_temporal_season_features(tr, TARGET)
    sd_va = SeasonDecompositionEncoder().fit(tr, tr[TARGET]).transform(va)
    fe = pd.concat([fe, pd.concat([sd_tr, sd_va], axis=0).loc[sub.index]], axis=1)

    base_feats = CAT_COLS + [c for c in features if c not in CAT_COLS] + \
                 [c for c in fe.columns if c not in sub.columns]
    print(f"  프레임 :: train={len(tr):,} val={len(va):,} | baseline 피처 {len(base_feats)}개 "
          f"| tk_lookup {tk.shape}")
    return fe, base_feats, tr, va, sub.index


def run(name, keys, ctx, n_splits, confirm):
    """스크리닝(confirm=False) 또는 전체 확인(confirm=True)."""
    fe, base_feats, tr, va, sub_idx, S = ctx
    t0 = time.time()

    X_all = fe[base_feats].copy()
    if keys:
        ex_tr, ex_va = make_rate_features(tr, va, keys, tr)
        extra = pd.concat([ex_tr, ex_va], axis=0).loc[sub_idx]
        X_all = pd.concat([X_all, extra], axis=1)
        feats = base_feats + list(extra.columns)
    else:
        feats = list(base_feats)
    for c in CAT_COLS:
        X_all[c] = X_all[c].astype("category")

    is_val = fe["season"].to_numpy() == S
    X_tr, X_va = X_all.loc[~is_val], X_all.loc[is_val]
    y_tr, y_va = fe.loc[~is_val, TARGET], fe.loc[is_val, TARGET]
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
    row = dict(holdout_season=S, variant=name, n_features=len(feats),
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
        print(f"    {name:<16} n_feat={len(feats):3d} lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
              f" solo={s_lgb:9.2f}/{s_cb:9.2f} stacked={s:9.2f} OOF={so:9.2f}"
              f" bias={pm-act:+.4f} :: {(time.time()-t0)/60:.1f}분")
    else:
        print(f"    {name:<16} n_feat={len(feats):3d} lgb_it={best_lgb:4d} cb_it={best_cb:4d}"
              f" solo={s_lgb:9.2f}/{s_cb:9.2f} :: {time.time()-t0:.0f}s")

    del X_all, X_tr, X_va, X_tr_cb, X_va_cb, m_lgb, m_cb
    gc.collect()
    row["elapsed_min"] = (time.time() - t0) / 60
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--out", default="docs/season_decomp2_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]

    t_all = time.time()
    print("=" * 100)
    print("v23 — Season Decomposition 확장 (success_rate 외 누적 rate)")
    print(f"홀드아웃 {seasons} | 변형 {list(VARIANTS)} | n_splits={args.n_splits}")
    print(f"baseline = v21(T3, 110 피처). 재현 기준 {EXPECTED_BASELINE} (tol={REPRO_TOL})")
    print("게이트: 양 arm 모두 양수 AND 평균 >= +1.0 / argmax 선택 금지 / 2023 제외")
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

    screen, confirm_rows = [], []
    # 프레임은 2초 미만이면 만들어지므로, 시즌별로 만들고 즉시 해제한다
    # (두 시즌 프레임을 동시에 들고 있으면 2.5GB+ 라 학습 중 메모리 압박이 생긴다).
    for S in seasons:
        print(f"\n{'='*100}\n[1단계 스크리닝 S={S}] season < {S} 학습 -> season == {S} 검증\n{'='*100}")
        fe, bf, tr, va, idx = build_frame(S, train, tk_raw, features)
        ctx = (fe, bf, tr, va, idx, S)
        screen.append(run(BASELINE, [], ctx, args.n_splits, confirm=False))
        for v, keys in VARIANTS.items():
            screen.append(run(v, keys, ctx, args.n_splits, confirm=False))
        del ctx, fe, bf, tr, va, idx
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

    passers = cdf.index[cdf["판정"] == "PASS"].tolist()
    print(f"\n2단계 확인 대상: {[BASELINE] + passers}")

    for S in seasons:
        print(f"\n{'='*100}\n[2단계 확인 S={S}] KFold({args.n_splits}) OOF + LogisticRegression\n{'='*100}")
        fe, bf, tr, va, idx = build_frame(S, train, tk_raw, features)
        ctx = (fe, bf, tr, va, idx, S)
        confirm_rows.append(run(BASELINE, [], ctx, args.n_splits, confirm=True))
        got, exp = confirm_rows[-1]["stacked"], EXPECTED_BASELINE.get(S)
        if exp is not None:
            if abs(got - exp) > REPRO_TOL:
                pd.DataFrame(confirm_rows).to_csv(args.out, index=False)
                raise RuntimeError(f"baseline 재현 실패 @S={S}: got={got:.4f} expected={exp:.2f}. 중단.")
            print(f"  baseline(v21) 재현 @S={S}: got={got:.4f} expected={exp:.2f} -> PASS")
        for v in passers:
            confirm_rows.append(run(v, VARIANTS[v], ctx, args.n_splits, confirm=True))
        del ctx, fe, bf, tr, va, idx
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
    if cands:
        print(f"채택 후보: {', '.join(cands)}")
        if len(cands) >= 2:
            print("주의: 결합은 스크리닝을 거치지 않은 새 가설이다. 개별 최고보다 양 arm 모두에서")
            print("      나아야 채택할 것 — v21-combo에서 정확히 이 검증으로 조합을 배제했다.")
        print("로컬 신호일 뿐이다. Dacon 재제출 실측 전까지 머지 금지.")
    else:
        print("채택 후보 없음 — 전부 기각.")
    print(f"총 소요: {(time.time()-t_all)/60:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 100)


if __name__ == "__main__":
    main()
