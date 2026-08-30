"""시즌 드리프트(2025 베이스율) 보정 가설 — 롤링 홀드아웃 격리 진단.

배경 (측정된 사실):
  평가지표 Score = 100000 * (1 - B/B0), B0 = r(1-r). 현재 최고 실측 977.49는
  상수 예측 대비 Brier를 겨우 0.98% 개선한 값이다. 즉 **평균 베이스율 오차가
  지배적 손실원**이다 — 평균 예측이 0.01 어긋나면 약 40점, 0.02면 약 160점,
  0.03이면 약 361점을 잃는다(r=0.524 기준).

  그런데 train.csv의 시즌별 control_success 평균은 단조 하락한다:
    2019 .5647 / 2020 .5327 / 2021 .5328 / 2022 .5289 / 2023 .5000 / 2024 .4861
  선형 외삽 시 2025 예상 베이스율은 0.462~0.475로 2024보다 1~2pp 더 낮다.

  또한 asof_* 는 커리어 누적치라 위로 편향돼 있고 편향이 매년 커진다
  (asof_pitcher_success_rate 평균 - 실제 rate: 2019 -0.005 -> 2024 +0.025).
  최종 메타러너는 2019~2024 전체 OOF(평균 0.524)로 fit되어 출력 레벨을 6시즌
  평균 쪽으로 되돌린다 — v14 가드레일 스트레스 테스트 관측 평균 0.5082.

가설:
  시즌 레벨 드리프트를 명시적으로 보정하면 지금까지의 어떤 피처보다 큰 개선을 얻는다.

게이트 설계 (이 스크립트의 핵심 판단):
  이 프로젝트의 표준 dual-gate 중 (B) 랜덤 KFold OOF는 **이번 가설에 쓸 수 없다.**
  랜덤 KFold는 같은 시즌 안에서 분할하므로 시즌 드리프트가 구조적으로 0이고,
  드리프트 보정은 정의상 (B)에서 이득이 0이거나 음수다. (B)를 적용하면 유효한
  가설을 오판 기각한다.

  대신 **롤링 멀티시즌 홀드아웃**을 주 게이트로 쓴다:
    S in {2022, 2023, 2024} 각각에 대해 season < S 로 학습 -> season == S 로 검증.
  이것이 프로덕션 시나리오(2019~2024 학습 -> 2025 예측)를 모사하는 유일한 구조다.
  3시즌 평균을 주 판정값으로, 개별 시즌도 모두 보고한다. 단일 2024 홀드아웃을
  15회 넘게 재사용해 온 선택 편향을 줄이는 인프라를 겸한다.

  보조 지표: 변형/시즌별 mean(예측) - mean(실제) = 베이스율 편향. 이번 가설의
  직접 관측량이므로 점수와 반드시 함께 본다.

안티리키지:
  - 모든 변형은 행 독립적이다. 평가셋(홀드아웃) 행들을 집계해 만든 사후 보정값은
    쓰지 않는다 — 대회 규칙 5)/6)이 "평가 데이터 전체를 보고 만든 사후 보정값"을
    명시적으로 금지한다. 따라서 V3의 logit shift 상수는 **오직 season < S 의
    train 데이터만으로** 결정되며 홀드아웃 예측 분포를 보지 않는다.
  - 홀드아웃 시즌 S마다 TK_LOOKUP(trackman season < S), GLOBAL_MEAN(train season < S),
    SeasonDecompositionEncoder(season < S)를 각각 다시 만든다 (PR #3 시즌 리크 교훈).

재현 정확성:
  build_features / SeasonDecompositionEncoder / make_temporal_season_features /
  make_tk_lookup / kfold_oof / brier_score 는 복붙하지 않고
  docs/tenfold_stacking_diagnostic.py 에서 **직접 import** 한다 — 문자단위 동일성이
  복사 규율이 아니라 언어 차원에서 보장된다.

판정 규칙 (아래 decide() 에 내장):
  어떤 변형을 "채택 후보"로 추천하려면 둘 다 만족해야 한다.
    (1) 롤링 홀드아웃 평균 점수가 V0 대비 +1.0점 이상
    (2) 2024 홀드아웃 단독에서 V0 대비 -0.5점 이상 (즉 유의하게 나쁘지 않을 것)
  하나도 통과 못 하면 "전부 기각"으로 정직하게 보고한다. 이 프로젝트는 로컬 개선이
  실제 리더보드에서 뒤집힌 사례가 4번(v4/v5/v6/v8-season) 있다.

사용법:
  .venv311/bin/python docs/season_drift_diagnostic.py [--seasons 2022,2023,2024]
                                                      [--n-splits 10]
"""
import argparse
import gc
import os
import sys
import time
import warnings

import numpy as np

# Apple Silicon BLAS에서 LogisticRegression.fit 중 뜨는 스퓨리어스 경고(결과에는 영향 없음,
# v15 tenfold 진단 로그에도 동일하게 찍혀 있었다). 로그 가독성을 위해서만 억제한다.
warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression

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
    brier_score,
)

BASELINE = "V0_baseline"


# =======================
# 유틸
# =======================

def logit(p, eps=1e-9):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def extrapolate_rate(season_rates, target_season, window=None):
    """season < target 의 시즌별 실제 rate를 선형회귀로 target_season까지 외삽.

    season_rates: pd.Series (index=season, value=rate). target 시즌은 포함하지 않는다.
    window: 최근 몇 시즌만 쓸지. None이면 전부.
    """
    s = season_rates.sort_index()
    assert (s.index < target_season).all(), "외삽 입력에 target 시즌 이후가 섞였다(리크)"
    if window is not None:
        s = s.iloc[-window:]
    if len(s) < 2:
        return float(s.values[-1])
    a, b = np.polyfit(s.index.values.astype(float), s.values.astype(float), 1)
    return float(np.clip(a * target_season + b, 0.01, 0.99))


# =======================
# 홀드아웃 시즌 S 준비 (베이스 모델 + OOF 캐시)
# =======================

def prepare_season(S, train, tk_raw, features, n_splits):
    """season < S 로 학습, season == S 로 검증하는 1개 arm을 준비하고 캐시를 돌려준다.

    변형(V0~V4)은 전부 이 캐시 위에서 메타러너만 다시 fit하므로, 베이스 모델
    학습/OOF 생성은 홀드아웃 시즌당 정확히 한 번만 수행된다.
    """
    t_arm = time.time()
    print(f"\n{'=' * 70}\n[홀드아웃 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 70}")

    sub = train[train["season"] <= S]
    tr = train[train["season"] < S]
    va = train[train["season"] == S]
    print(f"  train={len(tr):,}행 (시즌 {tr['season'].min()}~{tr['season'].max()}) | val={len(va):,}행")

    global_mean = float(tr[TARGET].mean())
    tk_lookup = make_tk_lookup(tk_raw[tk_raw["season"] < S], TK_KEYS)
    print(f"  GLOBAL_MEAN(<{S})={global_mean:.6f} | tk_lookup(<{S})={tk_lookup.shape}")

    print("  피처 엔지니어링...")
    t = time.time()
    fe = build_features(sub, global_mean, tk_lookup)

    sd_tr = make_temporal_season_features(tr, TARGET)
    encoder_val = SeasonDecompositionEncoder().fit(tr, tr[TARGET])
    sd_va = encoder_val.transform(va)
    sd_all = pd.concat([sd_tr, sd_va], axis=0).loc[sub.index]
    fe = pd.concat([fe, sd_all], axis=1)

    new_cols = [c for c in fe.columns if c not in sub.columns]
    all_features = CAT_COLS + [c for c in features if c not in CAT_COLS] + new_cols
    for c in CAT_COLS:
        fe[c] = fe[c].astype("category")
    print(f"    완료 :: {time.time() - t:.1f}s | 피처 {len(all_features)}개")

    is_val = fe["season"] == S
    X_train, y_train = fe.loc[~is_val, all_features], fe.loc[~is_val, TARGET]
    X_val, y_val = fe.loc[is_val, all_features], fe.loc[is_val, TARGET]

    cat_idx = [all_features.index(c) for c in CAT_COLS]
    X_train_cb, X_val_cb = X_train.copy(), X_val.copy()
    for c in CAT_COLS:
        X_train_cb[c] = X_train_cb[c].astype(str)
        X_val_cb[c] = X_val_cb[c].astype(str)

    print("  베이스 모델 학습 (early stopping on holdout)...")
    t = time.time()
    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_lgb = m_lgb.best_iteration_
    print(f"    LGB best_iteration={best_lgb} :: {time.time() - t:.1f}s")

    t = time.time()
    m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(
        Pool(X_train_cb, y_train, cat_features=cat_idx),
        eval_set=Pool(X_val_cb, y_val, cat_features=cat_idx), use_best_model=True,
    )
    best_cb = m_cb.get_best_iteration() + 1   # 0-based -> 트리 개수 (v3에서 고친 off-by-one)
    print(f"    CB  best_iteration={best_cb} :: {time.time() - t:.1f}s")

    val_pred_lgb = m_lgb.predict_proba(X_val)[:, 1]
    val_pred_cb = m_cb.predict_proba(X_val_cb)[:, 1]
    print(f"    LGB solo: {brier_score(y_val, val_pred_lgb)[0]:.2f}"
          f"  CB solo: {brier_score(y_val, val_pred_cb)[0]:.2f}")

    print(f"  KFold({n_splits}) OOF 생성...")
    t = time.time()
    lgb_oof, cb_oof, y_oof = kfold_oof(
        X_train, X_train_cb, y_train, best_lgb, best_cb, cat_idx, n_splits=n_splits,
    )
    print(f"    완료 :: {time.time() - t:.1f}s")

    cache = dict(
        S=S,
        lgb_oof=lgb_oof, cb_oof=cb_oof, y_oof=y_oof,
        # kfold_oof는 X_train 행 순서를 그대로 유지하므로 season도 같은 순서로 뽑는다.
        season_oof=X_train["season"].to_numpy(),
        val_pred_lgb=val_pred_lgb, val_pred_cb=val_pred_cb,
        y_val=y_val.to_numpy(),
        season_rates=tr.groupby("season")[TARGET].mean(),
        actual_S=float(y_val.mean()),
        arm_sec=time.time() - t_arm,
    )

    del fe, sub, X_train, X_val, X_train_cb, X_val_cb, m_lgb, m_cb
    gc.collect()
    print(f"  [S={S}] arm 완료 :: {cache['arm_sec'] / 60:.1f}분")
    return cache


# =======================
# 변형 평가 (전부 캐시 위에서 메타러너만 재적합 — 베이스 재학습 없음)
# =======================

def evaluate_variants(c):
    """홀드아웃 1개 arm 캐시에 대해 모든 변형을 평가하고 행 리스트를 돌려준다."""
    S = c["S"]
    Xo = np.column_stack([c["lgb_oof"], c["cb_oof"]])
    Xv = np.column_stack([c["val_pred_lgb"], c["val_pred_cb"]])
    y_oof, y_val = c["y_oof"], c["y_val"]
    season_oof = c["season_oof"]
    rates = c["season_rates"]
    last_season = int(rates.index.max())
    rate_last = float(rates.loc[last_season])

    rate_hat_all = extrapolate_rate(rates, S, window=None)
    rate_hat_l3 = extrapolate_rate(rates, S, window=3)

    rows = []

    def record(name, p_val, meta=None, note=""):
        score, brier = brier_score(y_val, p_val)
        # 대회 공식은 max(0, ...)로 클리핑하지만, 변형 간 비교에는 클리핑되지 않은 값이
        # 필요하다 — 드리프트가 큰 시즌(2023)에서는 전 변형이 0으로 뭉개져 신호가 사라진다.
        r = float(np.mean(y_val))
        score_raw = 100000.0 * (1.0 - brier / (r * (1.0 - r)))
        pm = float(np.mean(p_val))
        rows.append(dict(
            holdout_season=S, variant=name, score=score, score_raw=score_raw, brier=brier,
            pred_mean=pm, actual_mean=c["actual_S"], bias=pm - c["actual_S"],
            coef_lgb=(float(meta.coef_[0][0]) if meta is not None else np.nan),
            coef_cb=(float(meta.coef_[0][1]) if meta is not None else np.nan),
            coef_extra=(float(meta.coef_[0][2]) if meta is not None and meta.coef_.shape[1] > 2 else np.nan),
            intercept=(float(meta.intercept_[0]) if meta is not None else np.nan),
            note=note,
        ))
        print(f"    {name:<22} score={score:9.2f} (raw {score_raw:9.2f})"
              f"  pred_mean={pm:.4f}  bias={pm - c['actual_S']:+.4f}  {note}")

    print(f"\n  [S={S}] 변형 평가 — 실제 rate={c['actual_S']:.4f}, "
          f"직전시즌({last_season}) rate={rate_last:.4f}, "
          f"외삽 rate_hat(all)={rate_hat_all:.4f} / (last3)={rate_hat_l3:.4f}")

    # --- V0: 현행 main v15 재현 ---
    v0 = LogisticRegression().fit(Xo, y_oof)
    p0 = v0.predict_proba(Xv)[:, 1]
    record(BASELINE, p0, v0)

    # --- V1: recency-weighted 메타러너 (고정 decay 후보 2개, 격자 argmax 선택 금지) ---
    for decay in (0.5, 0.7):
        w = decay ** (last_season - season_oof)
        m = LogisticRegression().fit(Xo, y_oof, sample_weight=w)
        record(f"V1_recency_d{decay}", m.predict_proba(Xv)[:, 1], m, f"decay={decay}")

    # --- V2: 직전 시즌 OOF만으로 메타러너 fit ---
    mask = season_oof == last_season
    m2 = LogisticRegression().fit(Xo[mask], y_oof[mask])
    record("V2_last_season_only", m2.predict_proba(Xv)[:, 1], m2, f"n={int(mask.sum()):,}")

    # --- V3: train-only logit shift (홀드아웃 분포를 보지 않는다) ---
    # delta = logit(외삽한 S의 rate) - logit(직전 시즌 실제 rate).
    # 트리 모델은 season을 외삽하지 못해 사실상 직전 시즌 레벨로 예측한다는 전제를,
    # 아래 pred_mean vs rate_last 비교로 같이 검증한다.
    for tag, rate_hat in (("all", rate_hat_all), ("last3", rate_hat_l3)):
        delta = logit(rate_hat) - logit(rate_last)
        record(f"V3_logit_shift_{tag}", sigmoid(logit(p0) + delta), None,
               f"delta={delta:+.4f} (rate_hat={rate_hat:.4f})")

    # --- V4: season을 메타피처로 추가해 선형 외삽 ---
    # season_rel = season - S 이므로 학습행은 음수, 홀드아웃 예측은 0 (한 스텝 외삽).
    Xo4 = np.column_stack([c["lgb_oof"], c["cb_oof"], season_oof - S])
    Xv4 = np.column_stack([c["val_pred_lgb"], c["val_pred_cb"], np.zeros(len(y_val))])
    m4 = LogisticRegression().fit(Xo4, y_oof)
    record("V4_season_aware", m4.predict_proba(Xv4)[:, 1], m4,
           f"coef_season={m4.coef_[0][2]:+.4f}")

    return rows, dict(
        holdout_season=S, actual=c["actual_S"], rate_last=rate_last,
        rate_hat_all=rate_hat_all, rate_hat_l3=rate_hat_l3,
        err_all=rate_hat_all - c["actual_S"], err_l3=rate_hat_l3 - c["actual_S"],
    )


# =======================
# 판정
# =======================

def decide(df, mean_gate=1.0, holdout_2024_gate=-0.5, value="score_raw"):
    """판정은 클리핑되지 않은 score_raw로 한다 — 클리핑된 값은 드리프트가 큰 시즌에서
    전 변형이 0으로 뭉개져 변형 간 차이를 지워버린다."""
    piv = df.pivot(index="variant", columns="holdout_season", values=value)
    base_mean = piv.loc[BASELINE].mean()
    out = []
    for v in piv.index:
        m = piv.loc[v].mean()
        d_mean = m - base_mean
        if 2024 in piv.columns:
            d_2024 = piv.loc[v, 2024] - piv.loc[BASELINE, 2024]
        else:
            d_2024 = np.nan
        passed = (v != BASELINE) and (d_mean >= mean_gate) and (
            np.isnan(d_2024) or d_2024 >= holdout_2024_gate
        )
        out.append(dict(variant=v, mean_score=m, diff_mean=d_mean, diff_2024=d_2024,
                        verdict=("CANDIDATE" if passed else ("BASELINE" if v == BASELINE else "REJECT"))))
    return pd.DataFrame(out).sort_values("mean_score", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2023,2024",
                    help="롤링 홀드아웃 시즌 목록 (쉼표 구분)")
    ap.add_argument("--n-splits", type=int, default=10,
                    help="kfold_oof n_splits (현행 main v15는 10)")
    ap.add_argument("--out", default="docs/season_drift_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]

    t_all = time.time()
    print("=" * 70)
    print("시즌 드리프트 보정 — 롤링 홀드아웃 격리 진단")
    print(f"홀드아웃 시즌: {seasons} | n_splits={args.n_splits}")
    print("=" * 70)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                        usecols=features + [TARGET])
    print(f"train: {train.shape}")
    print("\n시즌별 실제 control_success 평균:")
    for s, r in train.groupby("season")[TARGET].mean().items():
        print(f"  {s}: {r:.4f}")

    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed"],
    )

    all_rows, trend_rows = [], []
    for S in seasons:
        cache = prepare_season(S, train, tk_raw, features, args.n_splits)
        rows, trend = evaluate_variants(cache)
        all_rows.extend(rows)
        trend_rows.append(trend)
        del cache
        gc.collect()

    df = pd.DataFrame(all_rows)
    df.to_csv(args.out, index=False)

    print("\n" + "=" * 70)
    print("시즌 추세 외삽 정확도 (2025 외삽을 얼마나 믿을 수 있는가)")
    print("=" * 70)
    print(pd.DataFrame(trend_rows).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 70)
    print("변형별 점수 — 대회 공식(클리핑됨) (행=변형, 열=홀드아웃 시즌)")
    print("=" * 70)
    print(df.pivot(index="variant", columns="holdout_season", values="score")
            .to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n변형별 점수 — 클리핑 없음(변형 비교용, 판정에 사용)")
    print(df.pivot(index="variant", columns="holdout_season", values="score_raw")
            .to_string(float_format=lambda x: f"{x:.2f}"))

    print("\n베이스율 편향 (mean(예측) - mean(실제))")
    print(df.pivot(index="variant", columns="holdout_season", values="bias")
            .to_string(float_format=lambda x: f"{x:+.4f}"))

    verdict = decide(df)
    print("\n" + "=" * 70)
    print("판정 (게이트: 롤링 평균 diff >= +1.0 AND 2024 단독 diff >= -0.5)")
    print("=" * 70)
    print(verdict.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    cands = verdict[verdict["verdict"] == "CANDIDATE"]
    print("\n" + "=" * 70)
    if len(cands):
        print(f"채택 후보 {len(cands)}건: {', '.join(cands['variant'])}")
        print("주의: 로컬 신호일 뿐이다. Dacon 재제출 실측 전까지 머지 금지 "
              "(v4/v5/v6/v8-season 전례).")
    else:
        print("채택 후보 없음 — 전부 기각.")
    print(f"총 소요: {(time.time() - t_all) / 60:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 70)


if __name__ == "__main__":
    main()
