"""v15-10fold-stacking 독립 진단 스크립트.

main(95bf7cb=v14 Season Decomposition) 기준 파이프라인에서
kfold_oof()의 n_splits를 5(WITHOUT, main 재현)와 10(WITH)으로 비교 검증한다.

배경 및 가설:
  - kfold_oof(n_splits=5)는 각 fold 훈련에 80% 데이터를 사용하지만,
    n_splits=10은 90% 데이터를 훈련에 사용하므로 OOF 예측의 품질이
    최종 전체 학습 모델의 예측 분포에 더 가깝고 노이즈가 감소한다.
  - 별도 프로젝트(LG-Aimers-New)의 v50-safe-10fold-stacking 아이디어를
    이 저장소(v14 기준)에서 격리 검증한다.

이중 게이트 (프로젝트 표준):
  (A) 2024 홀드아웃 직접 점수 (로지스틱 스태킹 raw)
  (B) OOF 독립 게이트 — kfold_oof()의 [lgb_oof, cb_oof]->y_oof에 스태킹을 학습하고
      같은 OOF 지점에 재적용한 점수(분산이 낮은 비편향 스크린)
기각 기준: (B)에서 WITHOUT 대비 diff가 0.5점 이하(노이즈 대역) 또는 음수.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

DATA_DIR = "data" if os.path.exists("data") else "../data"
ID_COL = "row_id"
TARGET = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state"]
TK_KEYS = ["balls_before", "strikes_before", "outs_before"]

SEASON_ALPHA = 50.0

LGB_PARAMS = dict(
    learning_rate=0.03, num_leaves=63, min_child_samples=200,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
    objective="binary", random_state=42, n_jobs=-1, verbosity=-1,
)
CB_PARAMS = dict(
    learning_rate=0.03, depth=8, l2_leaf_reg=3.0,
    loss_function="Logloss", random_seed=42, verbose=False, thread_count=-1,
)

ENTITY_SPECS = {
    "pitcher": ("pitcher_id", "asof_pitcher_n", "asof_pitcher_success_rate"),
    "batter": ("batter_id", "asof_batter_n", "asof_batter_success_rate"),
}


class SeasonDecompositionEncoder:
    """과거 시즌의 선수별 통계를 동결하고, 현재 행에서 당해 시즌 증거를 복원하는 인코더."""

    def __init__(self, entities=("pitcher", "batter"), alpha=SEASON_ALPHA):
        self.entities = list(entities)
        self.alpha = float(alpha)
        self.prior = None
        self.history_tables = {}

    def fit(self, df, target):
        values = np.asarray(target, dtype=float).reshape(-1)
        self.prior = float(values.mean())
        self.history_tables = {}
        for entity in self.entities:
            id_col, _, _ = ENTITY_SPECS[entity]
            working = pd.DataFrame({
                id_col: df[id_col].to_numpy(copy=False),
                "__target": values,
            })
            table = (
                working.dropna(subset=[id_col])
                .groupby(id_col, sort=False)["__target"]
                .agg(history_success="sum", history_n="count")
            )
            self.history_tables[entity] = table
        return self

    def transform(self, df):
        if self.prior is None:
            raise RuntimeError("Encoder must be fitted before transform")

        derived = {}
        for entity in self.entities:
            id_col, count_col, rate_col = ENTITY_SPECS[entity]
            table = self.history_tables[entity]

            h_n_series = df[id_col].map(table["history_n"])
            h_s_series = df[id_col].map(table["history_success"])
            history_n = h_n_series.fillna(0.0).to_numpy(dtype=float)
            history_success = h_s_series.fillna(0.0).to_numpy(dtype=float)

            history_rate = np.divide(
                history_success, history_n,
                out=np.full(len(df), self.prior, dtype=float),
                where=history_n > 0.0,
            )

            raw_n = pd.to_numeric(df[count_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            cumulative_n = np.clip(np.rint(raw_n), 0.0, None)

            raw_rate = pd.to_numeric(df[rate_col], errors="coerce").fillna(self.prior).to_numpy(dtype=float)
            raw_rate = np.clip(raw_rate, 0.0, 1.0)
            cumulative_success = np.rint(cumulative_n * raw_rate)

            history_n_adj = np.minimum(history_n, cumulative_n)
            history_success_adj = np.minimum(history_success, cumulative_success)

            current_n = np.maximum(0.0, cumulative_n - history_n_adj)
            current_success = np.clip(cumulative_success - history_success_adj, 0.0, current_n)

            current_posterior = (current_success + self.alpha * history_rate) / (current_n + self.alpha)
            current_history_gap = current_posterior - history_rate

            prefix = f"season_{entity}_"
            derived[prefix + "history_n"] = history_n
            derived[prefix + "history_rate"] = history_rate
            derived[prefix + "history_confidence"] = history_n / (history_n + self.alpha)
            derived[prefix + "current_n"] = current_n
            derived[prefix + "current_posterior"] = current_posterior
            derived[prefix + "current_history_gap"] = current_history_gap
            derived[prefix + "current_confidence"] = current_n / (current_n + self.alpha)
            derived[prefix + "current_cold_start"] = (current_n == 0.0).astype(np.int8)

        return pd.DataFrame(derived, index=df.index)


def make_temporal_season_features(train_df, target_col=TARGET):
    """학습 데이터 내부: 각 시즌 S는 strictly 이전 시즌(<S)으로만 인코더를 fit."""
    seasons = sorted(train_df["season"].unique())
    chunks = []
    for s in seasons:
        s_mask = train_df["season"] == s
        past_mask = train_df["season"] < s
        if past_mask.sum() == 0:
            encoder = SeasonDecompositionEncoder()
            encoder.prior = float(train_df.loc[s_mask, target_col].mean())
            encoder.history_tables = {
                e: pd.DataFrame({"history_n": pd.Series(dtype=float), "history_success": pd.Series(dtype=float)})
                for e in ("pitcher", "batter")
            }
            chunks.append(encoder.transform(train_df.loc[s_mask]))
        else:
            encoder = SeasonDecompositionEncoder().fit(
                train_df.loc[past_mask], train_df.loc[past_mask, target_col]
            )
            chunks.append(encoder.transform(train_df.loc[s_mask]))

    return pd.concat(chunks, axis=0).loc[train_df.index]


def make_tk_lookup(tk_df, tk_keys):
    lookup = tk_df.groupby(tk_keys).agg(
        tk_fastball_rate=("pitch_type_group", lambda s: (s == "fastball").mean()),
        tk_breaking_rate=("pitch_type_group", lambda s: (s == "breaking").mean()),
        tk_offspeed_rate=("pitch_type_group", lambda s: (s == "offspeed").mean()),
        tk_zone_speed_mean=("zone_speed", "mean"),
        tk_rel_speed_mean=("rel_speed", "mean"),
        tk_spin_rate_mean=("spin_rate", "mean"),
        tk_horz_break_std=("horz_break", "std"),
        tk_vert_break_std=("induced_vert_break", "std"),
        tk_extension_mean=("extension", "mean"),
    ).reset_index()
    assert not lookup.duplicated(tk_keys).any(), "tk_lookup에 중복 카운트 키가 있음"
    return lookup


def build_features(df, global_mean, tk_lookup):
    """train.ipynb/inference.ipynb/script.py의 build_features()와 문자단위 동일."""
    df = df.copy()

    df["is_two_strike"] = (df["strikes_before"] >= 2).astype(int)
    df["is_three_ball"] = (df["balls_before"] >= 3).astype(int)
    df["is_full_count"] = ((df["balls_before"] >= 3) & (df["strikes_before"] >= 2)).astype(int)
    df["count_diff"] = df["strikes_before"] - df["balls_before"]
    df["count_total"] = df["strikes_before"] + df["balls_before"]

    df["win_exp_diff"] = df["home_win_expectancy"] - df["away_win_expectancy"]
    df["abs_score_diff_pitcher"] = df["score_diff_pitcher_team"].abs()
    df["late_and_close"] = ((df["inning"] >= 8) & (df["abs_score_diff_pitcher"] <= 1)).astype(int)

    df["is_high_leverage"] = (df["li"] >= 1.5).astype(int)
    df["li_count_diff"] = df["li"] * df["count_diff"]
    df["li_late_close"] = df["li"] * df["late_and_close"]

    df["same_hand"] = (df["pitcher_hand"] == df["batter_hand"]).astype(int)

    df["pitcher_cold_start"] = df["asof_pitcher_n"].fillna(0).eq(0).astype(int)
    df["batter_cold_start"] = df["asof_batter_n"].fillna(0).eq(0).astype(int)
    df["pitchmix_cold_start"] = df["asof_pitcher_pitchmix_n"].fillna(0).eq(0).astype(int)

    def shrink(rate_col, n_col, k=30):
        n = df[n_col].fillna(0)
        r = df[rate_col].fillna(global_mean)
        return (n * r + k * global_mean) / (n + k)

    df["pitcher_success_rate_smooth"] = shrink("asof_pitcher_success_rate", "asof_pitcher_n")
    df["batter_success_rate_smooth"] = shrink("asof_batter_success_rate", "asof_batter_n")
    df["matchup_success_diff"] = df["pitcher_success_rate_smooth"] - df["batter_success_rate_smooth"]
    df["matchup_middle_diff"] = (
        df["asof_pitcher_middle_rate"].fillna(global_mean)
        - df["asof_batter_middle_rate"].fillna(global_mean)
    )

    df["pitcher_recent_trend"] = df["asof_pitcher_prev1_game_success_rate"] - df["asof_pitcher_prev5_game_success_rate"]
    df["pitcher_recent_trend3"] = df["asof_pitcher_prev3_game_success_rate"] - df["asof_pitcher_prev5_game_success_rate"]

    fb = df["asof_pitcher_fastball_rate"].fillna(0)
    br = df["asof_pitcher_breaking_rate"].fillna(0)
    os_ = df["asof_pitcher_offspeed_rate"].fillna(0)
    df["pitchmix_max_share"] = np.maximum.reduce([fb, br, os_])

    df["month_sin"] = np.sin(2 * np.pi * df["game_month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["game_month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["game_dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["game_dayofweek"] / 7)

    tk_keys = ["balls_before", "strikes_before", "outs_before"]
    tk_cols = [c for c in tk_lookup.columns if c.startswith("tk_")]
    tk_lookup = tk_lookup[tk_keys + tk_cols].copy()
    for k in tk_keys:
        tk_lookup[k] = tk_lookup[k].astype(df[k].dtype)
    orig_index = df.index
    df = df.merge(
        tk_lookup, on=tk_keys, how="left",
        validate="many_to_one", sort=False,
    )
    df.index = orig_index
    df["tk_fastball_dev"] = fb - df["tk_fastball_rate"]
    df["tk_breaking_dev"] = br - df["tk_breaking_rate"]
    df["tk_offspeed_dev"] = os_ - df["tk_offspeed_rate"]

    return df.drop(columns=[ID_COL], errors="ignore")


def kfold_oof(X, X_cb, y, lgb_n_estimators, cb_iterations, cat_idx,
              n_splits=5, random_state=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    X_r = X.reset_index(drop=True)
    X_cb_r = X_cb.reset_index(drop=True)
    y_r = y.reset_index(drop=True)

    lgb_oof = np.zeros(len(X_r))
    cb_oof = np.zeros(len(X_r))
    for fold_i, (tr_idx, oof_idx) in enumerate(kf.split(X_r)):
        ft = time.time()
        m_lgb = lgb.LGBMClassifier(n_estimators=lgb_n_estimators, **LGB_PARAMS)
        m_lgb.fit(X_r.iloc[tr_idx], y_r.iloc[tr_idx])
        lgb_oof[oof_idx] = m_lgb.predict_proba(X_r.iloc[oof_idx])[:, 1]

        tp = Pool(X_cb_r.iloc[tr_idx], y_r.iloc[tr_idx], cat_features=cat_idx)
        m_cb = CatBoostClassifier(iterations=cb_iterations, **CB_PARAMS)
        m_cb.fit(tp)
        cb_oof[oof_idx] = m_cb.predict_proba(X_cb_r.iloc[oof_idx])[:, 1]
        print(f"    KFold {fold_i + 1}/{n_splits} :: {time.time() - ft:.1f}s")

    return lgb_oof, cb_oof, y_r.to_numpy()


def brier_score(y_true, p):
    r = y_true.mean()
    brier = ((p - y_true) ** 2).mean()
    baseline_brier = r * (1 - r)
    return max(0, 100000 * (1 - brier / baseline_brier)), brier


def main():
    print("=" * 70)
    print("v15-10fold-stacking 독립 진단 (main v14 Season Decomposition 기준)")
    print("=" * 70)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    FEATURES = [c for c in test_cols if c != ID_COL]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig", usecols=FEATURES + [TARGET])
    GLOBAL_MEAN_VAL = train.loc[train["season"] != 2024, TARGET].mean()
    print(f"train: {train.shape}  GLOBAL_MEAN_VAL={GLOBAL_MEAN_VAL:.6f}")

    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed"],
    )
    TK_LOOKUP_VAL = make_tk_lookup(tk_raw[tk_raw["season"] <= 2023], TK_KEYS)

    print("\n기본 피처 엔지니어링 (v14 파이프라인)...")
    fe_base = build_features(train, GLOBAL_MEAN_VAL, TK_LOOKUP_VAL)

    print("Season Decomposition 피처 생성 중...")
    t0 = time.time()
    train_split = train[train["season"] <= 2023]
    season_decomp_train = make_temporal_season_features(train_split, TARGET)

    encoder_val = SeasonDecompositionEncoder().fit(train_split, train_split[TARGET])
    val_split = train[train["season"] == 2024]
    season_decomp_val = encoder_val.transform(val_split)

    season_decomp_all = pd.concat([season_decomp_train, season_decomp_val], axis=0).loc[train.index]
    train_fe = pd.concat([fe_base, season_decomp_all], axis=1)
    print(f"  완료 :: {time.time() - t0:.1f}s | 전체 피처: {train_fe.shape[1]}개")

    NEW_COLS = [c for c in train_fe.columns if c not in train.columns]
    ALL_FEATURES = CAT_COLS + [c for c in FEATURES if c not in CAT_COLS] + NEW_COLS

    for c in CAT_COLS:
        train_fe[c] = train_fe[c].astype("category")

    is_val = train_fe["season"] == 2024
    X_train, y_train = train_fe.loc[~is_val, ALL_FEATURES], train_fe.loc[~is_val, TARGET]
    X_val, y_val = train_fe.loc[is_val, ALL_FEATURES], train_fe.loc[is_val, TARGET]

    cat_idx = [ALL_FEATURES.index(c) for c in CAT_COLS]
    X_train_cb = X_train.copy()
    X_val_cb = X_val.copy()
    for c in CAT_COLS:
        X_train_cb[c] = X_train_cb[c].astype(str)
        X_val_cb[c] = X_val_cb[c].astype(str)

    print("\n베이스 모델 검증 학습 (LGB & CB on 2019-2023 -> 2024 val)...")
    t = time.time()
    val_model = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    val_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)], eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    BEST_LGB = val_model.best_iteration_
    print(f"  LGB best_iteration={BEST_LGB} :: {time.time() - t:.1f}s")

    t = time.time()
    train_pool = Pool(X_train_cb, y_train, cat_features=cat_idx)
    val_pool = Pool(X_val_cb, y_val, cat_features=cat_idx)
    cb_val_model = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    cb_val_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    BEST_CB = cb_val_model.get_best_iteration() + 1
    print(f"  CB  best_iteration={BEST_CB} :: {time.time() - t:.1f}s")

    val_pred_lgb = val_model.predict_proba(X_val)[:, 1]
    val_pred_cb = cb_val_model.predict_proba(X_val_cb)[:, 1]
    s_lgb, _ = brier_score(y_val, val_pred_lgb)
    s_cb, _ = brier_score(y_val, val_pred_cb)
    print(f"  LGB solo: {s_lgb:.2f}  CB solo: {s_cb:.2f}")

    # ==========================================
    # 1. WITHOUT: 5-fold OOF (main v14 재현)
    # ==========================================
    print(f"\n{'=' * 60}\n[실험 1] WITHOUT: 5-fold OOF (main v14 재현)\n{'=' * 60}")
    t0 = time.time()
    lgb_oof_5, cb_oof_5, y_oof_5 = kfold_oof(
        X_train, X_train_cb, y_train, BEST_LGB, BEST_CB, cat_idx, n_splits=5
    )
    stack_5 = LogisticRegression()
    stack_5.fit(np.column_stack([lgb_oof_5, cb_oof_5]), y_oof_5)
    preds_A_5 = stack_5.predict_proba(np.column_stack([val_pred_lgb, val_pred_cb]))[:, 1]
    score_A_5, _ = brier_score(y_val, preds_A_5)
    preds_B_5 = stack_5.predict_proba(np.column_stack([lgb_oof_5, cb_oof_5]))[:, 1]
    score_B_5, _ = brier_score(y_oof_5, preds_B_5)
    print(f"  메타러너 계수: coef={stack_5.coef_}, intercept={stack_5.intercept_}")
    print(f"  (A) 2024 홀드아웃: {score_A_5:.2f}")
    print(f"  (B) OOF 독립 게이트: {score_B_5:.2f} (소요: {(time.time() - t0) / 60:.1f}분)")

    # ==========================================
    # 2. WITH: 10-fold OOF
    # ==========================================
    print(f"\n{'=' * 60}\n[실험 2] WITH: 10-fold OOF (v15 제안)\n{'=' * 60}")
    t0 = time.time()
    lgb_oof_10, cb_oof_10, y_oof_10 = kfold_oof(
        X_train, X_train_cb, y_train, BEST_LGB, BEST_CB, cat_idx, n_splits=10
    )
    stack_10 = LogisticRegression()
    stack_10.fit(np.column_stack([lgb_oof_10, cb_oof_10]), y_oof_10)
    preds_A_10 = stack_10.predict_proba(np.column_stack([val_pred_lgb, val_pred_cb]))[:, 1]
    score_A_10, _ = brier_score(y_val, preds_A_10)
    preds_B_10 = stack_10.predict_proba(np.column_stack([lgb_oof_10, cb_oof_10]))[:, 1]
    score_B_10, _ = brier_score(y_oof_10, preds_B_10)
    print(f"  메타러너 계수: coef={stack_10.coef_}, intercept={stack_10.intercept_}")
    print(f"  (A) 2024 홀드아웃: {score_A_10:.2f}")
    print(f"  (B) OOF 독립 게이트: {score_B_10:.2f} (소요: {(time.time() - t0) / 60:.1f}분)")

    # ==========================================
    # 결과 비교 및 판정
    # ==========================================
    diff_A = score_A_10 - score_A_5
    diff_B = score_B_10 - score_B_5

    print("\n" + "=" * 70)
    print("최종 결과 요약")
    print("=" * 70)
    print(f"{'항목':<20} {'5-fold (WITHOUT)':>18} {'10-fold (WITH)':>18} {'diff':>10}")
    print(f"{'(A) 홀드아웃':<20} {score_A_5:>18.2f} {score_A_10:>18.2f} {diff_A:>+10.2f}")
    print(f"{'(B) OOF 게이트':<20} {score_B_5:>18.2f} {score_B_10:>18.2f} {diff_B:>+10.2f}")
    print(f"(main v14 확정 재현 기준: 856.56 / OOF: 2000.23)")

    if diff_B > 0.5:
        verdict = "KEEP"
    else:
        verdict = "REJECT"
    print(f"\n판정(diff_B={diff_B:+.2f}, 기준 >0.5): {verdict}")
    print("=" * 70)

    out_path = os.path.join(os.path.dirname(__file__), "tenfold_stacking_results.csv")
    df_res = pd.DataFrame([
        {
            "experiment": "WITHOUT (5-fold)",
            "score_A_holdout": score_A_5,
            "score_B_oof": score_B_5,
            "coef_lgb": float(stack_5.coef_[0][0]),
            "coef_cb": float(stack_5.coef_[0][1]),
            "intercept": float(stack_5.intercept_[0]),
        },
        {
            "experiment": "WITH (10-fold)",
            "score_A_holdout": score_A_10,
            "score_B_oof": score_B_10,
            "coef_lgb": float(stack_10.coef_[0][0]),
            "coef_cb": float(stack_10.coef_[0][1]),
            "intercept": float(stack_10.intercept_[0]),
        }
    ])
    df_res["diff_A"] = diff_A
    df_res["diff_B"] = diff_B
    df_res["verdict"] = verdict
    df_res.to_csv(out_path, index=False)
    print(f"결과 저장: {out_path}")


if __name__ == "__main__":
    main()
