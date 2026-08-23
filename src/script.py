# script.py
import os

import joblib
import numpy as np
import pandas as pd

ID_COL = "row_id"
TARGET_COL = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state"]


# =======================
# 데이터 로드 유틸
# =======================

def load_test(path):
    """평가 데이터(csv) 로드. 한 행이 투구 하나."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if ID_COL not in df.columns:
        raise ValueError(f"test 데이터에 {ID_COL} 컬럼이 없음: {list(df.columns)[:5]}")
    return df


def load_sample_submission(path):
    """sample_submission.csv 로드 — 제출 파일의 row_id 순서/컬럼 기준."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if list(df.columns[:2]) != [ID_COL, TARGET_COL]:
        raise ValueError(
            f"sample_submission 컬럼이 ({ID_COL}, {TARGET_COL})이 아님: "
            f"{list(df.columns)}")
    return df


# =======================
# 학습 때 사용한 피처 엔지니어링 (그대로) — 반드시 학습 노트북의 build_features()와 동일해야 함
# =======================

def build_features(df, global_mean, tk_lookup):
    """모델 입력 피처 생성. row_id를 제외한 원본 컬럼 + 파생 피처를 만든다."""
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


# =======================
# 제출 파일 생성 유틸
# =======================

def merge_predictions(sub, ids, preds):
    """sample_submission의 row_id 순서에 맞춰 예측 확률 병합.

    예측에 없는 row_id는 sample_submission의 기존 값(placeholder)을 유지한다.
    """
    pred_map = dict(zip(ids, preds))
    values, n_missing = [], 0
    for rid, cur in zip(sub[ID_COL], sub[TARGET_COL]):
        p = pred_map.get(rid)
        if p is None:
            n_missing += 1
            values.append(cur)
        else:
            values.append(p)
    if n_missing:
        print(f" 경고: 예측이 없어 placeholder를 유지한 row_id {n_missing}건")
    sub[TARGET_COL] = values
    return sub


def save_submission(path, sub):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sub.to_csv(path, index=False, encoding="utf-8")


# =======================
# main
# =======================

def main():
    # ---- 경로 변수 (필요에 따라 수정) ----
    TEST_DIR = "./data"            # test.csv, sample_submission.csv 위치
    MODEL_DIR = "./model"          # ensemble.pkl 위치
    OUT_DIR = "./output"
    TEST_PATH = os.path.join(TEST_DIR, "test.csv")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    MODEL_PATH = os.path.join(MODEL_DIR, "ensemble.pkl")
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")

    # ---- 모델 아티팩트 로드 (LightGBM + CatBoost 블렌드 + isotonic 보정기 + 피처 목록 + global_mean + tk_lookup) ----
    print("Load model...")
    artifact = joblib.load(MODEL_PATH)
    lgbm_model = artifact["lgbm_model"]
    cb_model = artifact["catboost_model"]
    blend_w_lgb = artifact["blend_w_lgb"]
    calibration_mode = artifact["calibration_mode"]
    calibrator = artifact["calibrator"]
    calibrator_lgb = artifact["calibrator_lgb"]
    calibrator_cb = artifact["calibrator_cb"]
    cat_cols = artifact["cat_cols"]
    all_features = artifact["all_features"]
    global_mean = artifact["global_mean"]
    tk_lookup = artifact["tk_lookup"]
    print(f" OK. n_features={len(all_features)} calibration_mode={calibration_mode}")

    # ---- 테스트 데이터 로드 ----
    print("Load test data...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)
    print(f" test={len(test)}  submission={len(sub)}")

    # ---- 전처리 & 피처 엔지니어링 (학습과 동일) ----
    print("Build features...")
    ids = test[ID_COL].tolist()
    X = build_features(test, global_mean, tk_lookup)
    X = X[all_features]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    X_cb = X.copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)
    print(f" features={X.shape[1]}")

    # ---- 예측 (LightGBM/CatBoost) + 블렌드/보정 ----
    # calibration_mode == "calibrate_then_blend": 모델별로 먼저 isotonic 보정한 뒤 블렌드.
    # 그 외("blend_then_calibrate"): 먼저 블렌드한 뒤 블렌드 전체에 isotonic 보정 1개 적용
    # (학습 노트북 섹션 6에서 2024 홀드아웃 기준으로 데이터 기반으로 고른 조합).
    print("Inference model...")
    if len(X):
        p_lgb = lgbm_model.predict_proba(X)[:, 1]
        p_cb = cb_model.predict_proba(X_cb)[:, 1]
        if calibration_mode == "calibrate_then_blend":
            preds = blend_w_lgb * calibrator_lgb.predict(p_lgb) + (1 - blend_w_lgb) * calibrator_cb.predict(p_cb)
        else:
            raw_preds = blend_w_lgb * p_lgb + (1 - blend_w_lgb) * p_cb
            preds = calibrator.predict(raw_preds)
    else:
        preds = []
    print(f" preds={len(preds)}")

    # ---- sample_submission 기반 결과 생성 ----
    print("Build submission...")
    sub = merge_predictions(sub, ids, preds)
    save_submission(OUT_PATH, sub)
    print(f"Saved: {OUT_PATH} (rows={len(sub)})")


if __name__ == "__main__":
    main()
