# script.py
import os

import joblib
import numpy as np
import pandas as pd

ID_COL = "row_id"
TARGET_COL = "control_success"
CAT_COLS = ["top_bottom", "game_type", "base_state", "pitcher_team_id", "batter_team_id"]
SEASON_ALPHA = 50.0
ENTITY_SPECS = {
    "pitcher": ("pitcher_id", "asof_pitcher_n", "asof_pitcher_success_rate"),
    "batter": ("batter_id", "asof_batter_n", "asof_batter_success_rate"),
}


# =======================
# Season Decomposition 인코더 (v14, 학습 노트북 섹션 3.6과 문자 그대로 동일해야 함)
# =======================

class SeasonDecompositionEncoder:
    """과거 시즌 동결 이력을 기반으로 행 단위 당해 시즌 증거를 복원하는 인코더.

    build_features()와 마찬가지로 notebooks/inference.ipynb, src/script.py에도
    문자 그대로 존재해야 한다 — to_dict()/from_dict()로 model/ensemble.pkl에
    순수 딕셔너리로 직렬화된다(커스텀 클래스를 pickle로 직접 저장하지 않음).
    """

    def __init__(self, entities=("pitcher", "batter"), alpha=SEASON_ALPHA, prior=None, history_tables=None):
        self.entities = list(entities)
        self.alpha = float(alpha)
        self.prior = prior
        self.history_tables = history_tables or {}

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

    def to_dict(self):
        return {
            "entities": self.entities,
            "alpha": self.alpha,
            "prior": self.prior,
            "history_tables": self.history_tables,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            entities=data["entities"],
            alpha=data["alpha"],
            prior=data["prior"],
            history_tables=data["history_tables"],
        )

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

            # history_n보다 cumulative_n이 작으면(신규 선수/이전 시즌 이력이 현재보다 큰 경우) clip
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


# v34: 팀×투수성공률 상호작용 — 학습 노트북 섹션 3.7의 apply 로직과 문자 그대로 동일해야 한다.
def apply_team_pscore_quantiles(values, edges):
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(x), -1, dtype=np.int16)
    good = np.isfinite(x)
    out[good] = np.searchsorted(np.asarray(edges, dtype=float), x[good], side="left").astype(np.int16)
    return out


def apply_team_pscore_lookup(df, encoder):
    qbin = apply_team_pscore_quantiles(df["pitcher_success_rate_smooth"], encoder["edges"])
    key = pd.DataFrame({"batter_team_id": df["batter_team_id"].to_numpy(copy=False), "qbin": qbin})
    merged = key.merge(encoder["table"][["batter_team_id", "qbin", "posterior"]],
                        on=["batter_team_id", "qbin"], how="left", validate="many_to_one")
    return merged["posterior"].fillna(encoder["global_rate"]).to_numpy()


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


def validate_submission(sub, test):
    """제출 직전 fail-fast 검증. 하나라도 위반하면 AssertionError로 즉시 중단한다.

    merge_predictions()가 예측 누락 row_id를 placeholder로 조용히 채우는
    한이 있더라도, 이 검증이 그 결과를 최종적으로 걸러낸다 — 대회 제출
    포맷 위반을 경고로 지나치지 않고 반드시 실패로 만든다.
    """
    test_ids = set(test[ID_COL])
    sub_ids = sub[ID_COL]

    if list(sub.columns) != [ID_COL, TARGET_COL]:
        raise AssertionError(f"출력 컬럼이 [{ID_COL}, {TARGET_COL}] 정확히 2개가 아니다: {list(sub.columns)}")
    if len(sub) != len(test):
        raise AssertionError(f"제출 행 수 불일치: sub={len(sub)}, test={len(test)}")
    if sub_ids.duplicated().any():
        dups = sub_ids[sub_ids.duplicated()].tolist()[:5]
        raise AssertionError(f"제출에 중복 row_id가 있다 (예시 {len(dups)}건): {dups}")
    if set(sub_ids) != test_ids:
        missing = test_ids - set(sub_ids)
        extra = set(sub_ids) - test_ids
        raise AssertionError(
            f"row_id 집합이 test.csv와 다르다: test에만 있음={len(missing)}건, "
            f"sub에만 있음={len(extra)}건"
        )

    preds = pd.to_numeric(sub[TARGET_COL], errors="coerce").to_numpy(dtype=float)
    if np.isnan(preds).any():
        raise AssertionError(f"예측에 NaN이 있다: {int(np.isnan(preds).sum())}건")
    if not np.isfinite(preds).all():
        raise AssertionError("예측에 inf가 있다")
    if (preds < 0.0).any() or (preds > 1.0).any():
        raise AssertionError(f"예측이 [0, 1] 범위를 벗어났다: min={preds.min():.6f}, max={preds.max():.6f}")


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

    # ---- 모델 아티팩트 로드 (LightGBM + CatBoost + 로지스틱 회귀 메타러너(스태킹) + 피처 목록 + global_mean + tk_lookup + season_encoder) ----
    print("Load model...")
    artifact = joblib.load(MODEL_PATH)
    # v28: 시드 평균화 — 여러 시드로 학습한 최종 모델이 있으면 예측을 평균한다.
    # 없으면(v21 이전 아티팩트) 단일 모델로 되돌아간다.
    lgbm_models = artifact.get("lgbm_models") or [artifact["lgbm_model"]]
    cb_models = artifact.get("catboost_models") or [artifact["catboost_model"]]
    stack_model = artifact["stack_model"]
    cat_cols = artifact["cat_cols"]
    all_features = artifact["all_features"]
    global_mean = artifact["global_mean"]
    tk_lookup = artifact["tk_lookup"]
    season_encoder = SeasonDecompositionEncoder.from_dict(artifact["season_encoder_data"])
    team_pscore_encoder = artifact["team_pscore_encoder_data"]
    print(f" OK. n_features={len(all_features)} "
          f"| lgb x{len(lgbm_models)}, cb x{len(cb_models)} (시드 평균)")

    # ---- 테스트 데이터 로드 ----
    print("Load test data...")
    test = load_test(TEST_PATH)
    sub = load_sample_submission(SAMPLE_SUB_PATH)
    print(f" test={len(test)}  submission={len(sub)}")

    # ---- 전처리 & 피처 엔지니어링 (학습과 동일) ----
    print("Build features...")
    ids = test[ID_COL].tolist()
    X = build_features(test, global_mean, tk_lookup)
    # v14: Season Decomposition 피처(16개)를 별도 단계로 이어붙인다 — build_features()
    # 자체는 학습 노트북과 문자 그대로 동일하게 유지(시그니처 불변). season_encoder는
    # 학습 시 2019~2024 전체로 fit해 아티팩트에 저장된 고정 인코더 하나뿐이라, 학습
    # 노트북 섹션 3.6의 시즌별 strictly-이전 컷오프 반복은 여기서는 필요 없다.
    X = pd.concat([X, season_encoder.transform(test)], axis=1)
    # v34: 팀×투수성공률 상호작용 — SeasonDecompositionEncoder와 동일하게 fit된
    # lookup 하나를 행 독립적으로 조회한다(학습 시 시즌별 strictly-이전 반복은 불필요).
    X["team_pscore_posterior"] = apply_team_pscore_lookup(X, team_pscore_encoder)
    X = X[all_features]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    X_cb = X.copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)
    print(f" features={X.shape[1]}")

    # ---- 예측 (LightGBM/CatBoost) + 로지스틱 회귀 메타러너 스태킹 ----
    # v10: 기존 "블렌드 가중치 격자탐색 + isotonic 보정"을 LightGBM/CatBoost 예측 2개를
    # 입력으로 하는 로지스틱 회귀 메타러너로 교체했다(학습 노트북 섹션 6/7 참고).
    # 2024 홀드아웃에서 메타러너의 raw predict_proba(770~780대)가 그 위에 isotonic을
    # 한 번 더 씌운 경우보다 더 좋게 나와(782.47 vs 770.21) 추가 보정 없이 그대로 쓴다.
    print("Inference model...")
    if len(X):
        # v28: 시드별 예측을 평균해 분산항을 1/M로 줄인 뒤 메타러너에 넣는다.
        p_lgb = np.mean([m.predict_proba(X)[:, 1] for m in lgbm_models], axis=0)
        p_cb = np.mean([m.predict_proba(X_cb)[:, 1] for m in cb_models], axis=0)
        X_meta = np.column_stack([p_lgb, p_cb])
        preds = stack_model.predict_proba(X_meta)[:, 1]
    else:
        preds = []
    print(f" preds={len(preds)}")

    # ---- sample_submission 기반 결과 생성 ----
    print("Build submission...")
    sub = merge_predictions(sub, ids, preds)
    validate_submission(sub, test)
    save_submission(OUT_PATH, sub)
    print(f"Saved: {OUT_PATH} (rows={len(sub)})")


if __name__ == "__main__":
    main()
