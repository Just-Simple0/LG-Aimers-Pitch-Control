"""LightGBM / CatBoost 하이퍼파라미터 스크리닝 — 롤링 홀드아웃 2-arm 일치 게이트.

배경:
  LGB_PARAMS / CB_PARAMS 는 v1에서 손으로 정한 뒤 한 번도 튜닝되지 않았다
  (lr=0.03, num_leaves=63, min_child_samples=200 / depth=8, l2_leaf_reg=3.0).
  1,475,092행 x 101피처 규모에서 이 값이 최적일 이유가 없다. 특히 LightGBM의
  best_iteration이 172(2024 arm)로 낮게 끝나는 것은 용량이나 학습률 설정이
  최적이 아닐 가능성을 시사한다.

설계 — 이 프로젝트의 알려진 실패 모드에 대한 방어:
  이 저장소는 "홀드아웃에서 격자탐색 최댓값을 고르는" 패턴으로 4번(v8-nn,
  v8-season-workload, v9-middle-trend, v9-reverse-rate) 오판했다. 그래서
    (a) 큰 격자를 돌리지 않는다. 가설별로 **사전 등록한 소수 config**만 본다.
    (b) 정상 arm **2개(2022, 2024) 모두에서 양수**여야 통과시킨다.
        한쪽만 좋은 config는 그 자체로 기각한다(argmax를 고르지 않는다).
    (c) 이건 **스크리닝**이다. 통과한 config만 나중에 전체 파이프라인
        (kfold_oof + 로지스틱 스태킹)으로 재확인한다.

  2023 arm은 베이스 모델이 붕괴하므로(season_drift 진단 참고) 제외한다.

비용 설계:
  스크리닝 단계에서는 kfold_oof/스태킹을 돌리지 않고 **베이스 모델 단독 점수만**
  본다. 스태킹은 두 베이스 예측에 대한 고정된 하류 변환이므로, 베이스가 나아지지
  않으면 스태킹도 나아지지 않는다. 이렇게 하면 config당 수십 초로 끝난다.

한계(정직하게 명시):
  config마다 early stopping을 홀드아웃에서 하므로 절대 점수는 낙관적으로
  부풀어 있다. 다만 이 편향은 baseline 포함 모든 config에 동일하게 걸리므로
  **config 간 상대 비교**에는 쓸 수 있다. 절대값은 신뢰하지 말 것.

사용법:
  .venv311/bin/python -u docs/hpo_screen_diagnostic.py [--seasons 2022,2024]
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

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tenfold_stacking_diagnostic import (  # noqa: E402
    DATA_DIR, ID_COL, TARGET, CAT_COLS, TK_KEYS, LGB_PARAMS, CB_PARAMS,
)
from id_feature_diagnostic import build_season_frame, score_raw  # noqa: E402

# =======================
# 사전 등록 config — 각각 하나의 가설에 대응한다. 격자가 아니다.
# =======================

LGB_CONFIGS = {
    "lgb_base":       dict(),                                                    # 현행
    "lgb_capacity_up": dict(num_leaves=127, min_child_samples=100),              # 용량 부족 가설
    "lgb_capacity_dn": dict(num_leaves=31, min_child_samples=400, reg_lambda=5.0),  # 과적합 가설
    "lgb_slow_lr":    dict(learning_rate=0.015, _cap=4000),                      # lr 과대 가설
    "lgb_colsample":  dict(colsample_bytree=0.6),                                # 101피처 상관 과다 가설
}

CB_CONFIGS = {
    "cb_base":      dict(),                                                      # 현행
    "cb_depth6":    dict(depth=6),                                               # depth 과대 가설
    "cb_depth10":   dict(depth=10),                                              # depth 과소 가설
    "cb_slow_lr":   dict(learning_rate=0.015, _cap=6000),                        # lr 과대 가설
    "cb_l2_strong": dict(l2_leaf_reg=10.0),                                      # 정규화 부족 가설
}

LGB_BASE_CAP = 2000
CB_BASE_CAP = 3000


def split_frame(fe, base_features, S):
    X_all = fe[base_features].copy()
    for c in CAT_COLS:
        X_all[c] = X_all[c].astype("category")
    is_val = fe["season"].to_numpy() == S
    X_tr, X_va = X_all.loc[~is_val], X_all.loc[is_val]
    y_tr, y_va = fe.loc[~is_val, TARGET], fe.loc[is_val, TARGET]

    cat_idx = [base_features.index(c) for c in CAT_COLS]
    X_tr_cb, X_va_cb = X_tr.copy(), X_va.copy()
    for c in CAT_COLS:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
    return X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx


def run_lgb(name, over, X_tr, y_tr, X_va, y_va):
    t = time.time()
    over = dict(over)
    cap = over.pop("_cap", LGB_BASE_CAP)
    params = {**LGB_PARAMS, **over}
    m = lgb.LGBMClassifier(n_estimators=cap, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    best = int(m.best_iteration_)
    s, _ = score_raw(y_va, m.predict_proba(X_va)[:, 1])
    print(f"    {name:<18} best_iter={best:5d}  score={s:9.2f}  :: {time.time() - t:.0f}s")
    del m
    gc.collect()
    return dict(model="lgb", config=name, best_iter=best, score=s, elapsed=time.time() - t)


def run_cb(name, over, X_tr_cb, y_tr, X_va_cb, y_va, cat_idx):
    t = time.time()
    over = dict(over)
    cap = over.pop("_cap", CB_BASE_CAP)
    params = {**CB_PARAMS, **over}
    m = CatBoostClassifier(iterations=cap, early_stopping_rounds=50, **params)
    m.fit(Pool(X_tr_cb, y_tr, cat_features=cat_idx),
          eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True)
    best = m.get_best_iteration() + 1
    s, _ = score_raw(y_va, m.predict_proba(X_va_cb)[:, 1])
    print(f"    {name:<18} best_iter={best:5d}  score={s:9.2f}  :: {time.time() - t:.0f}s")
    del m
    gc.collect()
    return dict(model="cb", config=name, best_iter=best, score=s, elapsed=time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024", help="정상 arm만 (2023은 베이스 모델 붕괴로 제외)")
    ap.add_argument("--out", default="docs/hpo_screen_results.csv")
    args = ap.parse_args()
    seasons = [int(s) for s in args.seasons.split(",")]

    t_all = time.time()
    print("=" * 78)
    print("HPO 스크리닝 — 롤링 홀드아웃 2-arm 일치 게이트 (베이스 모델 단독 점수)")
    print(f"홀드아웃 {seasons} | LGB config {len(LGB_CONFIGS)}개 | CB config {len(CB_CONFIGS)}개")
    print("게이트: 정상 arm 전부에서 baseline 대비 양수여야 통과 (argmax 선택 안 함)")
    print("=" * 78)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig",
                        usecols=features + [TARGET])
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig",
        usecols=["season"] + TK_KEYS + ["pitch_type_group", "rel_speed", "spin_rate",
                 "induced_vert_break", "horz_break", "extension", "zone_speed"])

    rows = []
    for S in seasons:
        print(f"\n{'=' * 78}\n[홀드아웃 S={S}]\n{'=' * 78}")
        fe, base_features = build_season_frame(S, train, tk_raw, features)
        X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

        print("  LightGBM:")
        for name, over in LGB_CONFIGS.items():
            r = run_lgb(name, over, X_tr, y_tr, X_va, y_va)
            r["holdout_season"] = S
            rows.append(r)

        print("  CatBoost:")
        for name, over in CB_CONFIGS.items():
            r = run_cb(name, over, X_tr_cb, y_tr, X_va_cb, y_va, cat_idx)
            r["holdout_season"] = S
            rows.append(r)

        del fe, X_tr, X_va, X_tr_cb, X_va_cb
        gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    print("\n" + "=" * 78)
    print("결과 (베이스 모델 단독, 클리핑 없음)")
    print("=" * 78)
    for model, base in (("lgb", "lgb_base"), ("cb", "cb_base")):
        sub = df[df.model == model]
        piv = sub.pivot(index="config", columns="holdout_season", values="score")
        diff = piv - piv.loc[base]
        diff["arm_최소"] = diff.min(axis=1)
        diff["arm_평균"] = diff[[c for c in piv.columns]].mean(axis=1)
        diff["판정"] = np.where(
            diff.index == base, "BASELINE",
            np.where(diff["arm_최소"] > 0, "PASS", "REJECT"))
        print(f"\n[{model.upper()}] 절대 점수")
        print(piv.to_string(float_format=lambda x: f"{x:9.2f}"))
        print(f"[{model.upper()}] baseline 대비 diff / 판정")
        print(diff.to_string(float_format=lambda x: f"{x:+9.2f}"))

    passed = []
    for model, base in (("lgb", "lgb_base"), ("cb", "cb_base")):
        sub = df[df.model == model]
        piv = sub.pivot(index="config", columns="holdout_season", values="score")
        d = piv - piv.loc[base]
        for cfg in d.index:
            if cfg != base and (d.loc[cfg] > 0).all():
                passed.append((cfg, float(d.loc[cfg].mean())))

    print("\n" + "=" * 78)
    if passed:
        print("스크리닝 통과 (전 arm 양수):")
        for cfg, m in sorted(passed, key=lambda x: -x[1]):
            print(f"  {cfg:<18} arm 평균 diff = {m:+.2f}")
        print("\n다음 단계: 통과 config만 전체 파이프라인(kfold_oof + 로지스틱 스태킹)으로 재확인.")
        print("이 스크리닝 수치는 config별 홀드아웃 early stopping 때문에 절대값이 부풀어 있다.")
    else:
        print("스크리닝 통과 config 없음 — 현행 하이퍼파라미터가 이 가설 집합 내에서는 최선.")
    print(f"총 소요: {(time.time() - t_all) / 60:.1f}분")
    print(f"결과 저장: {args.out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
