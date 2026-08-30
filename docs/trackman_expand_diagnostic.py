"""trackman_history lookup 확장 — 롤링 홀드아웃 격리 진단.

사전 등록한 세 가지 독립 변형을 2022/2024 롤링 홀드아웃으로 검증한다.

  T1_recent3
      홀드아웃 시즌 S에 대해 ``S-3 <= trackman season < S``만 lookup에 사용.
  T2_pitcher_hand
      기존 3개 카운트 키에 pitcher_hand를 추가(36 -> 72셀).
  T3_aggregates
      기존 3개 카운트 키를 유지한 채 lookup 집계 9개를 추가.

1단계는 kfold_oof/스태킹 없이 LightGBM·CatBoost 단독 점수만 본다. 스크리닝
통과는 두 base-model 단독 점수의 평균을 variant별로 만들고, 두 홀드아웃 시즌에서
모두 baseline보다 양수이며 2-arm 평균 diff가 +1.0 이상인 경우로 사전 등록했다.
2단계는 baseline을 포함해 스크리닝 통과 변형만 현행 10-fold OOF + LogisticRegression
스태킹으로 확인한다. 최종 채택 후보 게이트는 스태킹 score_raw에 독립적으로 적용한다:
2022와 2024 모두 baseline 대비 양수이고, 두 arm 평균 diff >= +1.0.

중요한 누수 방어:
  * 각 홀드아웃 S마다 GLOBAL_MEAN, Trackman lookup, season decomposition을
    strictly season < S 정보로 다시 만든다.
  * T1의 lookup은 추가로 S-3 이상으로 제한한다.
  * trackman_history의 시즌 범위는 2019~2024인지 assert하고 2025 행은 거부한다.
  * 모든 lookup merge는 validate="many_to_one"을 사용한다.
  * test.csv는 헤더를 읽어 사용 가능한 train feature 이름을 고정하는 데만 사용한다.

공용 함수는 복붙하지 않는다. ``build_features``, ``make_tk_lookup``,
``SeasonDecompositionEncoder``, ``make_temporal_season_features``, ``kfold_oof``는
tenfold_stacking_diagnostic에서 import하고, ``score_raw``는 id_feature_diagnostic에서
import한다. id_feature_diagnostic의 build_season_frame는 lookup 자체를 바꿀 수 없어
의도적으로 재사용하지 않는다.

실행:
  .venv311/bin/python -u docs/trackman_expand_diagnostic.py \
      2>&1 | tee docs/trackman_expand.log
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
from id_feature_diagnostic import score_raw  # noqa: E402


BASELINE = "baseline"
VARIANTS = [BASELINE, "T1_recent3", "T2_pitcher_hand", "T3_aggregates"]
HOLDOUT_SEASONS = [2022, 2024]
EXPECTED_BASELINE = {5: 856.56, 10: 856.42}

TK_HAND_MAP = {"Left": 1, "Right": 2}
TK_HAND_KEY = "pitcher_hand"
TK_HAND_KEYS = TK_KEYS + [TK_HAND_KEY]

# T3에 추가할 집계. 현재 lookup의 9개 집계와 이름이 겹치지 않는다.
#
# - rel_speed/spin_rate 표준편차: 같은 카운트 셀 안의 구위 변동성
# - rel_height/rel_side 평균 및 induced_vert_break/horz_break 평균: 릴리스
#   위치와 평균 무브먼트의 중심값
# - 세 구종군별 rel_speed 평균: 전체 셀 평균만으로 사라지는 구종군별 속도
#   구조를 보존. 현재 투구의 실제 구종은 사용하지 않고, 셀의 과거 분포만 집계한다.
T3_EXTRA_AGGREGATES = [
    "tk_rel_speed_std",
    "tk_spin_rate_std",
    "tk_rel_height_mean",
    "tk_rel_side_mean",
    "tk_induced_vert_break_mean",
    "tk_horz_break_mean",
    "tk_fastball_rel_speed_mean",
    "tk_breaking_rel_speed_mean",
    "tk_offspeed_rel_speed_mean",
]

TK_USECOLS = [
    "season",
    *TK_KEYS,
    "pitcher_hand",
    "pitch_type_group",
    "rel_speed",
    "spin_rate",
    "induced_vert_break",
    "horz_break",
    "extension",
    "rel_height",
    "rel_side",
    "zone_speed",
]


def valid_count_mask(df):
    """train/test가 실제로 사용하는 36개 카운트 조합의 범위만 남긴다.

    Trackman 원본에는 오류/센티넬로 보이는 소수의 balls=4, strikes=3,
    outs>=3 행이 있다. train/test에는 이 값이 없으므로 해당 행은 lookup에
    들어가도 어떤 입력 행과도 병합되지 않는다. 셀 수와 셀당 표본 수를 과제의
    36/72 유효 격자 기준으로 보고하기 위해 lookup 생성 전에 제외한다.
    """
    return (
        df["balls_before"].between(0, 3)
        & df["strikes_before"].between(0, 2)
        & df["outs_before"].between(0, 2)
    )


def normalize_trackman_hands(tk_raw):
    """Trackman의 Left/Right 문자열을 train의 1/2 코드로 정규화한다."""
    tk = tk_raw.copy()
    raw_values = set(tk[TK_HAND_KEY].dropna().unique())
    if not raw_values.issubset(TK_HAND_MAP):
        raise ValueError(f"예상하지 못한 Trackman pitcher_hand 값: {sorted(raw_values)}")
    tk[TK_HAND_KEY] = tk[TK_HAND_KEY].map(TK_HAND_MAP).astype("int8")
    if tk[TK_HAND_KEY].isna().any():
        raise AssertionError("Trackman pitcher_hand 정규화 후 결측이 생겼다")
    return tk


def make_t3_lookup(tk_df, tk_keys=TK_KEYS):
    """기존 lookup에 사전 등록한 9개 T3 집계를 붙인다.

    기존 9개 집계는 tenfold_stacking_diagnostic.make_tk_lookup()를 직접 호출해
    동일성을 보장하고, T3의 추가 열만 이 함수에서 계산한다.
    """
    keys = list(tk_keys)
    base = make_tk_lookup(tk_df, keys)

    work = tk_df.copy()
    for group in ("fastball", "breaking", "offspeed"):
        work[f"__{group}_rel_speed"] = work["rel_speed"].where(
            work["pitch_type_group"].eq(group)
        )

    extra = (
        work.groupby(keys, sort=False)
        .agg(
            tk_rel_speed_std=("rel_speed", "std"),
            tk_spin_rate_std=("spin_rate", "std"),
            tk_rel_height_mean=("rel_height", "mean"),
            tk_rel_side_mean=("rel_side", "mean"),
            tk_induced_vert_break_mean=("induced_vert_break", "mean"),
            tk_horz_break_mean=("horz_break", "mean"),
            tk_fastball_rel_speed_mean=("__fastball_rel_speed", "mean"),
            tk_breaking_rel_speed_mean=("__breaking_rel_speed", "mean"),
            tk_offspeed_rel_speed_mean=("__offspeed_rel_speed", "mean"),
        )
        .reset_index()
    )
    lookup = base.merge(
        extra,
        on=keys,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    assert not lookup.duplicated(keys).any(), "T3 lookup 키가 중복되었다"
    missing_extra = lookup[T3_EXTRA_AGGREGATES].isna().sum()
    if int(missing_extra.sum()) > 0:
        print(f"  경고: T3 추가 집계 결측 수:\n{missing_extra[missing_extra > 0]}")
    return lookup


def lookup_summary(tk_cut, keys, variant, cutoff_label):
    """lookup 셀 수와 셀당 표본 수를 기록한다."""
    keys = list(keys)
    counts = tk_cut.groupby(keys, sort=False, dropna=False).size()
    if set(keys) == set(TK_KEYS):
        possible = 36
    elif set(keys) == set(TK_HAND_KEYS):
        possible = 72
    else:
        possible = np.nan
    return {
        "lookup_variant": variant,
        "lookup_cutoff": cutoff_label,
        "lookup_keys": "+".join(keys),
        "lookup_rows": int(len(tk_cut)),
        "lookup_cells": int(len(counts)),
        "lookup_possible_cells": possible,
        "lookup_mean_rows_per_cell": float(counts.mean()),
        "lookup_median_rows_per_cell": float(counts.median()),
        "lookup_min_rows_per_cell": int(counts.min()),
        "lookup_max_rows_per_cell": int(counts.max()),
    }


def make_variant_lookup(S, tk_raw, variant):
    """홀드아웃 S용으로 누수 없는 variant lookup을 만든다."""
    prior = tk_raw.loc[tk_raw["season"] < S].copy()
    if prior.empty:
        raise AssertionError(f"S={S} 이전 Trackman 행이 없다")
    assert int(prior["season"].max()) < S, "prior lookup에 홀드아웃 이후 시즌이 섞였다"

    if variant == BASELINE:
        tk_cut = prior.loc[valid_count_mask(prior)].copy()
        keys = TK_KEYS
        lookup = make_tk_lookup(tk_cut, keys)
        cutoff_label = f"season<{S}"
    elif variant == "T1_recent3":
        lower = S - 3
        tk_cut = prior.loc[
            (prior["season"] >= lower) & valid_count_mask(prior)
        ].copy()
        assert ((tk_cut["season"] >= lower) & (tk_cut["season"] < S)).all()
        keys = TK_KEYS
        lookup = make_tk_lookup(tk_cut, keys)
        cutoff_label = f"{lower}<=season<{S}"
    elif variant == "T2_pitcher_hand":
        tk_cut = prior.loc[valid_count_mask(prior)].copy()
        keys = TK_HAND_KEYS
        lookup = make_tk_lookup(tk_cut, keys)
        cutoff_label = f"season<{S}"
    elif variant == "T3_aggregates":
        tk_cut = prior.loc[valid_count_mask(prior)].copy()
        keys = TK_KEYS
        lookup = make_t3_lookup(tk_cut, keys)
        cutoff_label = f"season<{S}"
    else:
        raise ValueError(variant)

    assert not lookup.duplicated(keys).any(), f"{variant} lookup key 중복"
    meta = lookup_summary(tk_cut, keys, variant, cutoff_label)
    meta["lookup_fallback_rows"] = 0
    return lookup, meta


def override_hand_lookup(df, fe_fallback, hand_lookup):
    """T2의 4-key lookup을 기존 공용 build_features 결과에 안전하게 덮어쓴다.

    공용 build_features()는 현행 3-key lookup을 전제로 하므로, 먼저 같은 시즌
    cutoff의 3-key fallback으로 일반 피처를 만든 뒤, T2의 4-key 값이 존재하는
    행만 tk_* 열에 덮어쓴다. 희귀한 unseen hand/count 조합은 fallback 값을 쓰며,
    양쪽 merge 모두 many_to_one을 강제한다.
    """
    lookup_keys = list(TK_HAND_KEYS)
    tk_cols = [c for c in hand_lookup.columns if c.startswith("tk_")]
    required = {
        "tk_fastball_rate",
        "tk_breaking_rate",
        "tk_offspeed_rate",
        "tk_zone_speed_mean",
        "tk_rel_speed_mean",
        "tk_spin_rate_mean",
        "tk_horz_break_std",
        "tk_vert_break_std",
        "tk_extension_mean",
    }
    if not required.issubset(tk_cols):
        raise AssertionError(f"T2 lookup에 기존 tk 열이 부족하다: {required - set(tk_cols)}")

    left = df[lookup_keys].copy()
    left["__row_number"] = np.arange(len(left), dtype=np.int64)
    right = hand_lookup[lookup_keys + tk_cols].copy()
    for key in lookup_keys:
        right[key] = right[key].astype(left[key].dtype)

    merged = left.merge(
        right,
        on=lookup_keys,
        how="left",
        sort=False,
        validate="many_to_one",
    )
    merged = merged.sort_values("__row_number", kind="stable")
    assert np.array_equal(
        merged["__row_number"].to_numpy(), np.arange(len(df), dtype=np.int64)
    ), "T2 lookup merge가 행 순서를 바꿨다"
    missing_rows = int(merged["tk_fastball_rate"].isna().sum())

    # T2 lookup에 값이 있는 행은 전부 교체하고, 없는 행은 3-key fallback을 유지한다.
    for col in tk_cols:
        custom = merged[col].to_numpy()
        fallback = fe_fallback[col].to_numpy()
        fe_fallback[col] = np.where(pd.isna(custom), fallback, custom)

    fb = df["asof_pitcher_fastball_rate"].fillna(0)
    br = df["asof_pitcher_breaking_rate"].fillna(0)
    os_ = df["asof_pitcher_offspeed_rate"].fillna(0)
    fe_fallback["tk_fastball_dev"] = fb.to_numpy() - fe_fallback["tk_fastball_rate"].to_numpy()
    fe_fallback["tk_breaking_dev"] = br.to_numpy() - fe_fallback["tk_breaking_rate"].to_numpy()
    fe_fallback["tk_offspeed_dev"] = os_.to_numpy() - fe_fallback["tk_offspeed_rate"].to_numpy()
    return fe_fallback, missing_rows


def build_variant_features(df, global_mean, lookup, variant, fallback_lookup):
    """공용 build_features를 사용해 variant별 feature frame을 만든다."""
    if variant != "T2_pitcher_hand":
        return build_features(df, global_mean, lookup), 0

    # T2도 공용 build_features를 사용하고, 4-key 부분만 최소 범위에서 확장한다.
    fallback = build_features(df, global_mean, fallback_lookup)
    return override_hand_lookup(df, fallback, lookup)


def make_season_context(S, train, tk_raw, features):
    """한 홀드아웃 시즌의 공통 시간 분해 결과를 한 번만 계산한다."""
    sub = train.loc[train["season"] <= S]
    tr = train.loc[train["season"] < S]
    va = train.loc[train["season"] == S]
    if tr.empty or va.empty:
        raise AssertionError(f"S={S} train/validation 분할이 비었다")

    global_mean = float(tr[TARGET].mean())
    fallback_lookup = make_tk_lookup(
        tk_raw.loc[(tk_raw["season"] < S) & valid_count_mask(tk_raw)], TK_KEYS
    )

    t0 = time.time()
    season_decomp_tr = make_temporal_season_features(tr, TARGET)
    encoder_val = SeasonDecompositionEncoder().fit(tr, tr[TARGET])
    season_decomp_va = encoder_val.transform(va)
    season_decomp = pd.concat([season_decomp_tr, season_decomp_va], axis=0).loc[sub.index]
    print(
        f"  공통 시즌 프레임 준비 :: S={S} train={len(tr):,} val={len(va):,} "
        f"global_mean={global_mean:.6f} decomp={time.time() - t0:.1f}s"
    )
    return {
        "S": S,
        "sub": sub,
        "tr": tr,
        "va": va,
        "global_mean": global_mean,
        "fallback_lookup": fallback_lookup,
        "season_decomp": season_decomp,
        "features": features,
    }


def build_variant_frame(context, tk_raw, variant):
    """lookup를 variant별로 바꾸는 새 season-frame 생성기."""
    S = context["S"]
    lookup, lookup_meta = make_variant_lookup(S, tk_raw, variant)
    fe, fallback_rows = build_variant_features(
        context["sub"],
        context["global_mean"],
        lookup,
        variant,
        context["fallback_lookup"],
    )
    lookup_meta["lookup_fallback_rows"] = int(fallback_rows)

    fe = pd.concat([fe, context["season_decomp"]], axis=1)
    if not fe.index.equals(context["sub"].index):
        raise AssertionError(f"{variant} feature index가 원본 순서와 다르다")

    new_cols = [c for c in fe.columns if c not in context["sub"].columns]
    base_features = (
        CAT_COLS
        + [c for c in context["features"] if c not in CAT_COLS]
        + new_cols
    )
    if len(base_features) != len(set(base_features)):
        raise AssertionError(f"{variant} feature list에 중복이 있다")
    print(
        f"    {variant:<18} lookup={lookup_meta['lookup_cells']}/"
        f"{lookup_meta['lookup_possible_cells']}셀 "
        f"평균={lookup_meta['lookup_mean_rows_per_cell']:.1f}행/셀 "
        f"features={len(base_features)} fallback={fallback_rows:,}행"
    )
    return fe, base_features, lookup_meta


def split_frame(fe, base_features, S):
    """공통 feature frame을 S holdout train/validation 입력으로 나눈다."""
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


def result_base(stage, variant, S, model, score, lookup_meta, n_features, scope="holdout"):
    row = {
        "stage": stage,
        "variant": variant,
        "holdout_season": S,
        "model": model,
        "scope": scope,
        "score_raw": float(score),
        "diff_vs_baseline": np.nan,
        "n_features": int(n_features),
    }
    row.update(lookup_meta)
    return row


def run_screen(variant, context, tk_raw):
    """1단계: validation early stopping + 두 base model 단독 score_raw."""
    S = context["S"]
    t0 = time.time()
    fe, base_features, lookup_meta = build_variant_frame(context, tk_raw, variant)
    X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

    print(f"  [스크리닝] {variant} :: base model 단독, S={S}")
    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_lgb = int(m_lgb.best_iteration_)
    p_lgb = m_lgb.predict_proba(X_va)[:, 1]
    s_lgb, _ = score_raw(y_va, p_lgb)

    m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
    m_cb.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_idx),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx),
        use_best_model=True,
    )
    best_cb = int(m_cb.get_best_iteration() + 1)
    p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
    s_cb, _ = score_raw(y_va, p_cb)

    print(
        f"    {variant:<18} lgb_it={best_lgb:4d} cb_it={best_cb:4d} "
        f"solo={s_lgb:9.2f}/{s_cb:9.2f} "
        f"elapsed={(time.time() - t0):.0f}s"
    )

    rows = [
        result_base("screen", variant, S, "lgb", s_lgb, lookup_meta, len(base_features)),
        result_base("screen", variant, S, "cb", s_cb, lookup_meta, len(base_features)),
    ]
    cache = {
        "best_lgb": best_lgb,
        "best_cb": best_cb,
        "p_lgb": p_lgb,
        "p_cb": p_cb,
        "y_val": y_va.to_numpy(copy=True),
        "n_features": len(base_features),
        "lookup_meta": lookup_meta,
    }

    del fe, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, m_lgb, m_cb
    gc.collect()
    return rows, cache


def screen_decisions(screen_df):
    """screen 결과로 variant별 full-pipeline 확인 대상을 독립 판정한다."""
    scores = screen_df.pivot_table(
        index=["variant", "model"], columns="holdout_season", values="score_raw"
    )
    base = scores.loc[(BASELINE, "lgb")].to_numpy(dtype=float)
    base_cb = scores.loc[(BASELINE, "cb")].to_numpy(dtype=float)
    seasons = list(scores.columns)

    rows = []
    for variant in VARIANTS:
        lgb_scores = scores.loc[(variant, "lgb"), seasons].to_numpy(dtype=float)
        cb_scores = scores.loc[(variant, "cb"), seasons].to_numpy(dtype=float)
        lgb_diff = lgb_scores - base
        cb_diff = cb_scores - base_cb
        composite_diff = (lgb_diff + cb_diff) / 2.0
        passed = bool((composite_diff > 0).all() and composite_diff.mean() >= 1.0)
        rows.append(
            {
                "variant": variant,
                "screen_diff_lgb_2022": float(lgb_diff[seasons.index(2022)]),
                "screen_diff_lgb_2024": float(lgb_diff[seasons.index(2024)]),
                "screen_diff_cb_2022": float(cb_diff[seasons.index(2022)]),
                "screen_diff_cb_2024": float(cb_diff[seasons.index(2024)]),
                "screen_diff_composite_2022": float(composite_diff[seasons.index(2022)]),
                "screen_diff_composite_2024": float(composite_diff[seasons.index(2024)]),
                "screen_diff_composite_mean": float(composite_diff.mean()),
                "screen_verdict": (
                    "BASELINE" if variant == BASELINE else ("PASS" if passed else "REJECT")
                ),
            }
        )
    return pd.DataFrame(rows)


def run_confirm(variant, context, tk_raw, cache, n_splits):
    """2단계: cached validation predictions + fresh kfold_oof + LogisticRegression."""
    S = context["S"]
    t0 = time.time()
    fe, base_features, lookup_meta = build_variant_frame(context, tk_raw, variant)
    X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

    if len(y_va) != len(cache["y_val"]) or not np.array_equal(
        y_va.to_numpy(), cache["y_val"]
    ):
        raise AssertionError(f"{variant}@{S}: 스크리닝/확인 validation 행이 달라졌다")

    p_lgb = cache["p_lgb"]
    p_cb = cache["p_cb"]
    s_lgb, _ = score_raw(y_va, p_lgb)
    s_cb, _ = score_raw(y_va, p_cb)

    print(
        f"  [확인] {variant} :: KFold({n_splits}) OOF + LogisticRegression, S={S}"
    )
    lgb_oof, cb_oof, y_oof = kfold_oof(
        X_tr,
        X_tr_cb,
        y_tr,
        cache["best_lgb"],
        cache["best_cb"],
        cat_idx,
        n_splits=n_splits,
    )
    stack = LogisticRegression().fit(np.column_stack([lgb_oof, cb_oof]), y_oof)
    p_final = stack.predict_proba(np.column_stack([p_lgb, p_cb]))[:, 1]
    p_oof_stack = stack.predict_proba(np.column_stack([lgb_oof, cb_oof]))[:, 1]

    s_stack, brier = score_raw(y_va, p_final)
    s_oof, oof_brier = score_raw(y_oof, p_oof_stack)
    pred_mean = float(p_final.mean())
    actual_mean = float(y_va.mean())
    elapsed_min = (time.time() - t0) / 60.0
    print(
        f"    {variant:<18} lgb_it={cache['best_lgb']:4d} cb_it={cache['best_cb']:4d} "
        f"solo={s_lgb:9.2f}/{s_cb:9.2f} stacked={s_stack:9.2f} "
        f"OOF={s_oof:9.2f} bias={pred_mean - actual_mean:+.4f} "
        f"coef={stack.coef_[0]} intercept={stack.intercept_[0]:+.4f} "
        f"elapsed={elapsed_min:.1f}분"
    )

    rows = [
        result_base("confirm", variant, S, "lgb", s_lgb, lookup_meta, len(base_features)),
        result_base("confirm", variant, S, "cb", s_cb, lookup_meta, len(base_features)),
        result_base("confirm", variant, S, "stacked", s_stack, lookup_meta, len(base_features)),
        result_base(
            "confirm",
            variant,
            S,
            "stacked_oof",
            s_oof,
            lookup_meta,
            len(base_features),
            scope="oof",
        ),
    ]
    for row in rows:
        row.update(
            {
                "lgb_iter": cache["best_lgb"],
                "cb_iter": cache["best_cb"],
                "brier": brier if row["model"] == "stacked" else np.nan,
                "oof_brier": oof_brier if row["model"] == "stacked_oof" else np.nan,
                "pred_mean": pred_mean if row["model"] == "stacked" else np.nan,
                "actual_mean": actual_mean if row["model"] == "stacked" else np.nan,
                "bias": pred_mean - actual_mean if row["model"] == "stacked" else np.nan,
                "coef_lgb": float(stack.coef_[0][0]) if row["model"] == "stacked" else np.nan,
                "coef_cb": float(stack.coef_[0][1]) if row["model"] == "stacked" else np.nan,
                "intercept": float(stack.intercept_[0]) if row["model"] == "stacked" else np.nan,
                "lgb_iter": cache["best_lgb"],
                "cb_iter": cache["best_cb"],
            }
        )

    del fe, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va
    del lgb_oof, cb_oof, y_oof, stack, p_final, p_oof_stack
    gc.collect()
    return rows


def add_diffs(df, stage, model=None, scope="holdout"):
    """baseline 대비 diff를 같은 stage/model/scope 내에서 계산한다."""
    mask = (df["stage"] == stage) & (df["scope"] == scope)
    if model is not None:
        mask &= df["model"] == model
    sub = df.loc[mask].copy()
    if sub.empty:
        return df
    key_cols = ["holdout_season", "model", "scope"]
    if model is not None:
        base = sub.loc[sub["variant"] == BASELINE, key_cols + ["score_raw"]].rename(
            columns={"score_raw": "__base_score"}
        )
        merged = sub[key_cols + ["variant"]].merge(base, on=key_cols, how="left", validate="many_to_one")
    else:
        base = sub.loc[sub["variant"] == BASELINE, ["holdout_season", "scope", "score_raw"]].rename(
            columns={"score_raw": "__base_score"}
        )
        merged = sub[["holdout_season", "scope", "variant"]].merge(
            base, on=["holdout_season", "scope"], how="left", validate="many_to_one"
        )
    diffs = merged["score_raw"] if "score_raw" in merged else np.nan
    # 위 merge는 score_raw를 포함하지 않은 경우가 있으므로 index-aligned로 직접 대입한다.
    if model is not None:
        base_map = base.set_index(key_cols)["__base_score"]
        values = [base_map.get((r["holdout_season"], r["model"], r["scope"]), np.nan)
                  for _, r in sub.iterrows()]
    else:
        base_map = base.set_index(["holdout_season", "scope"])["__base_score"]
        values = [base_map.get((r["holdout_season"], r["scope"]), np.nan)
                  for _, r in sub.iterrows()]
    df.loc[sub.index, "diff_vs_baseline"] = sub["score_raw"].to_numpy() - np.asarray(values)
    return df


def final_decisions(confirm_df):
    """스태킹 holdout score_raw에 사전 등록 최종 게이트를 적용한다."""
    sub = confirm_df.loc[
        (confirm_df["model"] == "stacked") & (confirm_df["scope"] == "holdout")
    ]
    scores = sub.pivot(index="variant", columns="holdout_season", values="score_raw")
    base = scores.loc[BASELINE]
    rows = []
    for variant in VARIANTS:
        if variant not in scores.index:
            rows.append(
                {
                    "variant": variant,
                    "confirm_score_2022": np.nan,
                    "confirm_score_2024": np.nan,
                    "confirm_diff_2022": np.nan,
                    "confirm_diff_2024": np.nan,
                    "confirm_diff_mean": np.nan,
                    "final_verdict": "REJECT_SCREEN",
                }
            )
            continue
        d = scores.loc[variant] - base
        passed = bool((d > 0).all() and float(d.mean()) >= 1.0)
        rows.append(
            {
                "variant": variant,
                "confirm_score_2022": float(scores.loc[variant, 2022]),
                "confirm_score_2024": float(scores.loc[variant, 2024]),
                "confirm_diff_2022": float(d[2022]),
                "confirm_diff_2024": float(d[2024]),
                "confirm_diff_mean": float(d.mean()),
                "final_verdict": (
                    "BASELINE" if variant == BASELINE else ("CANDIDATE" if passed else "REJECT")
                ),
            }
        )
    return pd.DataFrame(rows)


def print_screen_table(screen_df, decisions):
    print("\n" + "=" * 100)
    print("1단계 스크리닝 — base model 단독 score_raw")
    print("=" * 100)
    piv = screen_df.pivot_table(index=["variant", "model"], columns="holdout_season", values="score_raw")
    base = piv.loc[(BASELINE, "lgb")]
    base_cb = piv.loc[(BASELINE, "cb")]
    rows = []
    for variant in VARIANTS:
        lgb = piv.loc[(variant, "lgb")]
        cb = piv.loc[(variant, "cb")]
        rows.append(
            {
                "variant": variant,
                "LGB@2022": lgb[2022],
                "LGBdiff22": lgb[2022] - base[2022],
                "LGB@2024": lgb[2024],
                "LGBdiff24": lgb[2024] - base[2024],
                "CB@2022": cb[2022],
                "CBdiff22": cb[2022] - base_cb[2022],
                "CB@2024": cb[2024],
                "CBdiff24": cb[2024] - base_cb[2024],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\n스크리닝 composite = (LGB diff + CB diff) / 2; 두 arm 양수 AND 평균 >= +1.0")
    print(decisions.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


def print_confirm_table(confirm_df, decisions):
    print("\n" + "=" * 100)
    print("2단계 확인 — 10-fold OOF + LogisticRegression stacked score_raw")
    print("=" * 100)
    sub = confirm_df.loc[(confirm_df["model"] == "stacked") & (confirm_df["scope"] == "holdout")]
    piv = sub.pivot(index="variant", columns="holdout_season", values="score_raw")
    base = piv.loc[BASELINE]
    display = piv.copy()
    display["diff_2022"] = piv[2022] - base[2022]
    display["diff_2024"] = piv[2024] - base[2024]
    display["diff_mean"] = display[["diff_2022", "diff_2024"]].mean(axis=1)
    print(display.to_string(float_format=lambda x: f"{x:+.2f}"))
    print("\n최종 게이트: 두 arm 모두 양수 AND 두 arm 평균 diff >= +1.0")
    print(decisions.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=10)
    ap.add_argument("--out", default="docs/trackman_expand_results.csv")
    args = ap.parse_args()
    seasons = [int(x) for x in args.seasons.split(",")]
    if seasons != HOLDOUT_SEASONS:
        raise ValueError("이 실험은 2022,2024 두 정상 arm만 사용한다.")
    if args.n_splits not in (5, 10):
        raise ValueError("n_splits는 5 또는 10만 허용한다.")

    t_all = time.time()
    print("=" * 100)
    print("trackman_history 활용 확장 — 롤링 홀드아웃 격리 검증")
    print(f"holdout={seasons} | variants={VARIANTS} | n_splits={args.n_splits}")
    print("2023은 season_drift_diagnostic에서 베이스 모델 붕괴가 확인되어 제외")
    print("2025 Trackman 사용 금지 / 모든 lookup은 각 S의 season < S 재생성")
    print("T3 추가 집계 9개:", ", ".join(T3_EXTRA_AGGREGATES))
    print("=" * 100)

    test_cols = pd.read_csv(
        os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0
    ).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train.csv"),
        encoding="utf-8-sig",
        usecols=features + [TARGET],
    )
    train_hands = set(train[TK_HAND_KEY].dropna().unique())
    if not train_hands.issubset(set(TK_HAND_MAP.values())):
        raise ValueError(f"train pitcher_hand 값이 예상 범위를 벗어났다: {train_hands}")

    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"),
        encoding="utf-8-sig",
        usecols=TK_USECOLS,
    )
    tk_raw = normalize_trackman_hands(tk_raw)
    tk_seasons = set(tk_raw["season"].dropna().unique())
    if not tk_seasons.issubset(set(range(2019, 2025))):
        raise AssertionError(f"허용 범위 밖 Trackman season: {sorted(tk_seasons)}")
    if tk_raw["season"].max() >= 2025:
        raise AssertionError("2025 Trackman 데이터가 발견되었다")

    print(f"train={train.shape} | Trackman={tk_raw.shape} | Trackman seasons={sorted(tk_seasons)}")
    print("Trackman hand map:", TK_HAND_MAP, "| train pitcher_hand:", sorted(train_hands))
    print("T3 집계 선택 근거: 셀 내부 구위 변동성 + 릴리스 중심 + 구종군별 평균 구속")

    screen_rows = []
    screen_cache = {}
    for S in seasons:
        print(f"\n{'=' * 100}\n[1단계 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 100}")
        context = make_season_context(S, train, tk_raw, features)
        for variant in VARIANTS:
            rows, cache = run_screen(variant, context, tk_raw)
            screen_rows.extend(rows)
            screen_cache[(variant, S)] = cache
        del context
        gc.collect()

    screen_df = pd.DataFrame(screen_rows)
    screen_decision_df = screen_decisions(screen_df)
    print_screen_table(screen_df, screen_decision_df)
    passed = screen_decision_df.loc[
        screen_decision_df["screen_verdict"] == "PASS", "variant"
    ].tolist()
    confirm_variants = [BASELINE] + passed
    print(f"\n2단계 확인 대상(스크리닝 통과만): {confirm_variants}")

    confirm_rows = []
    for S in seasons:
        print(f"\n{'=' * 100}\n[2단계 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 100}")
        context = make_season_context(S, train, tk_raw, features)
        # baseline을 항상 먼저 실행하고, S=2024에서 현행 10-fold 기준을 즉시 검사한다.
        for variant in confirm_variants:
            rows = run_confirm(variant, context, tk_raw, screen_cache[(variant, S)], args.n_splits)
            confirm_rows.extend(rows)
            if S == 2024 and variant == BASELINE:
                stacked = [r["score_raw"] for r in rows if r["model"] == "stacked"][0]
                expected = EXPECTED_BASELINE[args.n_splits]
                if not np.isclose(stacked, expected, atol=0.01):
                    interim = pd.concat([screen_df, pd.DataFrame(confirm_rows)], ignore_index=True)
                    interim.to_csv(args.out, index=False)
                    raise RuntimeError(
                        f"2024 baseline 재현 실패: got={stacked:.2f}, expected={expected:.2f}. "
                        "원인 확인 전 나머지 변형을 실행하지 않는다."
                    )
                print(f"  baseline@2024 재현 통과: {stacked:.2f} (기준 {expected:.2f})")
        del context
        gc.collect()

    confirm_df = pd.DataFrame(confirm_rows)
    all_df = pd.concat([screen_df, confirm_df], ignore_index=True, sort=False)
    for model in ("lgb", "cb"):
        all_df = add_diffs(all_df, "screen", model=model, scope="holdout")
        all_df = add_diffs(all_df, "confirm", model=model, scope="holdout")
    for model, scope in (("stacked", "holdout"), ("stacked_oof", "oof")):
        all_df = add_diffs(all_df, "confirm", model=model, scope=scope)
    final_decision_df = final_decisions(confirm_df)
    print_confirm_table(confirm_df, final_decision_df)

    all_df.to_csv(args.out, index=False)
    print(f"\n결과 저장: {args.out}")
    print(f"총 소요: {(time.time() - t_all) / 60:.1f}분")
    print("=" * 100)

    candidates = final_decision_df.loc[
        final_decision_df["final_verdict"] == "CANDIDATE", "variant"
    ].tolist()
    if candidates:
        print("최종 게이트 통과 후보:", ", ".join(candidates))
        print("주의: 로컬 후보일 뿐이며 파이프라인 파일에는 반영하지 않았다.")
    else:
        print("최종 게이트 통과 후보 없음 — T1/T2/T3 전부 기각.")


if __name__ == "__main__":
    main()
