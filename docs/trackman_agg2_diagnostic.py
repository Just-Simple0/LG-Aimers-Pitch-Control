"""T4: trackman lookup 집계 2차 확장 — v21(T3, 18개 집계) 위에서 3개 독립 변형 검증.

배경(README/results.tsv v20/v21 참조):
  v21에서 lookup 집계를 9->18개로 늘려(T3) Dacon 실측 995.78(+18.29, 역대 최고)을
  얻었다. 같은 라운드에서 lookup을 최근 3시즌으로 제한(T1)하거나 pitcher_hand를
  키에 추가(T2, 36->72셀)하는 시도는 모두 기각됐다 — 이 데이터에서 통하는 유일한
  방향은 "36셀을 유지한 채 집계만 추가"하는 것이었다. T4는 그 방향을 이어간다.

사전 등록 변형(격자탐색이 아니라 각각 독립 가설/독립 판정):
  T4a_group_movement  fastball/breaking/offspeed 각각의 horz_break/induced_vert_break
                       평균(6개). T3가 구종군별로 구속만 분해했던 것을 무브먼트로 확장.
  T4b_variance_drop    tk_extension_std, tk_zone_speed_std, tk_speed_drop_mean(=
                       rel_speed-zone_speed의 셀 평균, 3개).
  T4c_quantiles        rel_speed/spin_rate의 25/75 분위수(4개) — 현재 평균/표준편차만
                       있어 분포 비대칭이 소실되는 문제를 보완.
  T4d_combo            2단계(확인) 게이트를 2개 이상 통과했을 때만 평가하는 결합.
                       개별 최고보다 양 arm 모두에서 좋아야 채택.

baseline은 v21(T3, 집계 18개) 그 자체다 — trackman_expand_diagnostic.make_t3_lookup()을
직접 import해서 사용하고, T1(9개)/v15의 make_tk_lookup()을 baseline으로 쓰지 않는다.
재현 기준: 2단계(10-fold OOF + LogisticRegression 스태킹) score_raw가 2022=2430.82,
2024=875.71이어야 한다. 불일치하면 즉시 중단한다.

안티리키지:
  * 각 홀드아웃 S마다 lookup을 season < S로 다시 만든다(2025 Trackman 데이터는 없음).
  * 병합은 전부 validate="many_to_one".
  * 기존 18개 집계의 정의는 절대 바꾸지 않는다(make_t3_lookup을 그대로 재사용).
  * 카운트 키는 (balls_before, strikes_before, outs_before) 36셀 고정 — 키를 늘리는
    변형은 이번 범위가 아니다(T2/v5에서 두 번 기각됨).

공용 함수는 복붙하지 않는다: build_features/kfold_oof/make_tk_lookup/TK_KEYS/
LGB_PARAMS/CB_PARAMS/CAT_COLS는 tenfold_stacking_diagnostic에서, make_t3_lookup/
valid_count_mask/lookup_summary/make_season_context/split_frame/TK_USECOLS는
trackman_expand_diagnostic에서, score_raw는 id_feature_diagnostic에서 import한다.

실행(백그라운드 권장 — 1시간 이상 소요):
  .venv311/bin/python -u docs/trackman_agg2_diagnostic.py \
      > docs/trackman_agg2.log 2>&1 &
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
    build_features,
    kfold_oof,
)
from trackman_expand_diagnostic import (  # noqa: E402
    TK_USECOLS,
    T3_EXTRA_AGGREGATES,
    make_t3_lookup,
    valid_count_mask,
    lookup_summary,
    make_season_context,
    split_frame,
)
from id_feature_diagnostic import score_raw  # noqa: E402


BASELINE = "baseline"
T4A = "T4a_group_movement"
T4B = "T4b_variance_drop"
T4C = "T4c_quantiles"
T4D = "T4d_combo"
SCREEN_VARIANTS = [BASELINE, T4A, T4B, T4C]
HOLDOUT_SEASONS = [2022, 2024]
N_SPLITS = 10

# 2단계(10-fold OOF + LogisticRegression 스태킹) baseline(T3) 재현 기준.
# results.tsv v20-trackman-expand실험 / v21-trackman-agg 항목의 실측값.
EXPECTED_BASELINE_CONFIRM = {2022: 2430.82, 2024: 875.71}
EXPECTED_BASELINE_OOF_2024 = 2013.56  # 참고용 — 게이트에는 쓰지 않는다(2022 OOF는 미기록).
BASELINE_TOL = 0.05

T4A_EXTRA_AGGREGATES = [
    "tk_fastball_horz_break_mean",
    "tk_fastball_induced_vert_break_mean",
    "tk_breaking_horz_break_mean",
    "tk_breaking_induced_vert_break_mean",
    "tk_offspeed_horz_break_mean",
    "tk_offspeed_induced_vert_break_mean",
]
T4B_EXTRA_AGGREGATES = [
    "tk_extension_std",
    "tk_zone_speed_std",
    "tk_speed_drop_mean",
]
T4C_EXTRA_AGGREGATES = [
    "tk_rel_speed_q25",
    "tk_rel_speed_q75",
    "tk_spin_rate_q25",
    "tk_spin_rate_q75",
]
EXTRA_AGGREGATES = {
    T4A: T4A_EXTRA_AGGREGATES,
    T4B: T4B_EXTRA_AGGREGATES,
    T4C: T4C_EXTRA_AGGREGATES,
}
# variant -> 이 variant의 lookup에 추가로 얹을 "extra 집계 컴포넌트" 목록.
# T4d_combo는 스크리닝을 거치지 않고 stage-2(확인) 통과 조합이 정해진 뒤 채워진다.
VARIANT_COMPONENTS = {
    BASELINE: [],
    T4A: [T4A],
    T4B: [T4B],
    T4C: [T4C],
}


def t4a_extra(tk_df, tk_keys):
    """구종군별 horz_break/induced_vert_break 평균 — T3의 구종군별 구속 마스킹과 동일 방식."""
    work = tk_df.copy()
    for group in ("fastball", "breaking", "offspeed"):
        mask = work["pitch_type_group"].eq(group)
        work[f"__{group}_horz_break"] = work["horz_break"].where(mask)
        work[f"__{group}_ivb"] = work["induced_vert_break"].where(mask)
    extra = (
        work.groupby(tk_keys, sort=False)
        .agg(
            tk_fastball_horz_break_mean=("__fastball_horz_break", "mean"),
            tk_fastball_induced_vert_break_mean=("__fastball_ivb", "mean"),
            tk_breaking_horz_break_mean=("__breaking_horz_break", "mean"),
            tk_breaking_induced_vert_break_mean=("__breaking_ivb", "mean"),
            tk_offspeed_horz_break_mean=("__offspeed_horz_break", "mean"),
            tk_offspeed_induced_vert_break_mean=("__offspeed_ivb", "mean"),
        )
        .reset_index()
    )
    return extra


def t4b_extra(tk_df, tk_keys):
    """extension/zone_speed 분산 + rel_speed-zone_speed(구속 손실) 셀 평균."""
    work = tk_df.copy()
    work["__speed_drop"] = work["rel_speed"] - work["zone_speed"]
    extra = (
        work.groupby(tk_keys, sort=False)
        .agg(
            tk_extension_std=("extension", "std"),
            tk_zone_speed_std=("zone_speed", "std"),
            tk_speed_drop_mean=("__speed_drop", "mean"),
        )
        .reset_index()
    )
    return extra


def t4c_extra(tk_df, tk_keys):
    """rel_speed/spin_rate의 25/75 분위수."""
    extra = (
        tk_df.groupby(tk_keys, sort=False)
        .agg(
            tk_rel_speed_q25=("rel_speed", lambda s: s.quantile(0.25)),
            tk_rel_speed_q75=("rel_speed", lambda s: s.quantile(0.75)),
            tk_spin_rate_q25=("spin_rate", lambda s: s.quantile(0.25)),
            tk_spin_rate_q75=("spin_rate", lambda s: s.quantile(0.75)),
        )
        .reset_index()
    )
    return extra


EXTRA_BUILDERS = {T4A: t4a_extra, T4B: t4b_extra, T4C: t4c_extra}


def make_variant_lookup(tk_cut, tk_keys, components):
    """baseline(T3, 18개 집계) 위에 지정된 컴포넌트들의 extra 집계를 얹는다.

    make_t3_lookup()은 절대 수정하지 않고 그대로 호출해 기존 18개 집계의 정의를
    보존한다. 여러 컴포넌트를 합칠 때(T4d_combo)도 각 컴포넌트의 extra 집계 계산
    로직은 하나만 존재한다(EXTRA_BUILDERS) — 재구현하지 않는다.
    """
    lookup = make_t3_lookup(tk_cut, tk_keys)
    for comp in components:
        extra = EXTRA_BUILDERS[comp](tk_cut, tk_keys)
        lookup = lookup.merge(extra, on=tk_keys, how="left", sort=False, validate="many_to_one")
        missing = lookup[EXTRA_AGGREGATES[comp]].isna().sum()
        if int(missing.sum()) > 0:
            print(f"  경고: {comp} 추가 집계 결측 수:\n{missing[missing > 0]}")
    assert not lookup.duplicated(tk_keys).any(), "T4 lookup 키가 중복되었다"
    return lookup


def build_variant_frame(context, tk_raw, variant, components):
    """홀드아웃 S용 lookup+feature frame을 variant 하나에 대해 만든다."""
    S = context["S"]
    prior = tk_raw.loc[tk_raw["season"] < S].copy()
    if prior.empty:
        raise AssertionError(f"S={S} 이전 Trackman 행이 없다")
    assert int(prior["season"].max()) < S, "prior lookup에 홀드아웃 이후 시즌이 섞였다"

    tk_cut = prior.loc[valid_count_mask(prior)].copy()
    lookup = make_variant_lookup(tk_cut, TK_KEYS, components)
    lookup_meta = lookup_summary(tk_cut, TK_KEYS, variant, f"season<{S}")
    lookup_meta["lookup_fallback_rows"] = 0
    lookup_meta["n_extra_features"] = sum(len(EXTRA_AGGREGATES[c]) for c in components)

    fe = build_features(context["sub"], context["global_mean"], lookup)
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
        f"    {variant:<20} lookup={lookup_meta['lookup_cells']}/"
        f"{lookup_meta['lookup_possible_cells']}셀 "
        f"평균={lookup_meta['lookup_mean_rows_per_cell']:.1f}행/셀 "
        f"features={len(base_features)}(+{lookup_meta['n_extra_features']}) "
        f"fallback=0행"
    )
    return fe, base_features, lookup_meta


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


def run_screen(variant, context, tk_raw, components):
    """1단계: validation early stopping + 두 base model 단독 score_raw (kfold_oof/스태킹 없음)."""
    S = context["S"]
    t0 = time.time()
    fe, base_features, lookup_meta = build_variant_frame(context, tk_raw, variant, components)
    X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

    print(f"  [스크리닝] {variant} :: base model 단독, S={S}")
    m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
    m_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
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
        f"    {variant:<20} lgb_it={best_lgb:4d} cb_it={best_cb:4d} "
        f"solo={s_lgb:9.2f}/{s_cb:9.2f} elapsed={(time.time() - t0):.0f}s"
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


def screen_decisions(screen_df, variants):
    """screen 결과로 variant별 2단계(확인) 진출 대상을 독립 판정한다."""
    scores = screen_df.pivot_table(
        index=["variant", "model"], columns="holdout_season", values="score_raw"
    )
    base = scores.loc[(BASELINE, "lgb")].to_numpy(dtype=float)
    base_cb = scores.loc[(BASELINE, "cb")].to_numpy(dtype=float)
    seasons = list(scores.columns)

    rows = []
    for variant in variants:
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


def run_confirm(variant, context, tk_raw, components, cache, n_splits):
    """2단계: cached validation 예측 + fresh 10-fold OOF + LogisticRegression 스태킹."""
    S = context["S"]
    t0 = time.time()
    fe, base_features, lookup_meta = build_variant_frame(context, tk_raw, variant, components)
    X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

    if len(y_va) != len(cache["y_val"]) or not np.array_equal(y_va.to_numpy(), cache["y_val"]):
        raise AssertionError(f"{variant}@{S}: 스크리닝/확인 validation 행이 달라졌다")

    p_lgb = cache["p_lgb"]
    p_cb = cache["p_cb"]
    s_lgb, _ = score_raw(y_va, p_lgb)
    s_cb, _ = score_raw(y_va, p_cb)

    print(f"  [확인] {variant} :: KFold({n_splits}) OOF + LogisticRegression, S={S}")
    lgb_oof, cb_oof, y_oof = kfold_oof(
        X_tr, X_tr_cb, y_tr, cache["best_lgb"], cache["best_cb"], cat_idx, n_splits=n_splits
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
        f"    {variant:<20} lgb_it={cache['best_lgb']:4d} cb_it={cache['best_cb']:4d} "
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
            "confirm", variant, S, "stacked_oof", s_oof, lookup_meta, len(base_features), scope="oof"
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
            }
        )

    del fe, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va
    del lgb_oof, cb_oof, y_oof, stack, p_final, p_oof_stack
    gc.collect()
    return rows


def final_decisions(confirm_df, variants, reference_diff=None, reference_name=None):
    """스태킹 holdout score_raw에 사전 등록 최종 게이트를 적용한다.

    reference_diff가 주어지면(T4d_combo용) baseline 대비 게이트에 더해
    "개별 최고(reference_name)보다 양 arm 모두 우위"도 함께 판정한다.
    """
    sub = confirm_df.loc[(confirm_df["model"] == "stacked") & (confirm_df["scope"] == "holdout")]
    scores = sub.pivot(index="variant", columns="holdout_season", values="score_raw")
    base = scores.loc[BASELINE]
    rows = []
    for variant in variants:
        if variant not in scores.index:
            rows.append(
                {
                    "variant": variant,
                    "confirm_score_2022": np.nan,
                    "confirm_score_2024": np.nan,
                    "confirm_diff_2022": np.nan,
                    "confirm_diff_2024": np.nan,
                    "confirm_diff_mean": np.nan,
                    "beats_reference_both": np.nan,
                    "final_verdict": "REJECT_SCREEN",
                }
            )
            continue
        d = scores.loc[variant] - base
        passed = bool((d > 0).all() and float(d.mean()) >= 1.0)
        beats_ref = np.nan
        if variant == BASELINE:
            verdict = "BASELINE"
        else:
            if reference_diff is not None:
                vs_ref = d - reference_diff
                beats_ref = bool((vs_ref[HOLDOUT_SEASONS] > 0).all())
                passed = passed and beats_ref
            verdict = "CANDIDATE" if passed else "REJECT"
        rows.append(
            {
                "variant": variant,
                "confirm_score_2022": float(scores.loc[variant, 2022]),
                "confirm_score_2024": float(scores.loc[variant, 2024]),
                "confirm_diff_2022": float(d[2022]),
                "confirm_diff_2024": float(d[2024]),
                "confirm_diff_mean": float(d.mean()),
                "beats_reference_both": beats_ref,
                "final_verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


def print_screen_table(screen_df, decisions, variants):
    print("\n" + "=" * 100)
    print("1단계 스크리닝 — base model 단독 score_raw (kfold_oof/스태킹 없음)")
    print("=" * 100)
    piv = screen_df.pivot_table(index=["variant", "model"], columns="holdout_season", values="score_raw")
    base = piv.loc[(BASELINE, "lgb")]
    base_cb = piv.loc[(BASELINE, "cb")]
    rows = []
    for variant in variants:
        lgb_s = piv.loc[(variant, "lgb")]
        cb_s = piv.loc[(variant, "cb")]
        rows.append(
            {
                "variant": variant,
                "LGB@2022": lgb_s[2022], "LGBdiff22": lgb_s[2022] - base[2022],
                "LGB@2024": lgb_s[2024], "LGBdiff24": lgb_s[2024] - base[2024],
                "CB@2022": cb_s[2022], "CBdiff22": cb_s[2022] - base_cb[2022],
                "CB@2024": cb_s[2024], "CBdiff24": cb_s[2024] - base_cb[2024],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    print("\n스크리닝 composite = (LGB diff + CB diff) / 2; 두 arm 양수 AND 평균 >= +1.0 -> 2단계 진출")
    print(decisions.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


def print_confirm_table(confirm_df, decisions, variants):
    print("\n" + "=" * 100)
    print(f"2단계 확인 — {N_SPLITS}-fold OOF + LogisticRegression stacked score_raw")
    print("=" * 100)
    sub = confirm_df.loc[(confirm_df["model"] == "stacked") & (confirm_df["scope"] == "holdout")]
    piv = sub.pivot(index="variant", columns="holdout_season", values="score_raw")
    base = piv.loc[BASELINE]
    display = piv.copy()
    display["diff_2022"] = piv[2022] - base[2022]
    display["diff_2024"] = piv[2024] - base[2024]
    display["diff_mean"] = display[["diff_2022", "diff_2024"]].mean(axis=1)
    print(display.to_string(float_format=lambda x: f"{x:+.2f}"))
    print("\n최종 게이트: 두 arm 모두 양수 AND 두 arm 평균 diff >= +1.0 (argmax 선택 금지, 각 변형 독립 판정)")
    print(decisions.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))


def check_baseline_reproduction(confirm_df, S):
    row = confirm_df.loc[
        (confirm_df["variant"] == BASELINE)
        & (confirm_df["model"] == "stacked")
        & (confirm_df["holdout_season"] == S)
    ]
    got = float(row["score_raw"].iloc[0])
    expected = EXPECTED_BASELINE_CONFIRM[S]
    ok = np.isclose(got, expected, atol=BASELINE_TOL)
    print(f"  baseline(T3) 재현 확인 @ S={S}: got={got:.4f} expected={expected:.2f} -> {'PASS' if ok else 'FAIL'}")
    return ok, got, expected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="2022,2024")
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--out", default="docs/trackman_agg2_results.csv")
    args = ap.parse_args()
    seasons = [int(x) for x in args.seasons.split(",")]
    if seasons != HOLDOUT_SEASONS:
        raise ValueError("이 실험은 2022,2024 두 정상 arm만 사용한다(2023 제외 — 베이스 모델 붕괴).")
    if args.n_splits != N_SPLITS:
        raise ValueError(f"이 실험은 현행과 동일한 n_splits={N_SPLITS}만 허용한다.")

    t_all = time.time()
    print("=" * 100)
    print("T4: trackman lookup 집계 2차 확장 — v21(T3, 18개 집계) 위에서 검증")
    print(f"holdout={seasons} | screen variants={SCREEN_VARIANTS} | n_splits={args.n_splits}")
    print("baseline = trackman_expand_diagnostic.make_t3_lookup() (v21, 집계 18개)")
    print(f"T4a 추가 집계: {T4A_EXTRA_AGGREGATES}")
    print(f"T4b 추가 집계: {T4B_EXTRA_AGGREGATES}")
    print(f"T4c 추가 집계: {T4C_EXTRA_AGGREGATES}")
    print(f"baseline 재현 기준(2단계 스태킹): {EXPECTED_BASELINE_CONFIRM} (tol={BASELINE_TOL})")
    print("2023은 베이스 모델 붕괴로 제외 / 2025 Trackman 미사용 / 모든 lookup은 season<S")
    print("=" * 100)

    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), encoding="utf-8-sig", nrows=0).columns
    features = [c for c in test_cols if c != ID_COL]
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train.csv"), encoding="utf-8-sig", usecols=features + [TARGET]
    )
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"), encoding="utf-8-sig", usecols=TK_USECOLS
    )
    tk_seasons = set(tk_raw["season"].dropna().unique())
    if not tk_seasons.issubset(set(range(2019, 2025))):
        raise AssertionError(f"허용 범위 밖 Trackman season: {sorted(tk_seasons)}")
    if tk_raw["season"].max() >= 2025:
        raise AssertionError("2025 Trackman 데이터가 발견되었다")
    print(f"train={train.shape} | Trackman={tk_raw.shape} | Trackman seasons={sorted(tk_seasons)}")

    # ------------------------------------------------------------------
    # 1단계: 스크리닝 (base model 단독, kfold_oof/스태킹 없음)
    # ------------------------------------------------------------------
    screen_rows = []
    screen_cache = {}
    for S in seasons:
        print(f"\n{'=' * 100}\n[1단계 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 100}")
        context = make_season_context(S, train, tk_raw, features)
        for variant in SCREEN_VARIANTS:
            rows, cache = run_screen(variant, context, tk_raw, VARIANT_COMPONENTS[variant])
            screen_rows.extend(rows)
            screen_cache[(variant, S)] = cache
        del context
        gc.collect()

    screen_df = pd.DataFrame(screen_rows)
    screen_decision_df = screen_decisions(screen_df, SCREEN_VARIANTS)
    print_screen_table(screen_df, screen_decision_df, SCREEN_VARIANTS)
    passed = screen_decision_df.loc[screen_decision_df["screen_verdict"] == "PASS", "variant"].tolist()

    # 예산 가드: 2단계 대상이 3개(baseline 제외)를 넘으면 composite 평균 상위 2개까지만 확인.
    MAX_CONFIRM = 2
    dropped_for_budget = []
    if len(passed) > MAX_CONFIRM:
        ranked = screen_decision_df.loc[screen_decision_df["variant"].isin(passed)].sort_values(
            "screen_diff_composite_mean", ascending=False
        )
        passed_ranked = ranked["variant"].tolist()
        dropped_for_budget = passed_ranked[MAX_CONFIRM:]
        passed = passed_ranked[:MAX_CONFIRM]
        print(f"\n예산 가드 발동: 스크리닝 통과 {len(ranked)}개 > {MAX_CONFIRM} — "
              f"composite 평균 상위 {MAX_CONFIRM}개만 확인: {passed}")
        print(f"잘린 변형: {dropped_for_budget}")

    confirm_variants = [BASELINE] + passed
    print(f"\n2단계 확인 대상(스크리닝 통과만): {confirm_variants}")

    # ------------------------------------------------------------------
    # 2단계: 확인 (10-fold OOF + LogisticRegression 스태킹)
    # ------------------------------------------------------------------
    confirm_rows = []
    baseline_ok = True
    for S in seasons:
        print(f"\n{'=' * 100}\n[2단계 S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 100}")
        context = make_season_context(S, train, tk_raw, features)
        for variant in confirm_variants:
            rows = run_confirm(
                variant, context, tk_raw, VARIANT_COMPONENTS[variant],
                screen_cache[(variant, S)], args.n_splits,
            )
            confirm_rows.extend(rows)
            if variant == BASELINE:
                interim_confirm_df = pd.DataFrame(confirm_rows)
                ok, got, expected = check_baseline_reproduction(interim_confirm_df, S)
                if not ok:
                    baseline_ok = False
                    interim = pd.concat([screen_df, interim_confirm_df], ignore_index=True, sort=False)
                    interim.to_csv(args.out, index=False)
                    raise RuntimeError(
                        f"baseline(T3) 재현 실패 @ S={S}: got={got:.4f}, expected={expected:.2f}. "
                        "원인 확인 전 나머지 변형/시즌을 실행하지 않는다."
                    )
        del context
        gc.collect()

    confirm_df = pd.DataFrame(confirm_rows)
    final_decision_df = final_decisions(confirm_df, confirm_variants)
    print_confirm_table(confirm_df, final_decision_df, confirm_variants)

    # ------------------------------------------------------------------
    # T4d_combo: stage-2(확인)에서 CANDIDATE가 2개 이상일 때만 새 가설로 평가.
    # 스크리닝을 거치지 않았으므로 자기 자신의 게이트를 독립적으로 통과해야 하고,
    # 개별 최고보다 양 arm 모두에서 좋아야 채택한다.
    # ------------------------------------------------------------------
    candidates = final_decision_df.loc[
        (final_decision_df["final_verdict"] == "CANDIDATE"), "variant"
    ].tolist()
    combo_df = pd.DataFrame()
    combo_decision_df = pd.DataFrame()
    if len(candidates) >= 2:
        print(f"\n2단계 CANDIDATE {len(candidates)}개({candidates}) — T4d_combo 결합 평가 시작")
        best_variant = (
            final_decision_df.loc[final_decision_df["variant"].isin(candidates)]
            .sort_values("confirm_diff_mean", ascending=False)["variant"]
            .iloc[0]
        )
        reference_diff = (
            final_decision_df.set_index("variant")
            .loc[best_variant, ["confirm_diff_2022", "confirm_diff_2024"]]
            .rename({"confirm_diff_2022": 2022, "confirm_diff_2024": 2024})
        )
        print(f"  개별 최고 참조: {best_variant} (diff_2022={reference_diff[2022]:+.2f}, "
              f"diff_2024={reference_diff[2024]:+.2f})")
        VARIANT_COMPONENTS[T4D] = list(candidates)

        combo_rows = []
        for S in seasons:
            print(f"\n{'=' * 100}\n[T4d_combo S={S}] season < {S} 학습 -> season == {S} 검증\n{'=' * 100}")
            context = make_season_context(S, train, tk_raw, features)
            fe, base_features, lookup_meta = build_variant_frame(context, tk_raw, T4D, candidates)
            X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, cat_idx = split_frame(fe, base_features, S)

            m_lgb = lgb.LGBMClassifier(n_estimators=2000, **LGB_PARAMS)
            m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="binary_logloss",
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            best_lgb = int(m_lgb.best_iteration_)
            m_cb = CatBoostClassifier(iterations=3000, early_stopping_rounds=50, **CB_PARAMS)
            m_cb.fit(Pool(X_tr_cb, y_tr, cat_features=cat_idx),
                     eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx), use_best_model=True)
            best_cb = int(m_cb.get_best_iteration() + 1)
            p_lgb = m_lgb.predict_proba(X_va)[:, 1]
            p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
            cache = {"best_lgb": best_lgb, "best_cb": best_cb, "p_lgb": p_lgb, "p_cb": p_cb,
                     "y_val": y_va.to_numpy(copy=True)}
            rows = run_confirm(T4D, context, tk_raw, candidates, cache, args.n_splits)
            combo_rows.extend(rows)
            del fe, X_tr, X_va, X_tr_cb, X_va_cb, y_tr, y_va, m_lgb, m_cb
            del context
            gc.collect()

        combo_df = pd.DataFrame(combo_rows)
        combo_confirm_all = pd.concat([confirm_df, combo_df], ignore_index=True, sort=False)
        combo_decision_df = final_decisions(
            combo_confirm_all, [BASELINE, T4D], reference_diff=reference_diff, reference_name=best_variant
        )
        combo_decision_df = combo_decision_df.loc[combo_decision_df["variant"] == T4D]
        print("\n" + "=" * 100)
        print(f"T4d_combo 독립 게이트 (baseline 대비 AND {best_variant} 양 arm 우위 모두 필요)")
        print("=" * 100)
        print(combo_decision_df.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))
    else:
        print(f"\n2단계 CANDIDATE {len(candidates)}개 — T4d_combo 결합은 평가하지 않는다(2개 미만).")

    # ------------------------------------------------------------------
    # 결과 저장
    # ------------------------------------------------------------------
    all_df = pd.concat([screen_df, confirm_df, combo_df], ignore_index=True, sort=False)
    all_df.to_csv(args.out, index=False)
    print(f"\n결과 저장: {args.out}")
    print(f"baseline 재현: {'PASS' if baseline_ok else 'FAIL'}")
    print(f"총 소요: {(time.time() - t_all) / 60:.1f}분")
    print("=" * 100)

    if len(candidates) == 0:
        print("최종 게이트 통과 후보 없음 — T4a/T4b/T4c 전부 기각.")
    else:
        print("2단계(개별) 게이트 통과:", ", ".join(candidates))
        if not combo_decision_df.empty and (combo_decision_df["final_verdict"] == "CANDIDATE").any():
            print("T4d_combo도 채택 후보(개별 최고보다 양 arm 모두 우위).")
        elif len(candidates) >= 2:
            print("T4d_combo는 기각(자기 게이트 실패 또는 개별 최고 대비 우위 실패).")
        print("주의: 로컬 후보일 뿐이며 파이프라인 파일에는 반영하지 않았다. Dacon 실측 전까지 머지 금지.")


if __name__ == "__main__":
    main()
