"""제출 전 가드레일 검수 스크립트.

Dacon 제출은 하루 5회로 제한돼 있다. 이 스크립트는 실제 제출(하루 5회 예산 소모) 전에
아티팩트를 로드해 245,789행 규모의 모의 추론을 돌려보고, 메타러너 계수 쏠림과 예측
확률 분포 이상을 사전에 잡아낸다. 별도 프로젝트(LG-Aimers-New,
src/submission_guardrails.py)의 5대 가드레일 설계를 이 저장소 컨벤션으로 이식했다 —
단, 임계값은 그쪽 파이프라인(SVD+베타보정 포함) 것을 그대로 복사하지 않고 이 저장소
v14 아티팩트의 실제 관측치를 기준으로 재산정했다:
  - stack_model.coef_ (v14 전체데이터 재학습): [2.29974248, 2.25457221], intercept=-2.28689433
  - 245,789행 스트레스 테스트 관측 분포(v14): mean=0.5082410878489251, min=0.325, max=0.754

사용법:
    python3 docs/pre_submit_guardrail.py [--model PATH] [--n-rows 245789]

model/ensemble.pkl과 data/train.csv(테스트용 표본 추출)만 있으면 되고, 실제
data/test.csv(5행 샘플) 필요 없음 — train.csv에서 복원추출해 대용량 모의 테스트를
만든다(v14_train_and_package.py의 스트레스 테스트 패턴과 동일).

가드레일 중 하나라도 실패하면 0이 아닌 종료 코드로 끝난다 — CI/스크립트에서
`python3 docs/pre_submit_guardrail.py || echo "제출 보류"` 형태로 체이닝 가능.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

ID_COL = "row_id"
TARGET = "control_success"

# v14 아티팩트 실측 기준 (자세한 산출 근거는 위 docstring 참고)
COEF_MIN = 0.5          # 두 계수 중 하나라도 이 아래로 붕괴하면 앙상블 완충 상실
COEF_MAX = 6.0          # 한쪽 계수가 이 위로 과대 증폭되면 확률 꼬리 왜곡 위험
PRED_MIN_FLOOR = 0.22   # v14 관측 min 0.325보다 넉넉히 낮은 안전선
PRED_MAX_CEIL = 0.85    # v14 관측 max 0.754보다 넉넉히 높은 안전선
STD_MIN = 0.02
STD_MAX = 0.10
EXPECTED_MEAN = 0.5082410878489251  # v14 스트레스 테스트 실측 평균
MEAN_TOLERANCE = 0.02


class GuardrailError(Exception):
    pass


def check_meta_learner_weights(stack_model):
    print("\n[가드레일 1/3] 메타러너 계수 균형 검수 중...")
    coefs = np.asarray(stack_model.coef_).ravel()
    intercept = float(np.asarray(stack_model.intercept_).ravel()[0])
    print(f"  계수: {coefs} | intercept={intercept:.4f}")
    if coefs.min() < COEF_MIN:
        raise GuardrailError(
            f"계수 붕괴: min(coef)={coefs.min():.4f} < {COEF_MIN} — 단일 모델 쏠림 위험"
        )
    if coefs.max() > COEF_MAX:
        raise GuardrailError(
            f"계수 과대 증폭: max(coef)={coefs.max():.4f} > {COEF_MAX} — 확률 꼬리 왜곡 위험"
        )
    print("  ✅ PASS")


def check_prediction_distribution(preds):
    print("\n[가드레일 2/3] 예측 확률 분포 검수 중...")
    p_min, p_max = float(preds.min()), float(preds.max())
    p_mean, p_std = float(preds.mean()), float(preds.std())
    print(f"  n={len(preds):,} | mean={p_mean:.4f} std={p_std:.4f} min={p_min:.4f} max={p_max:.4f}")

    if p_min < PRED_MIN_FLOOR:
        raise GuardrailError(f"예측 최솟값 이탈: min={p_min:.4f} < {PRED_MIN_FLOOR}")
    if p_max > PRED_MAX_CEIL:
        raise GuardrailError(f"예측 최댓값 이탈: max={p_max:.4f} > {PRED_MAX_CEIL}")
    if not (STD_MIN <= p_std <= STD_MAX):
        raise GuardrailError(f"예측 표준편차 이상: std={p_std:.4f} (정상범위 [{STD_MIN}, {STD_MAX}])")
    if len(preds) >= 1000 and abs(p_mean - EXPECTED_MEAN) > MEAN_TOLERANCE:
        raise GuardrailError(
            f"평균 기저율 편차 과다: |{p_mean:.4f} - {EXPECTED_MEAN:.4f}| > {MEAN_TOLERANCE}"
        )
    print("  ✅ PASS")


def check_dual_gate(holdout_diff, oof_diff):
    print("\n[가드레일 3/3] dual-gate 동반 개선 검수 중...")
    print(f"  (A) 홀드아웃 diff={holdout_diff:+.2f} | (B) OOF diff={oof_diff:+.2f}")
    if oof_diff <= 0.0:
        raise GuardrailError(f"(B) OOF 게이트 미개선: {oof_diff:+.2f} <= 0 — 실측 역전 위험")
    print("  ✅ PASS (참고: 이 프로젝트는 diff_B 단일 게이트를 주 판정 기준으로 쓴다 —")
    print("     홀드아웃이 음수/평평해도 OOF가 명확히 양수면 KEEP 후보로 취급, 실측으로 최종 확인)")


def build_features_for_stress_test(train, artifact, n_rows):
    """train.csv에서 복원추출해 대용량 모의 test.csv를 만들고 아티팩트로 예측.

    src/script.py의 build_features(df, global_mean, tk_lookup)는 시그니처가 3-arg로
    고정돼 있다(v14 설계 — season decomposition은 별도 단계로 이어붙임). 여기서도
    script.py의 실제 추론 경로(main())와 동일한 순서로 재현한다.
    """
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
    import script as inference_script  # noqa: E402

    sample = train.sample(n=n_rows, replace=True, random_state=42).copy()
    sample[ID_COL] = [f"STRESS_{i:07d}" for i in range(len(sample))]

    global_mean = artifact["global_mean"]
    tk_lookup = artifact["tk_lookup"]
    all_features = artifact["all_features"]
    cat_cols = artifact["cat_cols"]
    season_encoder = inference_script.SeasonDecompositionEncoder.from_dict(
        artifact["season_encoder_data"]
    )

    X = inference_script.build_features(sample, global_mean, tk_lookup)
    X = pd.concat([X, season_encoder.transform(sample)], axis=1)
    # v34: team_pscore lookup — 아티팩트에 있으면 적용한다(v31 이전 아티팩트 호환용 폴백).
    if "team_pscore_encoder_data" in artifact:
        X["team_pscore_posterior"] = inference_script.apply_team_pscore_lookup(
            X, artifact["team_pscore_encoder_data"]
        )
    X = X[all_features]
    for c in cat_cols:
        X[c] = X[c].astype("category")
    X_cb = X.copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)

    # v28: 시드 평균화 — 여러 시드 모델이 있으면 평균, 없으면 단일 모델로 폴백.
    lgbm_models = artifact.get("lgbm_models") or [artifact["lgbm_model"]]
    cb_models = artifact.get("catboost_models") or [artifact["catboost_model"]]
    p_lgb = np.mean([m.predict_proba(X)[:, 1] for m in lgbm_models], axis=0)
    p_cb = np.mean([m.predict_proba(X_cb)[:, 1] for m in cb_models], axis=0)
    X_meta = np.column_stack([p_lgb, p_cb])
    preds = artifact["stack_model"].predict_proba(X_meta)[:, 1]
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="model/ensemble.pkl")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--n-rows", type=int, default=245789)
    parser.add_argument("--holdout-diff", type=float, default=None,
                         help="(선택) 이번 변경의 2024 홀드아웃 diff — 가드레일 3에 참고용으로만 출력")
    parser.add_argument("--oof-diff", type=float, default=None,
                         help="(선택) 이번 변경의 OOF 독립 게이트 diff — 가드레일 3 판정에 사용")
    args = parser.parse_args()

    print("=" * 70)
    print("제출 전 가드레일 검수")
    print("=" * 70)

    print(f"\n아티팩트 로드: {args.model}")
    artifact = joblib.load(args.model)

    failures = []

    try:
        check_meta_learner_weights(artifact["stack_model"])
    except GuardrailError as e:
        print(f"  ❌ FAIL: {e}")
        failures.append(str(e))

    print(f"\n{args.n_rows:,}행 모의 스트레스 테스트 데이터 생성 중 (train.csv 복원추출)...")
    train_full = pd.read_csv(os.path.join(args.data_dir, "train.csv"), encoding="utf-8-sig")
    preds = build_features_for_stress_test(train_full, artifact, args.n_rows)

    try:
        check_prediction_distribution(preds)
    except GuardrailError as e:
        print(f"  ❌ FAIL: {e}")
        failures.append(str(e))

    if args.oof_diff is not None:
        try:
            check_dual_gate(args.holdout_diff if args.holdout_diff is not None else 0.0, args.oof_diff)
        except GuardrailError as e:
            print(f"  ❌ FAIL: {e}")
            failures.append(str(e))
    else:
        print("\n[가드레일 3/3] --oof-diff 미지정 — 건너뜀 (아티팩트만 검수)")

    print("\n" + "=" * 70)
    if failures:
        print(f"🚫 가드레일 {len(failures)}건 실패 — 제출 보류 권장")
        for f in failures:
            print(f"  - {f}")
        print("=" * 70)
        sys.exit(1)
    else:
        print("✅ 모든 가드레일 통과")
        print("=" * 70)
        sys.exit(0)


if __name__ == "__main__":
    main()
