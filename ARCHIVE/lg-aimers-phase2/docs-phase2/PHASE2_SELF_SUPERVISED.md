# Phase 2 — self-supervised tabular pretraining

상위 실행 계약: [`PHASE2_NEXT_EXECUTION.md`](PHASE2_NEXT_EXECUTION.md)

## 등록된 축

`self_supervised_tabular_pretrain/v1`은 현재 행의 정답을 다시 보정하는 후보가
아니라, 공식 pre-pitch 입력의 feature-token 복원으로 표현을 사전 학습하는
독립 축이다. 기존 후보 감사 결과와의 차이는 다음과 같다.

| 기존 축 | 사용한 신호 | 이번 축과의 차이 |
| --- | --- | --- |
| `pytorch_tabular` / `relation` | hard success를 처음부터 supervised fit | 입력 자체 복원 후 success fine-tune |
| `domain_generalized_r35_student` | success + historical season domain head, gradient reversal | domain head 없이 masked feature denoising |
| `measurement_aware_joint_latent` / `multitask` | R38/Trackman auxiliary measurement | privileged measurement를 SSL에 사용하지 않음 |
| `sequence_distill` | Trackman 시퀀스 teacher | 순서/Trackman teacher를 사용하지 않음 |

따라서 이 후보의 새 가설은 “공식 pre-pitch 표의 상호 예측 가능한 구조를 먼저
학습하면, 같은 입력의 success head가 더 안정적인 표현을 얻는가”이다. 모델은
기존 검증 relation backbone을 재사용하지만, 새로 등록된 objective와 학습 순서가
연구 축이다.

## 시간·입력 계약

- screen fold는 `2021→2022→2023` forward fold이며, fit history는
  `season <= train_end_year`만 사용한다. `2024`는 confirmation-only이고 이
  후보의 screen/선택/튜닝에 읽지 않는다.
- SSL pretrain은 `official_main` pre-pitch matrix의 숫자·범주 입력만 받는다.
  `control_success`, Trackman, R38/failure, teacher, external 데이터는 SSL
  objective와 mask target에서 금지된다.
- raw `season`·`season_*` 및 `target` namespace 입력은 학생 matrix에서 제거한다.
  season은 cutoff와 deterministic train/tune split을 관리하는 메타데이터일 뿐
  success inference 입력이 아니다. 제공된 ASOF pre-pitch rates처럼 공식 행에
  포함된 사전 시점 관측값은 그 이름에 `target` namespace가 없는 경우에만
  유지한다.
- RelationPreprocessor의 vocabulary/median/scale은 optimizer subset에서만
  fit한다. unseen category는 OOV `0`, 비유한 numeric은 fit median으로
  deterministic fallback한다.
- R35 soft target은 기존 `component_oof`의 chronological cache만 사용한다.
  cache가 없으면 in-sample teacher를 만들지 않고 hard-only fine-tune과 cache
  누락 상태를 artifact에 기록한다. SSL 단계에는 이 target이 전달되지 않는다.
- validation/test 행 사이의 groupby, 빈도, batch 통계, 정답, Trackman, teacher
  입력은 없다. 정렬 여부는 scorecard의 사후 진단에만 사용한다.

## 고정 profile

한 profile만 등록하며 sweep·다중 seed는 허용하지 않는다.

| 항목 | 고정값 |
| --- | --- |
| seed | `42` |
| history budget | 최대 `100,000`행, season-stratified stable row-id hash |
| train/tune split | 각 season 안의 BLAKE2b-64 row-id hash, tune `15%` |
| SSL corruption | 각 row token의 mask probability `0.15`, 최소 1 token |
| SSL objective | `0.60` masked numeric Smooth-L1 + `0.40` masked categorical CE |
| SSL optimizer | AdamW, `lr=4e-4`, `weight_decay=2e-4`, batch `4096`, 최대 10 epoch, patience 3 |
| success objective | `0.8 BCE + 0.2 hard-label Brier + 0.15 R35 distillation Brier` |
| success optimizer | AdamW, `lr=4e-4`, `weight_decay=2e-4`, 최대 18 epoch, patience 4 |
| protected output | `0.75 R35 + 0.25 raw student`, `R` 행만 |
| F policy | R35 reference exact identity |

Mask된 numeric은 표준화 중립값 `0`, 범주는 reserved OOV `0`으로 치환한다. 복원
target은 동일 row의 원래 numeric/category 배열이며, target column은 함수
시그니처에 존재하지 않는다. pretrain 후 clean input으로 success head만
fine-tune하고, inference에서는 reconstruction head와 mask를 호출하지 않는다.

## Fail-fast 및 산출물

다음은 즉시 실패시킨다.

- non-finite masked reconstruction loss/metric 또는 success loss/probability
- pretrain/fine-tune representation의 non-finite 값, 최소 feature variance 미달,
  effective-rank collapse (`< 2.0`)
- fold cutoff·row ID·target·R35 chronological cache alignment 위반
- duplicate/non-null 규칙 위반 또는 validation alignment artifact의 외부 ID

각 fold `PredictionArtifact`에는 다음을 남긴다.

- overall/R/F/aligned/unaligned reference·raw·protected Brier와 delta
- raw student 및 고정 protected overlay, R-only correction coverage/magnitude,
  F exact identity/max difference
- SSL objective/baseline/best train·tune loss, masked cell 수, epoch/step/runtime
- success fine-tune epoch/step/tune Brier와 chronological teacher coverage
- pretrain/final representation variance·effective rank·collapse 판정
- fold cutoff, inference contract, R35 cache provenance, seed/device

구현은 [`baseline/phase2/self_supervised_tabular_pretrain.py`](../../baseline/phase2/self_supervised_tabular_pretrain.py),
전용 구조 테스트는 [`baseline/tests/test_phase2_self_supervised_tabular_pretrain.py`](../../baseline/tests/test_phase2_self_supervised_tabular_pretrain.py)다.
이 작업에서는 pycompile와 전용 unit/static test까지만 수행하며, full OOF·gate·
package·2024 confirmation·Docker 실행은 screen과 protected gate의 별도 승인
절차 뒤에만 허용한다.
