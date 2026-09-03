# Phase 2 cross-candidate residual audit

상위 실행 계약: [`PHASE2_NEXT_EXECUTION.md`](PHASE2_NEXT_EXECUTION.md)

이 문서는 R35 protected reference와 이미 생성된 Phase 2 screen artifact를
행 단위로 비교하는 **read-only audit** 계약이다. 새 모델을 fit하지 않으며,
gate·leaderboard·2024 confirmation을 선택 기준으로 사용하지 않는다. 목적은
R35가 맞히는 행과 유효 challenger가 공통으로 틀리는 행을 확인해 다음 큰 연구
축을 결정하는 것이다.

## 고정 계약과 allowlist

- 개발 fold는 `2020_to_2021`, `2021_to_2022`, `2022_to_2023`뿐이며 2024는
  confirmation-only다.
- 기준은 `artifacts/phase2/reference/r35_protected/full/`의
  `r35_protected_{fold}.npz`다. 각 challenger는 `PredictionArtifact`의 fold,
  row ID 집합/순서, binary target을 기준과 exact-check하고 확률 범위 `[0, 1]`를
  검사한다. 기준 밖 행, validation/test 집계, leaderboard 수치는 읽지 않는다.
- 최신 screen 경로에서 18개 후보 group을 발견했다. 세 fold 전체 행이 exact
  match되고 contract/cutoff 검사를 통과한 14개만 allowlist에 넣었다: `contextual_r35_moe`,
  `domain_generalized_r35_student`, `frozen_player_state`,
  `main_only_chronological_state_space`, `measurement_aware_joint_latent`,
  `physical_matchup_memory`, `pitch_failure_expected_residual`,
  `r35_calendar_cyclic_lightgbm`, `r35_leverage_signed_count_lightgbm`,
  `r35_nested_logistic_meta`, `r_only_conditional_residual`,
  `self_supervised_tabular_pretrain`, `tabicl_foundation`,
  `trackman_sequence_distill` (모두 seed 42의 각 artifact contract를 보존).
- 25,000행 sampled artifact인 `factorized_relation`, `multitask_auxiliary_heavy`,
  `multitask_balanced`, `multitask_teacher_heavy`는 reference와 row 수가 달라
  제외했다. 첫 `domain_generalized_r35_student` ordered-tail split은 문서상
  무효였으므로 역사적 제외 사유로만 기록했고, 이후 season-stratified v1만
  allowlist에 넣었다. 상세 경로와 cutoff/contract provenance는
  [`inventory.json`](../../artifacts/phase2/residual_audit/v1/inventory.json)에 있다.
- artifact에 protected overlay와 raw scorecard가 함께 있으면 저장된 protected
  probability vector를 primary로 사용하고 raw 수치는 metadata-only 열로 별도
  기록한다. raw vector를 primary에 섞지 않는다. 후보 screen이 성능상 반려된
  경우에도 구조적으로 유효한 최신 vector라면 공통 실패 진단을 위해 포함하며,
  승격·gate 통과를 뜻하지 않는다.

## 계산과 slice 정책

각 후보/fold에 대해 `y - p` residual, Brier 및 R35 대비 delta(양수는 악화),
residual/prediction correlation, absolute prediction disagreement,
improved/worsened/tied row 비율, `min(Brier_R35, Brier_candidate)` pair-oracle
headroom을 계산한다. 후보 pair matrix에는 overall/R/F error correlation,
disagreement, sign concordance와 pair oracle을 남기며, best-of-all oracle은
상한 진단일 뿐 가중치 선택에 쓰지 않는다.

다음 dimension을 available column에서만 만든다: R/F `game_type`,
`balls_before`, `strikes_before`, count state, inning bucket, score-difference
bucket, leverage bucket, pitcher/batter handedness, season, pitcher/batter
history support, 그리고 row ID로 exact 확인 가능한 Trackman aligned/unaligned
diagnostic mask. 없는 dimension과 per-row fallback/OOV 정보는
`inventory.json`의 `unavailable_slices`에 기록하며 조용히 합성하지 않는다.
slice minimum support는 `max(5,000, ceil(2% × fold rows))`, stable direction은
세 fold 중 최소 두 fold 동일 방향 및 worst regression `≤ 0.00010`이다.
slice 하나를 골라 promotion하지 않고, 공통으로 큰 absolute error인 곳은
R35와 challenger 양쪽의 slice MAE가 각 overall baseline 이상인 경우로 별도
표시한다.

## 재현 명령과 산출물

```bash
make phase2-residual-audit
```

위 target은 baseline Docker에서 audit 모듈만 실행한다. 현재 실행은 Docker나
학습 없이 local frozen artifact를 읽어 약 21초에 끝났으며, 다음 파일만 쓴다.

- `baseline/phase2/cross_candidate_residual_audit.py`: discovery, exact alignment,
  metric/slice/oracle 계산 및 deterministic report
- `baseline/tests/test_phase2_cross_candidate_residual_audit.py`: alignment,
  invalid/2024 exclusion, metric signs/oracle, support/stability, probability,
  deterministic report 테스트
- `artifacts/phase2/residual_audit/v1/inventory.json`
- `artifacts/phase2/residual_audit/v1/fold_metrics.csv`
- `artifacts/phase2/residual_audit/v1/candidate_matrix.csv`
- `artifacts/phase2/residual_audit/v1/slice_metrics.csv`
- `artifacts/phase2/residual_audit/v1/row_delta_quantiles.csv`
- `artifacts/phase2/residual_audit/v1/summary.json`
- `artifacts/phase2/residual_audit/v1/report.md`

큰 row-level dump는 만들지 않는다. gate, full OOF, package, 2024는 이 audit의
명령에 포함되지 않는다.

## 최신 audit 결과와 판정

R35 reference Brier는 fold별 overall `0.2451875 / 0.2430922 / 0.2523140`,
R-only `0.2485813 / 0.2482348 / 0.2480796`이다. F-only는
`0.2161554 / 0.2064374 / 0.2885550`으로 2023 regime shift가 확인된다.
14개 후보의 stored primary vector는 overall 평균 delta가 모두 양수였다.
가장 작은 contextual MoE도 `+1.13e-7`(R `+1.27e-7`)이고, domain student는
overall `+5.47e-4`(R `+9.75e-4`)였다. 상세 fold별 R/F Brier, delta, F identity와
max diff는 `fold_metrics.csv`에 있다.

- best-of-all oracle headroom 평균은 overall `0.0378618`, R-only `0.0358786`,
  F-only `0.0545335`다. 이는 행별 사후 선택 상한이며 실제 후보 승격 근거가
  아니다.
- 후보 residual correlation 중앙값은 `0.9993069`로 매우 높다. 동시에 R-only
  oracle 상한이 작지 않으므로 correlation만으로 ceiling을 증명할 수 없고,
  calibration/regime 차이가 섞였을 가능성이 있다. 그러나 실제 후보가 전부
  악화한 사실과 결합하면 generic model 추가의 증거는 없다.
- stable slice flag는 14개 candidate/dimension이지만 이는 사전등록 방향·지원
  진단일 뿐 promotion 대상이 아니다. `count_state=1-2`, `pitcher_hand=2`,
  `balls_before=0`, `leverage=li_lt1` 등에서 14개 후보가 반복 악화했고, 공통
  large-error cell도 최대 42개였다.

따라서 현재 판정은 **모든 generic challenger와 gate를 중단**하는 것이다.
추가 연구를 꼭 할 경우에만 전체 eligible slice를 대상으로 한 번의 regime-safe
calibration/measurement audit을 새 후보로 사전등록한다. 이 결과에서 특정
slice를 cherry-pick하거나 weight/threshold를 다시 조정하지 않는다.
