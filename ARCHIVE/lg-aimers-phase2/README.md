# LG Aimers 9th — 투구 제구 성공 확률 예측

LG Aimers 9기 정형 데이터 해커톤을 위한 학습 자료와 재현 가능한 baseline 개발 저장소입니다.

## 현재 경쟁 목표

이 프로젝트의 실전 목표는 규칙을 준수하는 재현 가능한 제출로 Dacon 점수
**1200점**에 도달하는 것입니다. 현재 챔피언은 다중 Trackman 교사 합의 증류를
사용한 R35이며, 실제 리더보드 점수는 **925.5406511304**입니다. 이전 R26
챔피언(`919.8912804847`)보다 `+5.6493706457` 상승했으며, 1200점까지
`274.4593488696`점이 남아 있습니다.

- 현재 제출 ZIP: `artifacts/r35_final/packages/submit_r35final.zip`
- 이전 챔피언/Rollback: `artifacts/r31_r26_package/packages/submit_r26final.zip`
- 목표와 운영 원칙: [`GOAL.md`](docs/project/GOAL.md)
- 실험별 근거와 과거 결과: [`RESEARCH_LOG.md`](docs/research/RESEARCH_LOG.md)
- 다음 실행 순서·R/F scorecard·연산 규칙: [`PHASE2_NEXT_EXECUTION.md`](docs/phase2/PHASE2_NEXT_EXECUTION.md)
- Dacon autoresearch 운영 계약·append-only 원장: [`AUTORESEARCH.md`](AUTORESEARCH.md)
- 저장소 구조와 문서 색인: [`docs/README.md`](docs/README.md)

이후 연구는 트리 모델의 미세한 피처·가중치 튜닝을 반복하지 않습니다. `asof_*`
상태와 정답 구조의 재감사, 투수·타자·팀의 시간 안전 관계 표현, Trackman/오류
유형을 활용하는 학습 전용 교사, 서로 다른 모델군의 다양성을 병렬로 탐색하는
**Phase 2 Breakthrough Program**으로 운영합니다. 테스트 추론은 언제나 행 독립을
지켜야 합니다.

### Phase 2 실행 순서

```bash
make phase2-audit                 # 데이터 계보·exact alignment·오류 mode 감사
make phase2-reference             # 2021–2023 R35 protected reference 생성
make phase2-r-only-residual-screen # R 경기 cutoff-frozen 계층 residual screen
make phase2-r-only-residual-gate   # R35 protected gate (F는 reference identity)
make phase2-pitch-failure-screen   # 구종×실패유형 expected residual screen (R-only)
make phase2-pitch-failure-gate     # R35 protected gate (F는 reference identity)
make phase2-domain-generalized-screen # season-domain generalized R35 student screen
make phase2-domain-generalized-gate   # R35 protected gate
make phase2-joint-latent-screen       # R38 measurement-aware K=6 latent student screen
make phase2-joint-latent-gate         # R35 protected gate
make phase2-contextual-moe-screen     # R35 component × official context low-capacity MoE screen
make phase2-contextual-moe-gate       # R35 protected contextual MoE gate
make phase2-state-space-screen        # official-main causal transition/state-space screen
make phase2-state-space-gate          # R35 protected state-space gate
make phase2-self-supervised-screen    # masked official-main tabular pretraining screen
make phase2-self-supervised-gate      # R35 protected self-supervised gate
make phase2-residual-audit            # frozen R35/challenger residual and slice audit
make phase2-r35-regime-safe-calibration-audit # 2019→2020 R-only calibration design audit
make autoresearch-init                # append-only results.tsv header 생성
make autoresearch-backfill            # curated Phase 2 summary/manifest backfill
make autoresearch-audit               # ledger schema/status/duplicate audit
make autoresearch-status              # compact ledger status
make phase2-r35-meta-screen       # 과거 component OOF만 쓰는 R35 4모델 로지스틱 meta candidate
make phase2-r35-meta-gate         # R35 protected blend gate
make phase2-row-context-screen    # month/day-of-week sin/cos 단독 R18-row-context candidate
make phase2-row-context-gate      # R35 protected blend gate
make phase2-leverage-count-screen # li × (balls_before−strikes_before) 단독 candidate
make phase2-leverage-count-gate   # R35 protected blend gate
make phase2-season-shift-audit    # R35 forward residual의 구조 변화 감사
make phase2-external-audit        # 외부 소스 규정·라이선스·익명 ID 연결 감사 (데이터 미수집)
make phase2-player-state-screen   # prior Trackman 시퀀스 기반 동결 선수 상태 screen
make phase2-player-state-gate     # R35 protected blend gate
make phase2-matchup-memory-screen # prior Trackman의 투수–타자 물리 노출 memory screen
make phase2-matchup-memory-gate   # R35 protected blend gate
make phase2-sequence-distill-screen # Trackman 시간 전이 표현 교사→학생 screen
make phase2-sequence-distill-gate   # R35 protected blend gate
make phase2-tabicl-audit            # TabICL 코드·체크포인트 라이선스 audit
make phase2-tabicl-screen           # 공개 TabICL foundation challenger screen
make phase2-tabicl-gate             # R35 protected blend gate
make phase2-relation-screen       # 관계 임베딩 모델 screen
make phase2-multitask-screen      # 3개 privileged-loss profile screen
make phase2-relation-full         # 통과 관계 모델의 3-seed full OOF
make phase2-multitask-full        # 선택된 privileged profile의 3-seed full OOF
make phase2-relation-gate         # R35 protected blend gate
make phase2-multitask-gate        # R35 protected blend gate
```

`full`과 gate를 통과한 challenger만 package/smoke 및 실제 제출 후보가 됩니다.
외부 데이터는 `artifacts/phase2/audit/external_data_review.json`의 규정·라이선스·
시점 안전성 감사를 통과하기 전까지 모델 입력으로 사용할 수 없습니다.

### Phase 2 현재 판정

- 데이터·정답·Trackman 정렬 감사와 R35 2021–2023 forward reference는 완료됐다.
- 관계 factorization/residual 및 privileged multi-task 학생은 2022에서 R35 보호
  blend의 challenger weight가 `0.00`이어서 screen gate를 통과하지 못했다. full OOF,
  패키지, 제출에는 올리지 않는다.
- R35 4성분 nested logistic meta는 최적 weight `0.05`, 평균 개선 `-0.000001274`로
  반려됐다. 2021·2022가 모두 악화했으며 계수 방향도 연도별로 안정적이지 않았다.
- month/day-of-week sin/cos는 blend weight `0.00`, `li × (balls−strikes)`는 weight
  `0.10`이지만 평균 개선 `-0.000003150` 및 2021 악화로 각각 반려됐다.
- residual 구조 변화는 2023 `F` 경기 유형의 label regime 반전이 원인이다. 반면 `R`
  경기는 R35의 forward Brier가 `0.248581 → 0.248235 → 0.248080`으로 안정적이다.
  따라서 F 맞춤 보정이나 공개 `test.csv` 분포 맞춤은 금지하며, 다음 축은 규정·계보
  감사를 통과한 독립 정보원 또는 시간 전이 자체를 견디는 표현이어야 한다.
- 다음 후보 구현은 [`baseline/phase2/r_only_conditional_residual.py`](baseline/phase2/r_only_conditional_residual.py)에
  있으며, 아직 screen/gate·full OOF·2024 confirmation은 실행하지 않았다. 후보 2
  expected residual은 [`baseline/phase2/pitch_failure_expected_residual.py`](baseline/phase2/pitch_failure_expected_residual.py)에
  등록했으며, 기존 chronological R35 component OOF cache가 없거나 계약이 어긋나면
  fail-closed한다.
- R-only와 pitch/failure expected residual screen이 반려된 뒤, 다음 구조적 후보는
  [`baseline/phase2/domain_generalized_r35_student.py`](baseline/phase2/domain_generalized_r35_student.py)다.
  기존 경량 relation backbone과 chronological R35 component OOF cache를 재사용하고,
  historical season-domain head는 training-only로 제한한다. 첫 screen은 최신 history
  season을 tune tail로 잘못 제외한 버그로 invalid 처리했으며, season-stratified row-ID
  hash split 수정 후 screen 재실행이 필요하다. 기존 artifact는 gate 근거로 사용하지
  않으며 full OOF·2024 confirmation은 실행하지 않았다.
- 다음 후보로 [`baseline/phase2/measurement_aware_joint_latent.py`](baseline/phase2/measurement_aware_joint_latent.py)를
  사전 등록했다. R38의 중첩 success/error 관측을 K=6 Bernoulli measurement mixture로
  학습해 aligned R history의 latent auxiliary target으로만 전달하고, protected
  `R35:student=0.75:0.25` R-only overlay와 F identity를 사용한다. screen은 완료됐지만
  세 fold R/overall이 모두 악화했고 EM도 150회에서 미수렴해 반려했으며, gate/full
  OOF/2024 confirmation은 실행하지 않았다.
- 후보 4 반려 후 [`baseline/phase2/contextual_r35_moe.py`](baseline/phase2/contextual_r35_moe.py)를
  후보 5로 사전 등록·구현했다. 동결 R35 component OOF와 official-main pre-pitch
  context만 쓰는 bounded softmax gate이며, R-only protected `0.75:0.25` blend와 F
  identity를 고정한다. screen 결과는 fold별 protected overall delta
  `-0.0000002694`, `+0.0000001194`, `+0.0000004884`였고 R-only delta도
  `-0.0000003009`, `+0.0000001362`, `+0.0000005455`로 두 fold가 악화했다.
  F는 세 fold 모두 exact identity였지만 strict protected gate를 통과하지 못해
  반려했으며, full OOF·2024 confirmation은 실행하지 않았다.
- 두 구조 축은 서로 독립적인 병렬 Track A/B로 등록했다. Track A
  [`PHASE2_STATE_SPACE.md`](docs/phase2/PHASE2_STATE_SPACE.md)의
  [`main_only_chronological_state_space.py`](baseline/phase2/main_only_chronological_state_space.py)는
  official-main causal prefix의 next-state delta를, Track B
  [`PHASE2_SELF_SUPERVISED.md`](docs/phase2/PHASE2_SELF_SUPERVISED.md)의
  [`self_supervised_tabular_pretrain.py`](baseline/phase2/self_supervised_tabular_pretrain.py)는
  masked feature-token denoising을 검증한다. 두 Track의 최신 screen artifact는
  residual audit allowlist에 exact-aligned 상태로 포함했지만, protected gate/full
  OOF/2024 confirmation은 실행하지 않았다.

- 전체 frozen screen을 비교한 [`PHASE2_RESIDUAL_AUDIT.md`](docs/phase2/PHASE2_RESIDUAL_AUDIT.md)는
  14개 exact-aligned 후보를 allowlist하고 25,000행 sampled/무효 historical group
  5개를 제외했다. 실제 후보 overall 평균 delta는 모두 양수였고, pair residual
  correlation 중앙값은 `0.9993069`였다. 따라서 generic challenger 추가와 gate는
  중단하며, 상세 R/F·slice·oracle 수치는
  [`artifacts/phase2/residual_audit/v1/report.md`](artifacts/phase2/residual_audit/v1/report.md)에
  기록한다.

두 Track은 서로 다른 artifact 디렉터리를 쓰고 R35 reference/cache만 read-only로
공유한다. Docker tag 충돌과 중복 build를 피하려면 먼저
`make phase2-parallel-research-build`를 한 번 실행한 뒤, 두 터미널에서 각각
`make SKIP_BUILD=1 phase2-state-space-screen`과
`make SKIP_BUILD=1 phase2-self-supervised-screen`을 실행한다. 두 screen 결과가
사전 조건을 만족할 때만 각 gate를 연다.

기본 PyTorch Docker 이미지는 로컬 호환성을 위해 CPU 버전입니다. NVIDIA L4 서버에서
관계/다중 과제 모델을 GPU로 실행할 때는 아래처럼 CUDA 이미지와 GPU 전달을 명시합니다.

```bash
make TORCH_VARIANT=cu128 TORCH_GPU_ARGS="--gpus all" phase2-relation-screen
```

Mac/Docker Desktop에서는 기본 CPU 명령을 그대로 사용한다. `TORCH_GPU_ARGS`는 넣지
않으며 TabICL screen은 checkpoint 다운로드와 CPU 추론 때문에 오래 걸릴 수 있다.
screen은 공개 checkpoint를 mounted artifact cache에 내려받을 수 있지만, 정확한
checkpoint와 upstream weight license를 동결·hash하지 않으면 package는 fail-closed
상태로 유지된다.

```bash
make phase2-tabicl-audit
make phase2-tabicl-screen
```

NVIDIA L4 서버에서만 `TORCH_VARIANT=cu128 TORCH_GPU_ARGS="--gpus all"`을 앞에 붙인다.

## 저장소 구성

- `docs/data/data_description.md`: 제공 데이터와 대회 입력·출력 규칙
- `Day1_TabularML_학습노트.md`: Tabular ML 학습 계획과 메모
- `Study/`: 1~7차시 실습 노트북
- `output/pdf/`: 각 차시 강의 PDF
- `docs/`: project/data/research/Phase 2 문서 색인
- `baseline/`: 학습·검증·추론·제출 패키지 코드
- `data/README.md`: 로컬 데이터 준비 안내
- `artifacts/legacy/result.tsv`: legacy 기록(권위 원장 아님)
- `artifacts/packages/legacy/baseline_submit.zip`: legacy 참고용 패키지

원본 CSV, 로컬 가상환경, 임시 파일, 모델 가중치, 제출 ZIP은 저장소에 포함하지 않습니다. 데이터는 대회에서 제공된 동일한 파일을 로컬 `data/`에 준비해야 합니다.

## Baseline 실행

Docker와 `make`가 준비된 환경에서 다음 명령으로 전체 흐름을 실행합니다.

```bash
make baseline
```

검증·학습·추론·ZIP 검사를 단계별로 실행하려면 다음 명령을 사용합니다.

```bash
make baseline-quick
make baseline-validate
make baseline-package
make baseline-smoke
```

표본 3-fold와 2024 전체 holdout을 비교한 뒤 현재 데이터에서는 `rf_deeper`가 선택됩니다. 공식 47피처 RF ZIP도 비교용으로 함께 생성됩니다.

제출 ZIP은 대회 평가 환경의 `data/` 또는 `open/` 입력 경로를 자동으로 탐색하고 `output/submission.csv`를 생성하도록 구성합니다.

## 주의

- 평가용 test 데이터의 다른 행을 사용해 누적 통계나 target encoding을 만들지 않습니다.
- 현재 투구 이후의 정보와 2025년 Trackman 데이터를 사용하지 않습니다.
- 대회 제출 전에는 ZIP 최상위 구조와 실제 평가 환경에서의 실행을 반드시 확인합니다.

## 모델·피처 탐색 아카이브

아래 명령은 초기 RF/트리 모델 탐색을 재현하기 위한 아카이브입니다. 현재 챔피언
선정과 향후 연구 우선순위는 위의 Phase 2 목표 및 `docs/project/GOAL.md`를 따릅니다.

```bash
make explore-models
```

빠른 전체 후보 화면, 전체 holdout 검증, ZIP 생성과 smoke test는 각각 다음 명령으로 실행할 수 있습니다.

```bash
make explore-quick
make explore-validate
make explore-package
make explore-smoke
make explore-benchmark
```

`entity_rf`, `entity_extra_trees`, `entity_hgb`, `entity_catboost`, `entity_lightgbm`, `entity_xgboost`를 2022~2024 표본 expanding-window로 비교합니다. 상위 두 후보만 2023·2024 전체 holdout으로 올립니다. 후보 또는 RF 블렌드는 두 holdout 모두에서 공식 RF보다 Brier가 낮아야 ZIP 후보가 됩니다.

탐색 결과의 공식 RF ZIP은 별도로 생성되며, 기존 `artifacts/baseline/submit.zip`은 절대 교체하지 않습니다. 후보 ZIP은 Dacon에서 별도로 제출해 실제 점수를 확인한 뒤에만 승격합니다.

`make explore-benchmark`는 로컬 test 샘플을 독립 행으로 반복해 약 150만 행 추론 시간과 child peak RSS를 기록합니다. 이 모의 데이터는 성능 측정 전용이며 피처 생성이나 후보 선정에 사용하지 않습니다.

## 선수 인코딩·RF 정밀 탐색 아카이브

실제 점수 `641.7095605835`를 기록한 `entity_rf_v1`을 재현하기 위한 과거 탐색입니다.

```bash
make entity-search-screen      # 38개 피처/encoding/시간가중 후보의 표본 walk-forward 화면
make entity-search-status      # 현재 단계, 완료율, 표본 상위 후보를 JSON으로 표시
make entity-search-live        # 실행 중 컨테이너 상태와 위 진행 보고서를 함께 표시
make entity-search-validate    # 상위 3개 × 12개 RF 설정의 2023·2024 전체 holdout 및 3-seed 확인
make entity-search-train
make entity-search-package
make entity-search-smoke
make entity-search-benchmark
```

한 번에 야간 실행하려면 `make entity-search`를 사용합니다. 진행 결과는 `artifacts/entity_rf_search/`에 누적되므로 화면 실행이 중단되어도 완료된 후보/fold는 재사용합니다. `submit_entity_stable.zip`, `submit_entity_recent.zip`, `submit_entity_ensemble.zip`은 모두 후보이며, 현재 공식 제출 ZIP을 변경하지 않습니다.

## 상황별 커맨드·Trackman 탐색 아카이브

실제 점수 `656.682981914`의 entity ensemble을 기준으로 수행한 과거 실험입니다.

```bash
make context-trackman-audit      # train 상황 분포·성공률·엄격 선수 매핑 진단
make context-trackman-screen     # 표본 expanding-window 화면
make context-trackman-validate   # 상위 후보의 2023·2024 전체 holdout
make context-trackman-boost      # 양쪽 holdout을 통과한 RF 후보만 CatBoost·LightGBM 확장
make context-trackman-train
make context-trackman-package
make context-trackman-smoke
make context-trackman-status
```

상황 posterior는 `투수×LI`, `투수×주자 상태`, `투수×아웃`, `투수×카운트`, `투수×이닝·점수`를 이전 시즌 label만으로 계산합니다. Trackman은 동일한 손잡이·카운트·아웃·이닝 구간의 이전 시즌 리그 구종군 비율, 구속·회전·무브먼트·릴리스 평균만 제공합니다. Trackman에는 주자, 점수, 승리 기대확률, LI가 없으므로 Trackman만으로 LI·만루 피처를 만들지 않습니다.

익명 투수 ID와 Trackman ID의 직접 연결은 mutual nearest-neighbor, 거리 margin, leave-one-season-out 안정성을 모두 통과해야만 후보가 됩니다. 이 초기 탐색의 감사 결과는 승인 매핑이 0건이었으나, 후속 R26/R35에서는 game-level exact alignment를 별도 검증해 학습 전용 증류에 사용했습니다. 현재의 제출 승격 기준은 `docs/project/GOAL.md`를 따릅니다.
