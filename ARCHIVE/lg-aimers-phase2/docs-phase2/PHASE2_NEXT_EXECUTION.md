# Phase 2 다음 실행 로드맵

이 문서는 R35 protected reference를 유지한 상태에서 다음 후보를 실행하는
순서와 중단 규칙을 고정한다. 실험 결과의 해석과 승격 여부는
[`RESEARCH_LOG.md`](../research/RESEARCH_LOG.md)에 기록하고, 이 문서는 실행 계약으로
사용한다.

## 목표와 첫 후보

현재 목표는 R35의 오차를 다시 학습하거나 F regime을 재보정하는 것이 아니라,
R 경기에서만 안정적으로 전이되는 시간 안전 조건부 잔차가 있는지 확인하는
것이다. 첫 후보는
`baseline/phase2/r_only_conditional_residual.py`의
**R-only hierarchical conditional residual**이다.

- cutoff 이전 공식 학습 행 중 `game_type == R`인 정답만 lookup을 만든다.
- 계층은 `global R → pitcher → pitcher × batter_hand → pitcher × pressure × batter_hand`로 고정한다.
- 각 단계는 posterior, 부모 대비 residual, support, reliability,
  `reliability × residual`, backoff level을 저장한다.
- 현재 행은 이미 동결된 lookup만 조회한다. validation/test batch를 groupby하지
  않으며 다른 scored row의 분포·빈도·정답을 읽지 않는다.
- 후보 확률은 R35 protected reference에서 시작하고 R 행에만 clipped residual을
  overlay한다. F 행은 reference 확률을 그대로 보존한다.

## 후보 우선순위

한 번에 하나의 후보만 실행한다. 아래 우선순위는 새 피처를 동시에 넣지 않는
순차 backlog다.

| 우선순위 | 후보 | 실행 조건 | 예상 산출물 |
| --- | --- | --- | --- |
| 1 | R-only 계층 conditional residual | 현재 문서의 screen → protected gate 통과 여부 확인 | frozen lookup candidate, R/F scorecard, gate JSON |
| 2 | 구종선택 × 실패유형 expected residual | chronological R35 component OOF cache 계약 확인 후 screen | R/F·aligned/unaligned scorecard, correction coverage, gate JSON |
| 3 | season-domain generalized R35 student | 후보 1·2 반려 후, 기존 R35 chronological cache와 경량 relation backbone 재사용 | overall/R/F·aligned/unaligned scorecard, domain probe, gate JSON |
| 4 | measurement-aware joint latent student | 후보 3 screen 반려 후, R38 중첩 관측과 exact alignment 계약 확인 | K=6 EM/latent diagnostics, raw/protected R/F scorecard, gate JSON |
| 5 | contextual R35 MoE | 후보 4 protected screen 반려 후, R35 component cache와 context diversity/headroom audit 통과 | raw/protected MoE scorecard, gate weight/fallback/diversity artifact, gate JSON |

각 후보의 수축·OOV·순서 재현성은 screen 전 unit/static 조건으로 고정한다.
1번이 탈락했더라도 2번의 사전 등록된 cache 계약과 독립 입력 조건은 유지하며,
후보별 탈락 사유와 산출물을 로그에 남긴다. 후보 1·2가 반려된 뒤에는 작은
보정 재시도를 하지 않고 후보 3만 다음 screen 대상으로 등록한다.

### 후보 2 — 구종선택 × 실패유형 expected residual (등록)

후보 1의 R-only posterior가 세 fold에서 악화했으므로, 다음 축은 단순
`R` 계층 posterior가 아니라 **구종 선택과 실패유형의 pre-pitch 예측 분포가
R35 residual을 설명하는지**만 확인한다.

- R35 residual target은 임의의 global target으로 대체하지 않는다. 기존
  `artifacts/phase2/r35_logistic_meta/nested_oof/component_oof/`의
  `r35_components_{2020,2021,2022,2023}.npz`를 row ID/target까지 검증하고,
  R35 protected 고정 weights로 `p_r35`를 재구성한다. 각 component OOF는 해당
  연도 직전 시즌만 fit한 산출물이다.
- 2019 행은 chronological `p_r35`가 없으므로 residual cell fit에서 제외하고,
  다른 target으로 채우지 않는다. cache가 없거나 row ID/target/cutoff 계약이
  어긋나면 후보는 fail-closed blocker다.
- 실제 aligned Trackman `pitch_type_group`과 R38 ASOF 재구성 실패유형
  (`reverse`, `middle`, `ball`, `strike`)은 cutoff 이전 **학습 행의 privileged
  label**로만 사용한다. 현재/validation/test 행의 실제 구종·실패유형·물리값은
  모델 입력에 들어가지 않는다.
- pre-pitch R18 matrix에서 구종 family와 각 실패유형의 one-vs-rest 확률 head를
  고정 HGB로 학습한다. cutoff-fit cell은
  `pitch_family × failure_mode`별 `y - p_r35` 평균을 global residual에 support
  smoothing하고, reliability를 곱한 expected correction만 사용한다. 네 failure
  head의 합은 1로 정규화하지 않으며, 성공/비실패의 암묵 질량은 zero correction으로
  남긴다(모델의 수치적 oversum만 1로 제한한다).
- correction clip과 smoothing은 screen 전에 고정한다(구현의 `±0.02` clip,
  cell prior strength `200`). F는 기존 residual 구조변화 근거에 따라 identity로
  사전 등록하며, R에만 correction을 적용한다. F scorecard는 reference/candidate
  Brier, exact identity, max absolute difference를 반드시 기록한다.
- aligned/unaligned validation score는 privileged 값을 feature로 사용하지 않고
  사후 coverage 진단으로만 기록한다. 2021/2022/2023 screen에서 overall, R/F,
  aligned/unaligned, correction magnitude/coverage를 모두 보존한다.

후보 3의 실행 순서는 `existing component OOF cache audit → 후보 3 screen`이다.
cache 생성은 R35 component 재학습을 포함할 수 있으므로 이 작업에서는 실행하지
않으며, full OOF·gate·2024 confirmation은 screen이 사전 조건을 통과한 뒤에만
사용자 승인으로 연다.

### 후보 3 — season-domain generalized R35 student (재검증 필요)

후보 1의 R-only lookup과 후보 2의 post-hoc expected residual이 반려된 뒤에는
오차를 다시 보정하지 않고 **student 표현의 시즌 의존성**을 학습 단계에서 줄인다.
기존 Phase 2 relation backbone과 `RelationPreprocessor`를 재사용하고, success
head와 historical-season domain head를 공유한다. domain head에는 고정 gradient
reversal을 적용하며, objective profile·seed·epoch·early-stop 기준은 하나로
사전 등록한다.

- fold history는 `season <= train_end_year`만 사용하고, 환경 분류는 과거 season이
  두 개 이상일 때만 활성화한다. 2021 fold에서는 2019/2020만 환경으로 쓴다.
- R35 `component_oof` cache는 row ID/target/cutoff를 검증해 training-only soft
  target으로만 읽는다. cache가 없으면 in-sample teacher를 만들지 않고 hard-only
  fallback과 누락 연도를 manifest에 기록한다.
- validation/test inference는 official-main pre-pitch matrix에서 success head만
  호출한다. season environment label, teacher target, domain head, Trackman,
  validation/test batch aggregate는 추론 입력이 아니다.
- screen artifact에는 overall/R/F, aligned/unaligned diagnostic Brier와 delta,
  domain probe의 train/held-out behavior, cache provenance, seed/device/runtime을
  fold별로 기록한다. 2024는 confirmation-only다.

후보 3의 고정 objective는 `0.8 BCE + 0.2 hard-label Brier + 0.15 R35
distillation Brier + 0.10 domain loss`이며, domain loss의 gradient reversal
coefficient는 `1.0`이다. screen은 fit history를 최대 100,000행으로 고정 샘플링하고
각 평가연도 전체 행을 scorecard에 보존한다. optimizer/tune 분할은 각 history season
안에서 row ID의 process-independent BLAKE2b-64 hash로 고정해 선택하며, 입력 행 순서나
최신 season tail에 의존하지 않는다. tune 행은 optimizer update에서 제외하되 early
stopping과 domain probe에만 사용한다. 이전 screen 산출물은 season-ordered sample의
마지막 15%를 tune으로 사용해 fold별 최신 history season과 그 teacher-covered 행을
전부 optimizer에서 제외했으므로 무효(invalid)로 표시한다. 해당 artifact는 gate 근거로
사용하지 않으며, split 수정 후 동일 고정 profile로 screen을 재실행해야 한다. gate 전에는
full OOF·다중 seed·package를 실행하지 않는다.

### 후보 4 — measurement-aware joint latent student (사전등록)

R38의 `success`와 네 error indicator는 서로 배타적인 class가 아니라 같은 행에서
동시에 1이 되는 중첩 관측이다. 후보 4는 이를 독립 확률 합산이나 직접 residual
보정으로 사용하지 않고, 관측된 `success, reverse, middle, ball, strike`를 fold-local
Bernoulli mixture measurement model의 noisy measurement로 취급한다. latent state는
`clean, ball, strike, middle, reverse, mixed`의 K=6으로 고정하며, 각 행의 관측
결측 mask를 likelihood에 명시적으로 반영한다.

- EM은 seed `42`, restart `4`, 최대 `150` iteration, tolerance `1e-6`의 단일
  profile만 사용한다. 학습 후 emission prototype과 최소비용 순열으로 state 순서를
  canonicalize해 permutation을 제거하고, state mass·entropy·effective states,
  observation probability·co-occurrence·convergence/log-likelihood를 기록한다.
- R38 error/success 관측값과 exact-aligned Trackman 존재 여부는 `R` history의
  cutoff 이전 학습 행에서만 사용한다. `F`에는 privileged label을 fit하지 않는다.
  validation/test에는 관측 error/pitch/Trackman/success와 season/domain label을
  전달하지 않는다.
- mixture posterior `q(z|observed)`는 aligned training row의 auxiliary soft target로만
  사용한다. 기존 경량 RelationPreprocessor/backbone의 success head와 latent head를
  공유하고, 고정 objective는 `0.8 hard BCE + 0.2 hard Brier + 0.15 R35 distillation
  Brier + 0.15 latent KL`이다. chronological R35 cache가 없으면 in-sample teacher를
  만들지 않고 hard-only fallback을 manifest에 남긴다.
- raw student는 진단 artifact에 보존하되 protected candidate는 R35 reference와
  student를 `0.75:0.25`로 고정 blend해 `R`에만 적용한다. F는 R35 reference identity로
  보존한다. 이 후보는 R35를 무리하게 대체하지 않으며, correction magnitude/coverage/
  clip과 raw/protected Brier를 함께 기록한다.
- fold는 기존 `FoldSpec`의 2021/2022/2023만 사용하고, `train_end_year` 이전
  official-main 행과 exact-aligned privileged label만 fit한다. 2024는
  confirmation-only이며 screen 선택·EM fit·student fit에 읽지 않는다.
- collapse check는 finite probability, posterior row sum, state mass/effective-state
  하한, canonicalization, missing/zero mask와 overlap audit를 검사한다. 실패 fold도
  artifact에 `fold_failed`를 남기며 gate·full OOF·package로 승격하지 않는다.

후보 4의 산출물은 `artifacts/phase2/measurement_aware_joint_latent/v1/` 아래에
fold별 `PredictionArtifact`, `screen_summary.json`, 그리고 EM/latent·raw/protected
scorecard를 남긴다. screen 전에는 unit/static만 실행하고, gate가 통과하기 전에는
full OOF·다중 seed·package를 실행하지 않는다.

### 후보 5 — contextual R35 MoE (사전등록)

후보 4의 protected screen이 세 forward fold에서 R35보다 악화했으므로, 같은
privileged label을 다시 보정하지 않고 **이미 동결된 R35 component 간의 선택적
다양성**을 official-main context로 조절하는 후보를 등록한다. 기존
`r35_components_{2020,2021,2022,2023}.npz`와 R35 고정 weights
`(0.10, 0.15, 0.50, 0.25)`를 그대로 재사용한다. cache가 없거나 manifest의
연도/cutoff/row ID/target 계약이 어긋나면 in-sample 예측을 만들지 않고 blocker로
종료한다.

- cache audit는 2020–2023 각 OOF row가 해당 연도 하나에만 속하고, component가
  유한한 `[0,1]` 확률이며, 고정 weights로 재구성한 R35 reference와 max absolute
  차이가 `0`인지 확인한다. 2019 history처럼 chronological component가 없는 행은
  gate fit에서 제외하고 대체 예측을 만들지 않는다. 평가연도 component는 그
  연도 이전 cutoff로 fit한 기존 OOF cache만 읽는다.
- gate fit scope는 과거 cutoff 이전 **R 행**의 유효 component cache rows다. F는
  regime 변화 근거에 따라 학습·보정 대상이 아니며 validation scorecard만 남긴다.
  component probabilities와 다음 official-main pre-pitch context만 입력으로 쓴다:
  `game_month`, `game_dayofweek`, `inning`, `top_bottom`, `balls_before`,
  `strikes_before`, `outs_before`, `run_total_before`,
  `score_diff_home`, `score_diff_pitcher_team`, `num_runners_on`, `li`,
  `asof_pitcher_n`, `asof_batter_n`, `asof_pitcher_success_rate`,
  `asof_batter_success_rate`, `base_state`, `pitcher_hand`, `batter_hand`.
  `season`, target, Trackman/R38/failure label, ID 기반 test 집계는 사용하지 않는다.
- low-capacity gate는 base simplex prior를 중심으로
  `g_i = softmax(log(w_R35) + 0.35*tanh(C_i Θ))`를 사용하고,
  `p_i = Σ_k g_{ik} component_{ik}`로 계산한다. `Θ=0`은 정확히 R35다.
  objective는 단일 고정 profile
  `0.75 Brier + 0.25 BCE + 0.10 mean(delta²) + 0.01 mean(Θ²)`이며,
  full-batch deterministic Adam(`seed=42`, `lr=0.03`, `120 epochs`,
  `patience=12`)만 사용한다. 전역 logistic meta나 hyperparameter sweep은 금지한다.
- ContextPreprocessor의 numeric mean/scale와 categorical vocabulary는 gate
  optimizer train subset에서만 fit하고, tune/eval에서는 frozen transform을 쓴다.
  train/tune은 기존 row-ID BLAKE2b-64 season-stratified split을 재사용한다.
  OOV/비유한 context 또는 invalid component row는 gate weight를 적용하지 않고
  exact R35 reference로 fallback한다. raw contextual mixture는 진단용으로 모든
  유효 행에 기록하고, 승격 후보는 `R`에서만 `0.75 R35 + 0.25 raw`로 고정하며
  F는 exact reference identity로 둔다.
- 학습 전 diversity gate는 component pairwise correlation/disagreement, 각
  component standalone Brier, R-only 및 overall/R/F simplex oracle headroom을
  기록한다. 최소 pairwise disagreement std `0.005`, R-only oracle headroom
  `1e-6`을 모두 충족하지 못하면 해당 fold는 fail-fast하며 학습하지 않는다.
  oracle는 진단용이며 outer validation 선택에 사용하지 않는다.
- artifact에는 overall/R/F/aligned/unaligned의 reference/raw/protected Brier와
  delta, context별 score, gate weight mean/std/quantiles, base deviation,
  entropy/effective experts, fallback coverage, component standalone/oracle,
  cutoff/provenance/runtime/seed 및 simplex/probability checks를 기록한다.
  2024는 confirmation-only다.

후보 5의 산출물은 `artifacts/phase2/contextual_r35_moe/v1/` 아래 fold별
`PredictionArtifact`, `screen_summary.json`, component diversity/cache audit와
raw/protected gate scorecard다. 명령은 `make phase2-contextual-moe-screen` 이후
조건을 만족할 때만 `make phase2-contextual-moe-gate`를 사용한다.

## 잔여 구조 축 — Track A/B 병렬 등록 (screen 전)

후보 5 contextual MoE screen은 2022·2023 protected overall/R delta가 양수여서
반려됐다(F는 세 fold exact identity). 작은 weight 재탐색은 하지 않고, 서로 다른
두 구조 축을 독립 artifact 경로로 병렬 등록한다.

### Track A — main-only chronological state space

설계와 감사는 [`PHASE2_STATE_SPACE.md`](PHASE2_STATE_SPACE.md), 구현은
[`baseline/phase2/main_only_chronological_state_space.py`](../../baseline/phase2/main_only_chronological_state_space.py)에
있다. 기존 `sequence_distill`/`player_state`의 Trackman PCA/frozen trajectory와
달리 official-main causal prefix에서 strict next pre-pitch state delta를
self-supervised ridge로 학습한다. current row target, future validation/test row,
Trackman/failure/external input은 사용하지 않으며, R35 cache는 없는 경우
hard-only로 기록한다. artifact는
`artifacts/phase2/main_only_chronological_state_space/v1/`에 쓴다.

### Track B — self-supervised tabular pretraining

설계는 [`PHASE2_SELF_SUPERVISED.md`](PHASE2_SELF_SUPERVISED.md), 구현은
[`baseline/phase2/self_supervised_tabular_pretrain.py`](../../baseline/phase2/self_supervised_tabular_pretrain.py)에
있다. masked official-main feature-token denoising을 먼저 수행하고, clean
success head만 inference에 남긴다. season/target/mask/reconstruction/teacher와
privileged fields는 inference 경로에 없으며, artifact는
`artifacts/phase2/self_supervised_tabular_pretrain/v1/`에 쓴다.

두 Track은 R35 reference와 existing chronological component cache만 read-only로
공유한다. Track A는 `lg-aimers-baseline`, Track B는 `lg-aimers-torch` tag를
사용하므로 산출물 충돌은 없지만, 두 화면에서 동시에 image tag를 build하지
않도록 `make phase2-parallel-research-build`를 먼저 한 번 실행한다. 이후 별도
터미널에서 다음 명령을 실행한다.

```bash
make SKIP_BUILD=1 phase2-state-space-screen
make SKIP_BUILD=1 phase2-self-supervised-screen
```

현재 두 Track은 구현·unit/static만 완료됐고 실제 screen/gate/full OOF/2024
confirmation은 실행하지 않았다. 각 screen이 사전 등록 cutoff/probability/F
identity 조건을 만족할 때만 해당 gate를 연다.

## R/F 분리 검증 scorecard

screen과 gate의 기본 fold는 기존 `FoldSpec`의 2021, 2022, 2023 forward
fold다. 후보 artifact와 R35 reference는 `PredictionArtifact`로 row ID와
target을 검증한다.

| 검사 | 판정 기준 | 실패 시 조치 |
| --- | --- | --- |
| cutoff | 각 fold의 `train_end_year` 이전 R label만 lookup에 포함 | 즉시 중단, 전체 OOF 금지 |
| R 단독 | R 행 Brier와 fold별 delta를 별도 기록 | 사전 등록한 비악화 조건 미달이면 후보 보류 |
| F identity | R-only 후보에 한해 모든 F 행에서 candidate == R35 reference; 후보 3은 F Brier/delta를 별도 보고 | R-only 후보가 F를 변경하거나 후보 3이 F scorecard를 누락하면 반려 |
| 전체 protected blend | 기존 gate의 weight grid, fold 비악화, 평균 개선, 반복 slice 회귀 | gate JSON에 실패 보존, package 금지 |
| 구조 | OOV는 global/상위 계층으로 backoff, NaN·확률 범위·중복/순서 영향 없음 | unit/static smoke 후 재실행하지 않고 원인 기록 |
| domain generalization | 과거 season 2개 이상에서만 domain head, inference는 success head만 사용 | 환경 label/teacher가 추론 경로에 들어가면 즉시 반려 |
| contextual MoE diversity | cache row/cutoff 계약, R headroom `≥1e-6`, pair disagreement std `≥0.005` | component가 부족하거나 oracle headroom이 없으면 screen 중단 |

F 성능을 R 성능과 합쳐 숨기지 않는다. 모든 결과에는 R-only Brier,
F identity 여부, 전체 Brier, fold별 delta, support/reliability 분포를 함께
기록한다. F는 새 residual의 학습·선택·보정 대상이 아니다.

## 2024 confirmation-only 정책

2024는 후보 선택과 hyperparameter 탐색에 사용하지 않는다. 2021–2023 screen과
protected gate가 통과하고, 사용자가 다음 장시간 명령을 명시적으로 승인한
뒤에만 한 번의 confirmation으로 평가한다. 그 평가 결과로 가중치·계층·clip을
다시 고르지 않으며, 실패하면 R35를 유지한다. 공개 `test.csv` 행은 어떠한
lookup, 기준선, 선택에도 사용하지 않는다.

## 외부 데이터와 테스트 행 금지

- 외부 소스, 웹 기록, 라이선스 미감사 데이터는 이 후보에 사용하지 않는다.
- train의 과거 cutoff 이전 R label과 현재 행의 키만 허용한다.
- validation/test 행 간 집계, batch 통계, 행 순서 의존, 중복을 통한 가중은
  금지한다.
- Trackman은 이 후보의 입력이 아니다. R35 reference가 이미 동결된 확률만
  재사용하며, reference 밖의 현재/평가 Trackman을 읽지 않는다.

## 토큰·연산 관리 규칙

- 작업을 `문서화 → static/unit smoke → 한 후보 screen → gate` 순서로 나눈다.
- 한 번에 한 후보만 실행하고, screen이 구조 또는 사전 성능 조건에서 탈락하면
  즉시 중단한다. 탈락한 후보에 대해 full OOF, 3-seed, package를 실행하지 않는다.
- 대화 중에는 전체 CSV/로그를 반복 출력하지 않고 필요한 파일과 줄만 읽는다.
  결과는 짧은 summary와 링크로 기록한다.
- full OOF, 2024 confirmation, Docker/GPU, 장시간 학습은 사용자가 해당
  `make` 명령 실행을 명시적으로 승인한 뒤에만 수행한다. 이 작업에서는 명령을
  마련하되 실행하지 않는다.
- 장시간 작업을 시작하기 전 예상 시간·메모리·산출물 경로를 보고하고, 중간
  상태는 기존 status/summary 파일로 확인한다.

## 실행 명령과 예상 산출물

```bash
make phase2-reference
make phase2-r-only-residual-screen
make phase2-r-only-residual-gate
make phase2-pitch-failure-screen
make phase2-pitch-failure-gate
make phase2-domain-generalized-screen
make phase2-domain-generalized-gate
make phase2-joint-latent-screen
make phase2-joint-latent-gate
make phase2-contextual-moe-screen
make phase2-contextual-moe-gate
make phase2-state-space-screen
make phase2-state-space-gate
make phase2-self-supervised-screen
make phase2-self-supervised-gate
```

예상 산출물은 다음과 같다.

- `baseline/phase2/r_only_conditional_residual.py`: cutoff-frozen lookup와 R-only overlay
- `baseline/tests/test_phase2_r_only_conditional_residual.py`: cutoff, R/F 보존,
  OOV fallback, 순서·중복 독립성 테스트
- `artifacts/phase2/r_only_conditional_residual/v1/screen/`: fold별
  `PredictionArtifact`와 summary
- `artifacts/phase2/gates/r_only_conditional_residual.json`: R35 protected gate 결과
- `baseline/phase2/pitch_failure_expected_residual.py`: chronological R35 residual과
  pre-pitch 구종·실패유형 head를 결합하는 R-only expected correction
- `baseline/tests/test_phase2_pitch_failure_expected_residual.py`: cache cutoff,
  support shrink, nullable game type, R-only/F identity 회귀 테스트
- `artifacts/phase2/pitch_failure_expected_residual/v1/screen/`: 후보 2 fold별
  artifact, overall/R/F 및 aligned/unaligned scorecard, correction coverage
- `artifacts/phase2/pitch_failure_expected_residual/v1/screen_summary.json` 및
  `artifacts/phase2/gates/pitch_failure_expected_residual.json`: 후보 2 screen/gate 결과
- `baseline/phase2/domain_generalized_r35_student.py`: R35 cache와 경량 relation
  backbone을 재사용하는 season-domain generalized student
- `baseline/tests/test_phase2_domain_generalized.py`: cutoff/cache fallback,
  gradient reversal, OOV·순서·중복 독립성, 추론 경로·scorecard 테스트
- `artifacts/phase2/domain_generalized_r35_student/v1/screen/` 및
  `screen_summary.json`: fold별 overall/R/F·aligned/unaligned·domain probe artifact
- `artifacts/phase2/gates/domain_generalized_r35_student.json`: protected gate 결과
- `baseline/phase2/measurement_aware_joint_latent.py`: K=6 Bernoulli measurement EM과
  training-only latent auxiliary student
- `baseline/tests/test_phase2_measurement_aware_joint_latent.py`: overlap/missing-mask,
  EM monotonicity·canonicalization·posterior·cutoff·R/F/inference contract tests
- `artifacts/phase2/measurement_aware_joint_latent/v1/screen/` 및
  `screen_summary.json`: EM/latent diagnostics와 raw/protected R/F scorecard
- `artifacts/phase2/gates/measurement_aware_joint_latent.json`: protected gate 결과
- `baseline/phase2/contextual_r35_moe.py`: R35 component와 official-main context를
  결합하는 bounded softmax MoE gate
- `baseline/tests/test_phase2_contextual_r35_moe.py`: cache cutoff/absence,
  simplex/bounds, fallback, OOV·순서·중복 독립성, R/F scorecard 테스트
- `artifacts/phase2/contextual_r35_moe/v1/screen/` 및
  `screen_summary.json`: cache/diversity/oracle와 raw/protected context-gate scorecard
- `artifacts/phase2/gates/contextual_r35_moe.json`: protected contextual MoE gate 결과
- `baseline/phase2/main_only_chronological_state_space.py`: official-main causal
  prefix transition/state-space student
- `baseline/tests/test_phase2_main_only_chronological_state_space.py`: Track A
  cutoff, prefix, transition, OOV, order/duplicate, scorecard tests
- `PHASE2_STATE_SPACE.md`: Track A 감사·실행 계약
- `artifacts/phase2/main_only_chronological_state_space/v1/screen/` 및
  `screen_summary.json`: Track A fold artifact와 temporal scorecard
- `artifacts/phase2/gates/main_only_chronological_state_space.json`: Track A gate 결과
- `baseline/phase2/self_supervised_tabular_pretrain.py`: masked official-main
  feature-token pretraining student
- `baseline/tests/test_phase2_self_supervised_tabular_pretrain.py`: Track B
  masking, representation, inference-contract, cache, OOV/scorecard tests
- `PHASE2_SELF_SUPERVISED.md`: Track B 감사·실행 계약
- `artifacts/phase2/self_supervised_tabular_pretrain/v1/screen/` 및
  `screen_summary.json`: Track B fold artifact와 SSL scorecard
- `artifacts/phase2/gates/self_supervised_tabular_pretrain.json`: Track B gate 결과
- `README.md`, `../research/RESEARCH_LOG.md`: 실행 링크와 현재 상태의 최소 기록

gate 통과 전에는 full OOF, 2024 confirmation, package, 제출을 실행하지 않는다.

## Dacon autoresearch ledger

후보별 변경·결과 추적은 [`AUTORESEARCH.md`](../../AUTORESEARCH.md)의 Dacon 맞춤
autoresearch 계약과 `results.tsv`를 따른다. 고정 harness/계약은 수정하지 않고,
후보 branch/worktree에서 한 가설·한 commit·한 source hash만 실행한다. 기존
Phase 2 summary/manifest backfill은 다음 순서로만 수행하며, 2024·test 행·NPZ
row dump를 selection에 사용하지 않는다.

```bash
make autoresearch-init
make autoresearch-backfill
make autoresearch-audit
make autoresearch-status
```

상태는 공식 `keep`/`discard`/`crash`에 계약 위반 `invalid`, 미실행 `planned`를
추가한다. R35 protected gate의 평균 개선 `>=1e-5`, 모든 fold non-worse, slice,
weight/runtime/package 조건을 만족하기 전에는 full OOF/package로 진행하지 않는다.
supervised FT-Transformer는 현재 `planned` feasibility 항목이며 구현·학습하지
않는다.
