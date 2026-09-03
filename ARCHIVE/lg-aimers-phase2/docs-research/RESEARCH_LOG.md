# 연구 로그

이 문서는 [`GOAL.md`](../project/GOAL.md)의 실험 기록 원칙을 위한 누적 로그다. 수치는 모두
공식 학습 데이터의 expanding-window 검증 결과이며, 평가 테스트 행을
집계하거나 보정하는 데 사용하지 않는다.

## 기준선 갱신 — R18 final 실제 제출

R18–R21 공동 OOF gate에서 고정한 가중치로 만든 `submit_r18final.zip`을
사용자가 제출했고, 실제 Dacon 점수는 **900.619362518**이었다. 이는 직전
실측 기준선 `submit_s200blend.zip`의 **833.5911856335**보다
**+67.0281768845** 높다. 따라서 이후 연구의 실제 제출 교체 기준은 R18 final로
고정한다.

- 고정 2024 Brier: `0.247782825048`; 이 holdout은 다시 후보 선택에 쓰지 않는다.
- ZIP: `artifacts/r18_final/packages/submit_r18final.zip` (19자)
- 최종 구성: 기존 entity LightGBM 0.15, R18 pitcher HGB 0.20, R18 both HGB
  0.60, R18 both LightGBM 0.05.

## Phase 2 다음 후보 등록 — R-only hierarchical conditional residual

실행 계약은 [`PHASE2_NEXT_EXECUTION.md`](../phase2/PHASE2_NEXT_EXECUTION.md)에 고정했다.
`baseline/phase2/r_only_conditional_residual.py`는 cutoff 이전 `R` 정답만으로
`global R → pitcher → pitcher×batter_hand → pitcher×pressure×batter_hand`
lookup을 만들고, R35 protected reference에 R 행만 residual overlay한다. F 행은
reference identity로 보존하며 validation/test batch 집계와 외부 데이터는 사용하지
않는다. `make phase2-r-only-residual-screen` →
`make phase2-r-only-residual-gate` 순서만 마련했으며, 현재는 unit/static smoke만
완료했고 screen·full OOF·2024 confirmation·package는 실행하지 않았다.

## Phase 2 후보 2 등록 — pitch-family × failure-mode expected residual

실행 계약은 [`PHASE2_NEXT_EXECUTION.md`](../phase2/PHASE2_NEXT_EXECUTION.md)의 후보 2에
고정했다. [`baseline/phase2/pitch_failure_expected_residual.py`](../../baseline/phase2/pitch_failure_expected_residual.py)는
기존 chronological R35 component OOF cache에서만 `y - p_r35`를 복원하고,
cutoff 이전 R 행의 aligned Trackman 구종 family와 R38 ASOF 실패유형을 privileged
학습 라벨로 사용한다. validation/test에는 pre-pitch R18 입력만 전달하며,
support 수축·`±0.02` clip 뒤 R 행에만 보정하고 F는 R35 reference identity로
보존한다. cache row ID/target/cutoff 계약이 없으면 대체 target 없이 중단한다.
단위 테스트와 Make dry-run만 준비했으며 후보 2 screen/gate, full OOF, 2024
confirmation은 아직 실행하지 않았다.

## R27 — 잠재 Trackman 투구유형 mixture-of-experts (사전 등록)

가설: R26은 현재 Trackman 교사의 제구 확률만 학생에게 전달했다. 정확 정렬된
학습 행의 `pitch_type_group`을 잠재 투구 의도 라벨로 사용하면, 사전 투구 정보로
`P(구종군 | 상황)`과 구종군별 제구 확률을 분리해 더 일반화된 확률을 만들 수 있다.

- 투구유형은 R26의 정확 정렬 행에서만 학습 라벨로 사용한다. validation과 최종
  추론에는 Trackman 필드·테스트 다른 행·정렬 결과를 입력하지 않는다.
- HGB·LightGBM·CatBoost 각각에 대해 4개 구종군 확률 모델과 구종군별 direct-Brier
  expert를 학습하고, `Σ P(group|x)×P(success|x,group)`만 후보 확률로 평가한다.
- 2021·2022의 동일 R18 입력 direct-Brier control보다 두 시즌 모두 개선한 모델만
  전체 OOF 및 R18 joint gate로 승격한다. 2024는 세 축의 최종 공동 후보 한 개에만
  사용한다.

### R27 결과 — 2021 화면에서 전 모델 반려

양 시즌 개선이 사전 등록 gate이므로, 2021에서 전 모델이 악화한 시점에 2022 및
전체 OOF를 실행하지 않았다.

| 모델 | 2021 control Brier | R27 mixture Brier | Δ |
| --- | ---: | ---: | ---: |
| HGB | 0.244806672264 | 0.245551692698 | +0.000745020433 |
| LightGBM | 0.246513090406 | 0.246950640789 | +0.000437550383 |
| CatBoost | 0.246498886692 | 0.246699883010 | +0.000200996317 |

따라서 R27은 R18/R26 결합·2024·패키지 단계로 올리지 않는다. 구종군 분해 자체는
맞지만, 조건부 expert의 표본 분할 손실이 이 데이터에서는 이득보다 컸다.

## R28 — 정확 정렬 기반 과거 Trackman 물리 프로필 (사전 등록)

가설: R23의 구종비율 fingerprint는 2021/2022 행 커버리지가 19/30%에 그쳤다.
R26의 game-level exact alignment로 만든 익명 투수↔Trackman 투수 crosswalk는
이전 시즌만으로도 약 79/83% validation 행을 덮는다. 그 매핑의 과거 구속·회전·
무브먼트·릴리스 평균/분산, 직전 시즌 변화량, 구종비율 변화를 제공하면 제구
이력과 독립적인 신호가 될 수 있다.

- mapping은 이전 시즌 exact aligned row의 다수 pair가 전체 link의 95% 이상이고
  20행 이상인 경우만 승인한다. validation 시즌의 main/Trackman은 mapping·profile에
  쓰지 않는다.
- profile은 매핑된 Trackman 투수의 cutoff 이전 물리 값만 집계한다. 미매핑 행은
  이전 history global fallback과 map flag를 받는다.
- HGB·LightGBM·CatBoost를 같은 R18 direct-Brier control과 2021·2022 screen OOF에서
  비교하며, 양 시즌 개선 모델만 전체 OOF로 승격한다.

### R28 화면 OOF — CatBoost만 전체 OOF 승격

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000141832482 | +0.000161900510 | 반려 |
| LightGBM | +0.000139579015 | +0.000112125055 | 반려 |
| CatBoost | -0.000162449695 | -0.000060758645 | 전체 OOF 승격 |

정확 mapping의 validation 행 coverage는 2021 78.47%, 2022 83.10%였다. R23보다
크게 높지만, HGB와 LightGBM은 물리 profile을 이용하지 못했다. CatBoost만
전체 OOF에서 재검증한다.

### R28 전체 OOF — 반려

CatBoost는 2021 전체 OOF에서 `-0.000208268675` 개선했지만 2022에서
`+0.000024393653` 악화했다. 따라서 R28은 R18/R26 joint gate·2024·패키지로
승격하지 않는다. 높은 exact-mapping coverage는 유의미했지만, 과거 물리 profile의
시즌 이동이 안정적으로 일반화되지 않았다.

## R29 — Trackman 보조 과제 residual student (사전 등록)

가설: R25의 일반 tabular neural network와 달리, R18 pre-pitch 입력의 공유
representation에 제구 성공 head와 Trackman 투구유형·8개 물리값 head를 함께
학습하면, Trackman을 추론 입력으로 쓰지 않고도 유용한 투구 의도 representation을
학습할 수 있다.

- auxiliary label은 R26 exact-aligned **학습 행**에만 존재하며, 매 배치마다
  미매칭 행은 auxiliary loss에서 완전히 mask한다. validation/test Trackman은
  로드·입력·보정에 쓰지 않는다.
- architecture는 fold-local categorical vocabulary/정규화, embedding+numeric
  residual body, BCE/Brier success loss, masked CE+Huber auxiliary loss다.
- 같은 architecture의 no-aux control보다 2021·2022 표본 OOF에서 모두 개선해야
  전체 OOF와 R18 blend gate로 승격한다.

### R29 전체 OOF 및 공동 gate — 보류

R29는 no-aux control 대비 전체 OOF에서도 2021 `-0.000290491550`, 2022
`-0.000101028906`으로 개선했다. R18+R26+R29의 단일 0.05 simplex에서는
R29 비중 0.05를 얻어 기준 R18보다 2021 `-0.000039065121`, 2022
`-0.000003063489` 개선했다.

그러나 2021만으로 가중치를 고정해 2022로 옮기면 2022 Brier가
`+0.000109747031` 악화했다. 기존 R26의 cross-season transfer gate를 통과하지
못하므로 R29는 제출 구성에서는 제외하고, R26의 이미 통과한 가중치를 유지한다.

## R31 — R26 제출 패키지 (사전 등록)

R27과 R28은 반려되고 R29는 가중치 이전에서 보류됐다. 따라서 이전에 R18 final
gate와 transfer gate를 통과한 R26 LightGBM 학생만 제출 후보로 패키지화한다.
최종 학습에서 Trackman은 2019–2024 정확 정렬 학습 행의 softened target 생성에만
쓰며, 저장되는 학생 모델과 ZIP runtime은 R18의 사전 투구 피처만 받는다. OOF로
고정한 가중치는 기존 LightGBM 0.10, R18 pitcher HGB 0.15, R18 both HGB 0.50,
R26 학생 0.25다. 파일명은 30자 미만 `submit_r26final.zip`으로 고정한다.

### R31 패키지 결과 — 제출 준비 완료

`submit_r26final.zip`을 생성했다. 최종 R26 학생은 600,000개 고정 seed 학습 행 중
400,726개의 exact-aligned Trackman 행에서만 0.30 soft target을 받았다. runtime에는
Trackman 파일·매핑·다른 테스트 행 접근 코드가 없으며, LightGBM R26 학생은 R18
사전 투구 feature만 사용한다.

- ZIP: `artifacts/r31_r26_package/packages/submit_r26final.zip` (19자, 3,714,801 bytes)
- `data/`·`open/` smoke: 통과
- black-box 행 독립성: 단독/중복/순서변경 확률 차이 모두 `0.0`
- 전체 자동 테스트: 138 passed, PyTorch 전용 단위 테스트 1 skipped

2024는 이번 패키지의 모델 선택·점수 계산에 다시 사용하지 않았다. R26의 OOF 및
cross-season transfer를 통과한 고정 가중치만 사용했으므로, 다음 단계는 이 ZIP을
Dacon에 한 번 제출해 실제 점수를 확인하는 것이다.

## R32 — 예측 Trackman 잠재축 2단계 학생 (사전 등록)

가설: R26은 Trackman 교사의 성공 확률만 soft label로 옮겼다. 정확 정렬된 학습
행에서 사전 투구 입력→현재 Trackman 물리값의 세 PCA 잠재축을 예측하고, **그
예측값만** 최종 제구 모델에 넣으면 교사 정보의 구조를 더 직접적으로 전달할 수
있다.

- 1단계 물리 surrogate는 exact-aligned 학습 행에서만 fit한다. 2단계의 fit과
  validation 모두 실제 Trackman이 아니라 1단계 예측값만 받는다.
- HGB·LightGBM·CatBoost 모두 같은 R18 direct-Brier control과 2021·2022 OOF에서
  비교한다. 두 시즌 개선 모델만 전체 OOF와 R26 기준 공동 gate로 승격한다.

### R32 화면 OOF — CatBoost만 전체 OOF 승격

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | -0.000057711947 | +0.000003529279 | 반려 |
| LightGBM | -0.000136492133 | +0.000206935797 | 반려 |
| CatBoost | -0.000229368959 | -0.000137512188 | 전체 OOF 승격 |

세 물리 잠재축은 matched 물리값 표준화 분산의 약 70.5~70.8%를 설명했다. 실제
Trackman이 아닌 surrogate 예측치만 outcome 모델에 전달한 결과다.

### R32 전체 OOF — 반려

CatBoost는 2021 전체 OOF에서 `-0.000024784826` 개선했으나, 2022에서
`+0.000066344377` 악화했다. 따라서 R32는 R26 공동 gate·2024·패키지로
승격하지 않는다. 사전 투구 정보만으로 물리 잠재축을 복원하는 신호는 있었지만,
시즌 간 안정성이 부족했다.

## R33 — 선택편향 보정 R26 distillation (사전 등록)

가설: exact-aligned Trackman 행은 무작위 표본이 아니다. 사전 투구 입력만으로
`P(aligned | X)`를 추정하고, 낮은 propensity의 aligned 행에 상대적으로 큰 soft
label 영향을 주면 R26 교사 신호가 매칭 불가 영역까지 더 잘 전이될 수 있다.

- alignment flag는 학습의 soft-target 가중치 산출에만 쓰며 최종 학생 입력에는
  넣지 않는다. validation/test에 Trackman·alignment 필드는 제공하지 않는다.
- 각 모델의 soft weight 평균은 기존 R26과 같은 0.30으로 정규화한다.
- HGB·LightGBM·CatBoost를 같은 hard-label direct-Brier control과 2021·2022
  OOF에서 비교하고, 양 시즌 개선 모델만 전체 OOF로 승격한다.

### R33 화면 OOF — LightGBM·CatBoost 전체 OOF 승격

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | -0.000107849606 | +0.000193537171 | 반려 |
| LightGBM | -0.000771112545 | -0.000395904421 | 전체 OOF 승격 |
| CatBoost | -0.001327645484 | -0.000352093561 | 전체 OOF 승격 |

두 모델 모두 양 시즌 개선했으므로, 사전 gate에 따라 각각 전체 OOF로 승격한다.

### R33 전체 OOF — 반려

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| LightGBM | -0.000327145120 | +0.000020475586 | 반려 |
| CatBoost | -0.000423542675 | +0.000172087312 | 반려 |

표본의 큰 개선이 2022 전체 분포에서는 재현되지 않았다. 두 후보 모두 strict
two-season gate를 통과하지 못하므로 R26 공동 gate·2024·패키지 대상에서 제외한다.

## R34 — 양측 Trackman crosswalk 상호작용 (사전 등록)

가설: R28의 투수 단독 물리 프로필은 시즌 간 안정성이 부족했다. 하지만 exact
alignment로 익명 투수와 익명 타자를 각각 안정적으로 Trackman ID에 연결하고, 과거
시즌의 `투수 구질/물리 프로필 - 타자가 실제로 상대해 온 구질/물리 프로필` 차이를
만들면, 단독 프로필보다 제구 성공에 직접적인 matchup 신호가 될 수 있다.

- crosswalk와 Trackman 프로필은 각 cutoff보다 이전 시즌의 exact alignment와
  Trackman 행으로만 fit한다. scored row의 Trackman, 정렬 여부, 현재 시즌 정보는
  읽지 않는다.
- 최소 20 exact links·95% 다수 일치 crosswalk만 채택한다. 투수·타자가 모두
  매핑된 경우에만 contrast가 유효하며, map/표본 flag도 함께 제공한다.
- HGB·LightGBM·CatBoost를 R18 direct-Brier control과 2021·2022 표본 OOF에서
  비교하고, 양 시즌 개선 모델만 전체 OOF에 승격한다.

### R34 화면 OOF — 반려

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000058410745 | +0.000348266832 | 반려 |
| LightGBM | +0.000136759261 | +0.000278775352 | 반려 |
| CatBoost | +0.000129261647 | +0.000145302368 | 반려 |

양측 안정 매핑 커버리지는 2021 70.04%, 2022 72.16%였으나, 모든 모델에서
일관되게 악화됐다. 따라서 전체 OOF·블렌드·2024 평가는 수행하지 않는다.

## R35 — 다중 교사 consensus residual distillation (사전 등록)

가설: R26은 단일 LightGBM Trackman 교사만 soft label로 썼다. HGB·LightGBM·CatBoost
세 교사가 공통으로 신뢰하는 확률만 student에 전달하고, 교사 간 불일치가 큰 행의
soft 영향은 줄이면 모델 특이적 Trackman 과적합을 낮출 수 있다.

- 세 교사는 각각 과거 시즌으로만 fit하여 exact-aligned fit 행의 chronological
  OOF 확률만 생성한다. 두 교사 이상이 존재하는 행만 soft label을 바꾼다.
- 교사 확률 평균과 표준편차는 training target weight 산출 후 폐기한다. 최종
  LightGBM student의 validation·inference 입력에는 Trackman·교사·매칭 필드가 없다.
- R26의 direct-Brier LightGBM control과 2021·2022 표본 OOF를 비교하며, 양 시즌
  개선할 때만 전체 OOF에 승격한다.

### R35 화면 OOF — 전체 OOF 승격

| student | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| LightGBM consensus | -0.000700227697 | -0.000519308261 | 전체 OOF 승격 |

두 교사 이상이 이용 가능한 soft rows는 2021 35,095개, 2022 45,998개였고,
평균 교사 표준편차는 각각 0.02413, 0.02394였다. 사전 gate에 따라 단일 후보를
전체 OOF로 승격한다.

### R35 전체 OOF·R18+R26 공동 gate — 통과

| 단계 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| 단독 student vs direct control | -0.000366557874 | -0.000008225388 | 통과 |
| R18+R26+R35 simplex vs 현재 R18+R26 | -0.000007939224 | -0.000002186590 | 통과 |

공동 0.05 simplex는 `R18 (0.10/0.15/0.50/0.00) + R35 0.25`를 선택했고,
기존 R26 component는 0이 되었다. R35의 독립 transfer gate는 2021에서 고른
R35 0.05를 2022에 적용해 각각 `-0.000000520532`, `-0.000002246829` 개선했다.
평균 공동 개선은 `-0.000005062907`으로 최소 기준 `-0.000005`를 근소하게
통과했다. 따라서 R35는 R26을 단순 추가하는 모델이 아니라 대체 후보로서 한 번의
2024 평가에 승격한다. 2024와 Dacon은 이 후보 외에는 사용하지 않는다.

### R35 2024 기준선 정정

초기 2024 report의 `0.247976498048`은 R26이 아니라 s200 기준선이다. R35가
실제로 대체하는 2024 R18 reference는 `0.247782825048`이므로, R35의 2024
개선은 `-0.000037316006`이다 (`0.247745509042`). 최소 gate는 통과하지만
현재 실제 제출 R26의 2024 holdout과 직접 비교한 수치는 아니다. 따라서 Dacon
점수 기대치는 R18→R35의 작은 2024 개선을 기준으로 보수적으로 해석하며,
R26 실측 919.8912804847의 자동 교체 근거로 사용하지 않는다.

### R35 실제 Dacon 제출 — 새 챔피언

사용자가 `submit_r35final.zip`을 실제 Dacon에 제출했고, 점수는
**925.5406511304**였다. 이는 R26의 실제 점수 `919.8912804847`보다
**+5.6493706457** 높다. 따라서 R35를 현재 실전 챔피언으로 승격하고 R26은
rollback 및 비교 기준으로 보존한다.

이 실전 결과는 multi-teacher consensus distillation이 작은 OOF 이득에도 실제
평가에서 유효했음을 확인한다. 다만 이 한 결과를 Brier→리더보드 점수 변환식으로
일반화하지 않는다. 이후 목표는 작은 후속 보정이 아니라, 시간 안전 관계 표현,
학습 전용 privileged 교사, 다중 과제 학생, 모델군 다양성을 포괄하는 Phase 2
Breakthrough Program으로 전환한다. 새 챌린저의 개발 선택에는 이미 소비된 2024를
다시 사용하지 않는다.

## Phase 2 초기 실행 — 데이터 감사 및 새 표현 축 반려

Phase 2 공통 `FoldSpec`·`DataContract`·`PredictionArtifact`를 만들고 R35 구성의
2021–2023 forward reference를 재생성했다. 데이터 감사에서 exact Trackman alignment는
990,812/1,475,092행(67.17%)이었고, R38 ASOF error pseudo-label은 979,531개(정렬 행의
98.86%)에서 valid였다. 복원 success delta는 공식 정답과 100% 일치했다. 외부 데이터는
source, license, 익명 ID 연결, 2025 정보 배제 감사를 통과하기 전까지 사용하지 않는다.

관계 factorization+residual MLP와 Trackman/error privileged multi-task 학생의 2021–2023
screen을 R35 protected reference와 같은 행에서 비교했다. 관계 모델은 2021/2023에만
부분 blend 이득이 있었고 2022 최적 challenger weight가 0.00이었다. multi-task의
balanced/teacher-heavy/auxiliary-heavy 세 profile도 2022에 동일하게 0.00이었다.
사전 gate의 3개 fold 비악화와 challenger weight 0.10 조건을 만족하지 못하므로 full
OOF, multi-seed, package, Dacon 제출은 실행하지 않는다.

별도 R35 residual 구조변화 감사는 2023 전체 악화가 `game_type=F`의 regime 반전에서
왔음을 확인했다. F 성공률은 2021/2022 `0.704/0.709`에서 2023 `0.473`으로 바뀌었고,
R35 F bias는 `+0.090/+0.013/-0.200`이었다. 반면 R 경기 Brier는
`0.248581/0.248235/0.248080`으로 안정적이었다. 따라서 F 보정과 공개 smoke-test
분포 맞춤은 금지하며, 다음 넓은 축은 규정·계보 감사를 통과한 독립 정보원 또는
season-invariant representation으로 한정한다. 근거는
`artifacts/phase2/{audit,reference/r35_protected,relations/factorized_residual,privileged/multitask_student,season_shift}/`에 보존한다.

### Phase 2 외부 데이터·실명 namespace 감사 — 기술 확인, 모델 사용 차단

제공 main–Trackman exact alignment만으로 main anonymous ID와 supplied Trackman
player ID의 상호 안정 연결을 다시 계산했다. 투수는 695개 mutual link가 정렬 행의
99.8678%, 타자는 672개가 99.0179%를 덮었다. 제공 2019 Trackman의
`batter_trackman_id=75151`, `SK_WYV`는 KBO 공식 `playerId=75151` 페이지의 정의윤
(SK/SSG 경력)과 맞아, supplied Trackman ID가 외부 KBO playerId namespace로 이어질
기술적 가능성도 확인했다.

그러나 KBO 이용약관은 사전 서면 동의나 공식 API 없는 대량 자동 수집과 2차 활용을
금지한다. Sports-Reference도 ML 예측을 위한 데이터 사용을 명시적으로 금지한다.
따라서 두 소스는 feature 수집·학습·패키지 모두 `rejected`이며, 외부 레코드는 한 건도
저장하거나 모델에 쓰지 않았다. 허용 가능한 경로는 bulk 수집·feature derivation·모델
학습·제출 코드 배포를 명시한 서면 라이선스/공식 API뿐이다. 근거와 release gate는
`artifacts/phase2/external_audit/external_audit.json`에 보존한다.

## Phase 2 후속 후보 — R35 메타·달력·LI signed-count 모두 반려

외부 프로젝트의 관찰을 현재 챔피언 R35에 그대로 전이하지 않고, 세 후보를
각각 새 feature contract와 2021–2023 forward fold로 분리 검증했다. R35 ZIP,
R26 rollback, 2024 holdout, package, Dacon 제출은 변경하거나 사용하지 않았다.

| 후보 | 후보 단독 Brier (2021 / 2022 / 2023) | protected 최적 weight | fold Δ (2021 / 2022 / 2023) | 판단 |
| --- | --- | ---: | --- | --- |
| 4-component nested logistic meta | 0.246446851 / 0.243583782 / 0.251539589 | 0.05 | +0.000033305 / +0.000006858 / -0.000043985 | 반려 |
| month·day-of-week sin/cos | 0.245732301 / 0.243274800 / 0.252273446 | 0.00 | 0 / 0 / 0 | 반려 |
| `li × (balls_before−strikes_before)` | 0.245602666 / 0.243270234 / 0.252217687 | 0.10 | +0.000015889 / -0.000000772 / -0.000024565 | 반려 |

**Nested logistic meta**는 validation year의 정답을 meta fit에 사용하지 않았다.
2021은 2020 component OOF, 2022는 2020–2021, 2023은 2020–2022 OOF만으로
unregularized logistic MLE를 적합했다. 평균 protected 개선은 `-0.000001274`로
최소 `-0.000010`에 미달했고, challenger weight도 0.05에 그쳤으며 2021·2022가
악화했다. 계수는 2022/2023에 base LightGBM 음수 계수로 방향까지 바뀌어 안정적
앙상블 규칙으로 승격할 근거가 없다.

**달력 sin/cos**는 raw `game_month`, `game_dayofweek`를 보존한 채 four-feature
row-local block만 R18 pre-pitch matrix에 덧붙였다. 어떠한 LI derivative도 함께
넣지 않았다. 후보 자체가 R35에 충분히 다른 잔차를 만들지 못해 blend grid는 0.00을
선택했다.

**LI signed-count**는 기존 `li`, `log1p(li)`, leverage bucket 및 R21 late-close
계열과 중복되는 `is_high_leverage`/`li_late_close`를 제외하고, 정확히 하나의
요청 feature만 검증했다. weight 0.10은 최소 weight를 만족했지만, 평균 개선이
`-0.000003150`으로 기준 미달이고 2021이 악화했다. 따라서 세 후보 모두
full/package/smoke/Dacon 제출로 승격하지 않으며, 같은 feature family의 threshold
미세 조정도 새 가설 없이는 재실행하지 않는다.

근거 산출물은 `artifacts/phase2/r35_logistic_meta/nested_oof/`,
`artifacts/phase2/row_context/{calendar_cyclic_v1,leverage_signed_count_v1}/`,
`artifacts/phase2/gates/{r35_logistic_meta,row_context_calendar_cyclic,leverage_signed_count}.json`
에 보존한다.

## Phase 2 Track D — 동결 historical player-state foundation 반려

직전 시즌까지의 provided Trackman 물리값·구종군의 career/recent 분포와 변화량을
target 없이 PCA state로 압축하고, prior-only exact alignment의 mutual main→Trackman
mapping으로 현재 main row에 lookup하는 LightGBM 학생을 만들었다. Trackman 파일·현재
투구 Trackman·평가 연도 Trackman·외부 데이터는 student inference에 입력하지 않으며,
미연결 entity는 OOV 0 fallback이다. validation row coverage는 pitcher
78.82/82.80/85.00%, batter 89.41/86.85/89.29%(2021/22/23)였다.

단독 Brier는 2021 `0.245509862744`, 2022 `0.243190119049`, 2023
`0.252112596397`이었다. R35 protected blend grid는 player-state weight `0.35`를
선택해 평균 `-0.000030566261` 개선을 보였고, 2022 `-0.000014755698`, 2023
`-0.000116395820`은 개선했다. 하지만 2021이 `+0.000039452736` 악화했다.
반복 slice regression은 없었지만 모든 fold 비악화라는 Phase 2 gate를 통과하지 못한다.
따라서 full/package/Dacon 제출과 2021 조건부 재가중은 실행하지 않는다. 산출물은
`artifacts/phase2/player_state/frozen_trajectory/` 및
`artifacts/phase2/gates/player_state.json`에 보존한다.

## Phase 2 Track E — physical matchup memory 반려

prior-only exact mapping으로 historical Trackman의 direct pitcher–batter encounter를
연결해 pair 노출량·최근 노출·구종군 familiarity·투수 물리 스타일과 타자가 과거
경험한 분포의 거리를 22개 feature로 만들었다. 이 feature는 target, 평가 연도/current
pitch Trackman, 외부 데이터, test-row 집계를 쓰지 않는다.

validation mapped-pair coverage는 2021/22/23 각각 70.5251/71.8469/76.0232%였으나,
최소 20개 prior direct encounter를 가진 pair는 17.7427/22.5832/25.6068%였다. 단독
Brier는 `0.245702380571/0.243323360827/0.252564621897`로 R35 reference보다 세
fold 모두 악화했고, protected blend의 최적 challenger weight도 0.00이었다. 따라서
물리 matchup 노출은 R35의 독립 오차를 만들지 못한 것으로 판정하며 full/package/
Dacon 제출 및 동일 feature 재가중은 금지한다. 산출물은
`artifacts/phase2/matchup_memory/physical_exposure/`와
`artifacts/phase2/gates/matchup_memory.json`에 보존한다.

## Phase 2 Track G — license-gated TabICL foundation challenger 반려

**라이선스 감사**: tabicl 패키지 v2.1.1 BSD-3-Clause (Inria Soda team), 가중치
`tabicl-classifier-v2-20260212.ckpt` BSD-3-Clause 동일 확인. checkpoint
SHA256 `bdc7dbd5...`와 라이선스 텍스트 `weight_LICENSE.txt` (SHA256
`c959a1db...`)를 artifact에 동결했고, `package_allowed: true`로 설정됐다.

**Screen**: CPU 환경(kv_cache=False, n_estimators=4, context_rows=8,000,
query_batch=4,096)으로 2021–2023 forward screen을 수행했다. 원래
context_rows=48,000 + kv_cache=True 조합은 Docker OOM(exit 137)을 유발했고,
파라미터를 조정해 실행에 성공했다.

| Fold | R35 reference Brier | TabICL Brier | Δ |
| --- | ---: | ---: | ---: |
| 2020→2021 | 0.245188 | 0.247874 | +0.002687 |
| 2021→2022 | 0.243092 | 0.246450 | +0.003358 |
| 2022→2023 | 0.252314 | 0.250921 | -0.001393 |

**Protected blend gate**: 최적 challenger weight `0.25`에서 평균 Δ
`-0.000188` 개선이 있었으나, 2021 `+0.000135`, 2022 `+0.000260`으로 두 fold가
악화했고 반복 slice regression 9개가 발생했다. 3개 fold 모두 비악화 조건을 충족하지
못하므로 gate는 `false`다. 2023에서만 개선한 패턴은 R35가 이미 2023 `F` 경기
regime 변화로 어려움을 겪는 구간에서 TabICL이 일부 보완하지만, 전체 blend에서
시즌 안정성을 확보하지 못함을 뜻한다.

따라서 TabICL foundation은 full OOF·package·Dacon 제출로 올리지 않으며, 8k context
재가중이나 context_rows 단순 확대도 새 가설 없이 재실행하지 않는다. 산출물은
`artifacts/phase2/tabicl/foundation_v2/`와
`artifacts/phase2/gates/tabicl_foundation.json`에 보존한다.



## Phase 2 Track F — chronological Trackman sequence distillation 반려

prior season의 투수·타자 Trackman 시퀀스에서 물리값 드리프트, 구종 전이 행렬,
recency를 target-free 16차원 latent state로 압축하고, 해당 year 이전 main label로만
학습한 LightGBM 교사의 chronological OOF 확률을 soft label로 쓴 학생을 만들었다.
최종 학생과 검증 예측은 R18 main pre-pitch input만 사용한다.

| Fold | Sequence dim | Teacher soft rows | Student Brier |
| --- | ---: | ---: | ---: |
| 2020→2021 | 16 | 166,717 | 0.24539286 |
| 2021→2022 | 16 | 333,168 | 0.24323440 |
| 2022→2023 | 16 | 479,331 | 0.25219922 |

R35 reference Brier는 2021 `0.245188`, 2022 `0.243092`, 2023 `0.252314`이다.
단독 Brier는 R35 대비 세 fold 모두 근소하게 악화하거나 유사하다.

**Protected blend gate** (weight grid 0.00–1.00): 최적 weight `0.30`에서
평균 Δ `-0.0000139` 개선이 있었다. 그러나 2021 `+0.0000090`, 2022 `+0.0000063`
두 fold가 미세하게 악화해 3개 fold 비악화 조건을 충족하지 못했다. slice regression은
0개로 안정적이었지만, gate 자체는 `false`다.

단독 성능도 R35와 거의 동일한 수준이어서 Trackman 시퀀스 temporal 표현이 R35 학습
distillation이 포착하지 못한 독립 신호를 추가로 제공하지 못했다. full OOF·package·
Dacon 제출은 실행하지 않으며, 동일 latent 차원 재실험도 새 가설 없이 진행하지 않는다.
산출물은 `artifacts/phase2/sequence_distill/trackman_temporal/`와
`artifacts/phase2/gates/sequence_distill.json`에 보존한다.



가설: 기존 PyTorch MLP/R29는 하나의 shared representation만 학습했다. TabM의
parameter-efficient BatchEnsemble은 동일 입력에서 여럿의 약하게 다른 예측기를
공동 학습해, 별도 모델 동물원과 다른 오차를 만들 수 있다. 별도 branch인 TabR는
고정된 과거 training 행만 retrieval memory로 쓰며 테스트 행 간 참조는 하지 않는다.

- 첫 screen은 외부 pretrained weight 없이 R18 pre-pitch 입력만 받는 8-member
  BatchEnsemble과 같은 1-member architecture를 2021·2022에 비교한다.
- TabM이 통과할 때만 full OOF로, TabR은 TabM과 무관하게 fixed training memory
  only 조건에서 별도 screen으로 진행한다. 어느 branch도 test batch 통계는 쓰지 않는다.

### R41 screen — 두 branch 모두 반려

TabM BatchEnsemble은 2021 `-0.000133375871` 개선 뒤 2022
`+0.001251091115`로 크게 악화했다. fixed-training-memory TabR residual은 2021
`+0.000413678905`, 2022 `+0.000159247728` 모두 악화했다. 따라서 기존 MLP보다
복잡한 parameter-efficient ensemble이나 training-row retrieval도 이 R18 입력에서
안정적인 독립 오차를 만들지 못했으며, full OOF·R26 결합·제출은 실행하지 않는다.

## R40 — shared Trackman 잠재 상태 분포 적분 (사전 등록)

가설: R27의 구종 MoE와 R32의 평균 physical latent는 현재 투구의 다봉 의도를
점 예측으로 축소했다. physical 8개와 구종군을 12개 잠재 상태로 압축하고, 하나의
shared pre-pitch trunk가 `P(state|X)`와 `P(success|X,state)`를 함께 학습하면,
각 상태별 expert를 분할하지 않고 `Σ P(state|X)P(success|X,state)`를 계산할 수 있다.

- KMeans state와 expert supervision은 exact-aligned training 행에만 존재한다.
  validation 및 최종 추론은 pre-pitch X로 예측한 state probability만 사용한다.
- base direct head와 state mixture는 사전 고정 0.5:0.5로 결합한다. 2021·2022
  화면 OOF에서 모두 개선할 때만 full OOF로 승격한다.

### R40 screen — 반려

2021에서 `+0.000318708070` 악화했고 2022에서만 `-0.000065117580` 개선했다.
R27보다 parameter sharing을 강화해도 current Trackman state의 불확실성을
pre-pitch로 복원하는 신호가 두 시즌에 안정적으로 전이되지 않았다. full OOF·R26
결합·제출은 수행하지 않는다.

## R38 — ASOF 세부 오류 라벨 복원·멀티헤드 증류 (사전 등록)

가설: 제구 성공은 middle·reverse·ball/strike 성격의 복합 규칙이지만 현재 모델은
단일 `control_success`만 받는다. 학습 main 행의 정확 Trackman 경기·투구 순서와
다음 training ASOF cumulative state 차이로 개별 오류 event를 복원할 수 있다면,
그 오류 head를 LUPI auxiliary label로 써서 row-independent student의 표현을 강화할
수 있다.

- 첫 단계는 feature/model 학습이 아닌 audit다. 같은 투수의 다음 **정확 정렬**
  training 행에서 `asof_pitcher_n`이 정확히 1 증가할 때만 rate×n의 정수 차이를
  current event pseudo-label로 승인한다.
- 복원된 official success delta가 원 정답과 충분히 일치하고, middle/reverse/ball/
  strike pseudo-label의 coverage가 충분할 때만 multi-head screen으로 승격한다.
- pseudo-label과 Trackman은 학습에서만 쓴다. 최종 student는 기존 사전 투구 입력만
  받아 행 독립으로 추론한다.

### R38 복원 감사 — 멀티헤드 screen 승격

정확 정렬 행 990,812개 중 다음 same-pitcher ASOF count가 정확히 하나 증가한 행은
980,027개였다. `reverse/middle/ball/strike/success` 모두 정수 delta로 복원 가능한
행은 979,531개(정렬 행의 98.86%)였고, `success` delta는 원
`control_success`와 100% 일치했다. 따라서 count/rate 반올림 자체의 잡음은
실질적으로 없으며, 네 오류 mode를 masked auxiliary label로 쓰는 screen을 진행한다.
`control_success`는 단순 `not reverse ∧ not middle ∧ not ball`과는 82.14%만
일치하므로, 오류 mode 확률을 임의 논리식으로 합치지 않고 direct success head의
보조 감독으로만 사용한다.

### R38 오류 멀티헤드 screen — 반려

라벨 품질과 별개로 R18 pre-pitch student의 generalization은 반복되지 않았다.
2021은 `+0.001091616458` 악화했고 2022만 `-0.000171842474` 개선했다. 따라서
세부 오류 복원은 유효한 training audit 자산으로 보관하되, 현재의 shared MLP
auxiliary 방식은 full OOF·R26 결합·제출에 올리지 않는다.

### R38 재설계 — 오류 확률 GBDT 교사 → direct-Brier 학생 (사전 등록)

기존 MLP shared-head는 representation을 공유시키는 방식이라 R18 tree baseline과
학습 편향이 달랐다. 동일하게 감사된 pseudo-label을 쓰되, 이번에는 다음의 제한된
teacher/student 경로만 검증한다.

1. `reverse`, `middle`, `ball`, `strike` 각각을 R18 pre-pitch feature로 예측하는
   native LightGBM classifier 교사를 만든다.
2. 학생의 fit 행에는 해당 행보다 이른 시즌만으로 생성한 네 error probability OOF
   벡터만 사용한다. 이 벡터는 강한 L2 logistic calibrator로 success soft target으로
   축약하고, hard label과 `0.30` 비율로만 혼합한다.
3. scoring 학생은 기존 R18 입력만 받는 native LightGBM direct-Brier regressor다.
   pseudo-label·교사 출력·Trackman은 validation/test 추론에 절대 전달하지 않는다.

screen은 R18 direct-Brier LightGBM control과 같은 2021·2022 표본 행에서 비교한다.
두 시즌 모두 Brier가 개선할 때만 full OOF로 승격한다. error 교사가 주성능 모델을
복제하지 않도록 calibration 입력에는 네 확률만 허용하고, 임의 오류 논리식은 사용하지
않는다.

### R38 재설계 screen — full OOF 승격

native LightGBM error-teacher/direct-Brier student screen 결과는 2021
`-0.000716141`, 2022 `-0.000427943`였다. 두 시즌 모두 기존 R18 LightGBM control보다
개선했고, training soft target이 생성된 행은 각각 50,796 / 67,476개다. 따라서
MLP auxiliary 반려 결과를 일반화하지 않고, 이 **GBDT 교사→학생 구조만** full OOF에
승격한다. 아직 2024·R26 joint blend·제출에는 사용하지 않는다.

### R38 재설계 full OOF — 2021 통과, 2022 대기

2021 전체 OOF(481,500 fit / 247,088 validation)에서 control `0.245712133`,
candidate `0.245646285`, Δ Brier `-0.000065848`으로 개선을 재현했다. screen보다
효과는 작지만 허용 gate 안에 있다. 2022 full 결과 전에는 joint blend·2024를
수행하지 않는다.

### R38 재설계 full OOF — 반려

2022 전체 OOF(728,588 fit / 247,472 validation)에서 control `0.243242200`,
candidate `0.243475895`, Δ Brier `+0.000233695`로 악화했다. 2021의 작은 개선이
다음 확장 시즌으로 전이되지 않았으므로, screen의 큰 개선은 표본 특이 신호로 판단한다.
R38 GBDT 교사→학생도 R26 joint blend·2024·제출에는 사용하지 않는다.

## R42 — 당해 시즌 투수·타자 form 관계 (사전 등록)

가설: R18은 이미 `asof` 누적치에서 이전 시즌 anchor를 빼서 투수와 타자의
당해 시즌 posterior·변화량·신뢰도를 각각 제공한다. 그러나 트리 모델이 두 state의
**상대적인 현재 상태**를 안정적으로 복원하지 못할 수 있다. 다음 다섯 개의 결정론적
row-local 관계만 추가하면, 중복 없이 pitcher–batter mismatch를 드러낼 수 있다.

- `current_form_gap = pitcher_current_posterior - batter_current_posterior`
- `current_form_gap_reliable = current_form_gap × sqrt(pitcher_confidence × batter_confidence)`
- `current_history_gap_delta = pitcher_current_history_gap - batter_current_history_gap`
- `current_form_confidence_min = min(pitcher_confidence, batter_confidence)`
- `current_form_cold_pair = pitcher_current_cold_start OR batter_current_cold_start`

각 수치는 기존 R18 feature만으로 계산하며, fit/validation/test의 다른 행을
집계하지 않는다. 2021·2022 동일 screen 표본에서 HGB·LightGBM·CatBoost가 각각
R18 direct-Brier control보다 모두 개선한 모델만 full OOF 후보로 승격한다. 한 시즌만
개선하거나 단일 모델만 개선해도 2024·제출·블렌드에는 사용하지 않는다.

### R42 screen — LightGBM·CatBoost 승격

동일한 100,000/25,000 표본 OOF에서 결과는 다음과 같다.

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000094294 | -0.000017185 | 반려 |
| LightGBM | -0.000238391 | -0.000050723 | full OOF 승격 |
| CatBoost | -0.000359099 | -0.000210227 | full OOF 승격 |

두 native categorical GBDT만 양 시즌에서 control보다 개선했다. 이 결과는 R18의
당해 시즌 form 자체를 다시 쓴 효과가 아니라, pre-existing pitcher/batter posterior의
명시적 관계 다섯 개가 native GBDT에 추가 신호를 준다는 근거다. HGB·2024·Dacon
제출은 아직 수행하지 않으며, LightGBM과 CatBoost만 full 2021·2022 OOF gate로
승격한다.

### R42 full OOF — LightGBM만 공동 게이트 승격

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| LightGBM | -0.000033399 | -0.000014030 | R26 joint simplex 승격 |
| CatBoost | -0.000035359 | +0.000090269 | 반려 |

LightGBM의 평균 full 개선은 `-0.000023714`로 최소 gate를 넘지만 작다. 따라서
R26 final ensemble에 0.05 이상 가중치가 실제로 선택되고 두 시즌 모두 악화하지
않을 때만 2024 후보가 된다. CatBoost는 2022 전이 실패로 더 이상 사용하지 않는다.

### R42 R26 joint simplex — 반려

고정 R26 reference Brier는 2021 `0.245137413`, 2022 `0.243103783`이었다.
R42 LightGBM을 포함한 단일 0.05 simplex에서 R42 가중치는 `0.00`으로 선택됐고,
선택 Brier와 reference의 차이도 두 시즌 모두 `0.0`이었다. 단독 full OOF의 작은
개선은 R26 구성요소와의 저상관 추가 신호로 전이되지 않았다. 따라서 R42는
2024·패키지·Dacon 제출에 사용하지 않고 보관한다.

## R43 — 반려 full OOF 후보의 조건부 효용 감사

R20 style, R24 pitch-mix, R26 CatBoost student, R28 exact profile, R32 predicted
Trackman, R33 selection distillation, R38 error distillation, R42 form gap의 보존된
2021·2022 full OOF를 고정 R26 ensemble과 행 단위로 정렬했다. `game_type`,
`asof_pitcher_n`(0–19/20–99/100+), count state, leverage로 나눠 candidate-R26
Brier와 `(candidate-R26)` correction이 R26 residual과 갖는 상관을 감사했다.

- `F`에서는 모든 후보가 두 시즌 모두 R26보다 악화했다. F 전용 재사용 후보는 없다.
- R28/R32의 cold-start(0–19) 2022 개선은 컸지만 2021에서 악화해 시간 전이가 없다.
- 양 시즌 같은 방향을 보인 유일한 조각은 R33 LightGBM cold-start였다. direct
  Δ Brier는 2021 `-0.000023`, 2022 `-0.000066`이지만 행 수가 1,901/1,716뿐이다.
  R26에 cold-start에서만 R33을 0.55 섞는 고정 gated blend는 전체 Δ Brier가
  각각 약 `-0.0000008426`, `-0.0000008064`에 불과해 최소 `-0.000005` gate를
  넘지 못한다.

따라서 보존된 반려 후보를 condition gate로 되살릴 강한 R26 반대축은 발견되지
않았다. 이 감사는 후보 선택·2024·제출에 사용하지 않는다. 근거는
`artifacts/r43_conditional_audit/`에 보존한다.

## R44 — 과거 Trackman 조건부 투구 선택 전략 prior (사전 등록)

가설: R26은 과거 Trackman의 **실제 해당 투구 물리값**으로 teacher label을
부드럽게 만드는 축이다. 반면 투수가 타자 손·볼/스트라이크 count에서 어떤 구종군을
선택하는지는 투구 전 이미 결정 가능한 전략 축이며, R28의 정적 속도·무브먼트 profile과
다르다. 엄격한 익명 투수↔Trackman 투수 exact link를 과거 시즌 alignment에서만 만든 뒤,
`pitcher × batter_hand × count`의 fastball/breaking/offspeed/other 선택 posterior와
투수 전체 성향 대비 편차·엔트로피·표본수만 추가한다.

- 2021 OOF에는 2019–2020, 2022 OOF에는 2019–2021 Trackman과 exact alignment만
  사용한다. validation year 및 이후 Trackman, label, validation/test 다른 행의 집계는
  금지한다.
- mapping은 한 익명 투수에 대해 최소 20 exact link와 95% 이상 단일 Trackman 투수 점유를
  만족할 때만 허용한다. mapping coverage·profile coverage·row 독립성을 별도 감사한다.
- 계층 fallback은 league count → pitcher 전체 → pitcher×batter_hand →
  pitcher×batter_hand×count 순이며, smoothing `(600, 250, 100)`을 사전 고정한다.
  raw Trackman 물리 수치, 최근 시즌 변화량, 현재 투구 정보는 feature에 넣지 않는다.
- 동일한 2021·2022 표본 OOF에서 HGB·LightGBM·CatBoost 각각을 동일 R18 direct-Brier
  control과 비교한다. 두 시즌 모두 개선한 모델만 full OOF로 승격한다. 이후 후보는 R26
  고정 ensemble과 하나의 0.05 simplex gate에서 weight ≥0.05, 양 시즌 비악화, 평균 Brier
  `-0.000005` 이하일 때만 통과한다. 그 전에는 2024·패키지·Dacon 제출을 하지 않는다.

### R44 mapping·coverage 감사 — 통과

각 cutoff 이전 데이터만 쓴 exact-link mapping은 2021에 410명, 2022에 497명이었다.
검증 행 mapping coverage는 각각 `0.788529`/`0.827989`, 실제 pitcher×hand×count
profile coverage는 `0.787934`/`0.827096`으로 모두 사전 최소치(0.50/0.30)를 넘었다.
따라서 raw 물리값을 추가하지 않는 조건부 선택 전략 feature만으로 동일 표본 OOF screen을
진행한다. 근거는 `artifacts/r44_strategy_prior/audit_summary.json`에 보존한다.

### R44 표본 OOF — 전역 후보 반려

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000062990 | +0.000135000 | 반려 |
| LightGBM | -0.000376975 | +0.000270000 | 반려 |
| CatBoost | -0.000400000 | +0.000235000 | 반려 |

2021의 native GBDT 개선은 2022로 전이되지 않았다. 따라서 R44 **전역** strategy-prior
후보는 full OOF·R26 blend·2024·제출로 승격하지 않는다. 이는 R28과 같은 정적 물리 profile
반려를 되풀이하지 않기 위한 엄격한 반려이며, 수치는
`artifacts/r44_strategy_prior/screen_metrics.csv`에 보존한다.

## R45 — 2스트라이크 조건부 전략 전문가 (사전 등록)

가설: R44의 전역 적용은 비-2스트라이크 행에 불필요한 자유도를 추가했을 수 있다. 약점
감사에서 `0-2`와 `1-2` count의 잔차 Brier가 양 시즌 모두 높았으므로, `strikes_before == 2`
행에서만 R44의 frozen strategy prior와 R18 pre-pitch feature를 쓰는 독립 direct-Brier
전문가를 학습한다. 나머지 행은 같은 fold의 R18 control 확률을 그대로 유지한다.

- selector는 row-local `strikes_before == 2`만 사용하며 label·현재 Trackman·다른 validation/test
  행을 사용하지 않는다. strategy prior는 R44와 같은 cutoff 이전 exact alignment/Trackman table을
  그대로 쓴다.
- 2021·2022 표본 OOF에서 HGB·LightGBM·CatBoost를 모두 평가한다. 각 모델은 **전체 Brier와
  2스트라이크 부분집합 Brier가 모두 두 시즌에서 개선**해야만 full OOF로 승격한다.
- full OOF 이후에도 R26의 단일 0.05 simplex gate(weight ≥0.05, 양 시즌 비악화, 평균
  `-0.000005`)를 통과하기 전까지 2024·패키지·Dacon 제출을 하지 않는다.

### R45 표본 OOF — 반려

| 모델 | 2021 전체 / 2S Δ Brier | 2022 전체 / 2S Δ Brier | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000162 / +0.000577 | +0.000352 / +0.001203 | 반려 |
| LightGBM | +0.001079 / +0.003841 | +0.000839 / +0.002864 | 반려 |
| CatBoost | +0.000461 / +0.001642 | +0.000470 / +0.001606 | 반려 |

2스트라이크 전문가가 전역 Brier뿐 아니라 목표 부분집합 Brier도 양 시즌·모든 모델에서
악화했다. 즉 R44의 선택 전략 prior는 R26/R18 확률에 **보정 신호로 충분히 독립적이지
않으며**, 부분집합 전용 학습으로도 해결되지 않는다. R45는 full OOF·R26 blend·2024·제출로
승격하지 않는다. 근거는 `artifacts/r45_twostrike_strategy/screen_metrics.csv`에 보존한다.

## R46 — R26 앵커의 cross-season 상황 잔차 보정 (사전 등록)

가설: R44/R45는 Trackman 선택 성향을 새 입력으로 추가했으나 시간 전이에 실패했다. 반면
R26 ensemble 자체의 확률에는 Regular 경기·2스트라이크 등 사전 정의한 row-local 상황에서
작은 반복 편향이 남을 수 있다. R26을 재학습하거나 새 entity/Trackman 값을 넣지 않고,
과거 시즌의 out-of-time **R18-style proxy 앵커**와 label로 `P(y | 앵커, 상황)`을 학습해,
평가 시즌의 고정 R26 ensemble 확률에만 작은 convex correction을 적용한다.

- 2021 평가 보정기는 2020의 2019→2020 proxy OOT prediction만, 2022 평가는
  2020·2021의 각각 이전시점 proxy OOT prediction만 학습한다. 같은 행의 in-sample
  예측·validation/test label·다른 test 행을 쓰지 않는다.
- 입력은 anchor logit, game type, count, base/outs, inning·score bucket, 손 조합,
  `asof_pitcher_n`/`asof_batter_n` bucket뿐이다. raw pitcher/batter/team ID, Trackman,
  과거 label posterior 추가, test batch 집계는 금지한다.
- 예측은 `0.85 × frozen R26 + 0.15 × calibrator`로 고정한다. calibrator는 강정규화
  logistic, shallow HGB, native CatBoost를 모두 같은 sample OOF에서 비교한다.
- 각 방식은 2021·2022 모두 고정 R26 sample anchor보다 개선해야만 full OOF로 승격한다.
  full OOF 뒤에도 R26 joint simplex에서 weight ≥0.05, 양 시즌 비악화, 평균 Brier
  `-0.000005` 이하일 때만 2024·패키지·제출을 허용한다.

### R46 표본 OOF — 반려

| 모델 | 2021 Δ Brier | 2022 Δ Brier | 2022 2S Δ | 판단 |
| --- | ---: | ---: | ---: | --- |
| Logistic | +0.000147602 | +0.000035 | -0.000032 | 반려 |
| HGB | +0.000116358 | +0.000055 | -0.000052 | 반려 |
| LightGBM | +0.000248895 | +0.000019 | -0.000114 | 반려 |
| CatBoost | +0.000061343 | +0.000063 | -0.000067 | 반려 |

2022의 2스트라이크 조각은 일부 개선했지만, 2021을 포함한 전체 고정 R26 Brier는 네
방식 모두 악화했다. R26이 이미 상당히 잘 보정되어 있고, 이전 시즌 proxy 잔차가 다음
시즌 R26의 전역 bias로 안정 전이되지 않는다는 증거다. R46은 full OOF·simplex·2024·
패키지·Dacon 제출로 승격하지 않는다. 근거는
`artifacts/r46_r26_residual/screen_metrics.csv`에 보존한다.

## R47 — R31 Trackman 교사의 실제 구종 범주 복원 (사전 등록)

발견: R26 OOF 연구 교사는 `tagged_pitch_type`, `auto_pitch_type`,
`pitch_type_group`를 Trackman 수치와 함께 입력으로 썼지만, 실제 R31 패키지 교사는
수치 8개만 읽었다. 따라서 실제 919.891 제출의 soft label 생성 사양이 OOF에서 승인된
교사보다 약했다. R47은 이 누락만 복원하는 controlled ablation이다.

- control은 R31과 동등하게 Trackman 수치만 받는 LightGBM 교사, candidate는 같은
  행·같은 seed·같은 R18 matrix에 세 실제 구종 범주만 추가한 LightGBM 교사다. 학생은
  둘 다 R18 pre-pitch 입력만 받고 `0.30` soft label을 받는다.
- 교사 확률은 각 student training 행에 대해 오직 그 이전 시즌 교사로 생성한다. 현재
  validation Trackman은 teacher ceiling 보고에만 쓰며, student 및 제출 runtime에 들어가지
  않는다. `pitch_of_pa`, game ID, batter crosswalk/외부 데이터는 이번 ablation에 넣지 않는다.
- 2021·2022 표본 OOF에서 type-aware student가 numeric-only student보다 양 시즌 모두
  개선할 때만 full OOF로 승격한다. 그 뒤 R26 0.05 simplex gate(weight ≥0.05, 양 시즌
  비악화, 평균 `-0.000005`)를 통과한 경우에만 R31-type-aware 최종 패키지와 2024/Dacon
  단계를 고려한다.

### R47 표본 OOF — 반려

| 항목 | 2021 type-aware − numeric | 2022 type-aware − numeric |
| --- | ---: | ---: |
| Trackman teacher Brier | -0.000066 | -0.000017 |
| Trackman-free student Brier | -0.000027 | +0.000054 |

실제 구종 범주는 교사 ceiling을 양 시즌 개선했다. 그러나 같은 `0.30` soft target으로
R18 LightGBM 학생에 전달하면 2022 student가 악화했다. 즉 R31의 사양 불일치는 실제로
존재하지만, 이 교사 정보는 현재 증류 연결 방식에서 안정적인 제출-side 신호가 아니다.
R47은 full OOF·R26 blend·2024·패키지·Dacon 제출로 승격하지 않는다. 근거는
`artifacts/r47_type_teacher/screen_metrics.csv`에 보존한다.

## R37 — post-break F 전용 bounded residual (사전 등록)

가설: R36은 pre-break F의 높은 label posterior를 직접 전달해 2023과 2024에서
악화했다. 하지만 F 체제 변화 이후에도 R26 Trackman-student component의 사전 투구
확률에는 작고 안정적인 잔차가 남을 수 있다. 2023 F의 **out-of-time anchor**를
기준으로 2023 label 잔차만 ridge로 학습해 2024 F에만 제한적으로 보정한다.

- anchor는 cutoff 이전에만 재학습한 R26-style Trackman-student LightGBM component다.
  전체 R26 ensemble의 2023 OOF가 보관돼 있지 않으므로, 이것은 screen proxy이며
  통과 시에만 전체 ensemble gate를 별도로 수행한다.
- pre-break F의 label posterior·count·entity rate를 새 feature로 만들지 않는다.
  사용 feature는 anchor, 공인 row-local ASOF, hand·count·base·inning·점수·팀 등
  사전 투구 상태뿐이다. Trackman·매핑·다른 scored row는 residual 추론에 없다.
- ridge `alpha=300`, correction clip `±0.04`는 사전 고정한다. 2023 F로 fit하고
  2024 전체 및 F Brier가 anchor보다 **모두** 개선할 때만 full R26 gate로 승격한다.

### R37 component screen — full R26 gate 승격

300,000행으로 재학습한 pre-cutoff R26-style student component에 대해, 2023 F로
학습한 residual은 2024 F에서 `-0.000278228877`, 전체에서 `-0.000032936560`
개선했다. pre-break F posterior를 쓰지 않는 작은 보정도 F 체제 변화 뒤에 유효할
가능성이 있다. 다만 component 단독 결과이므로, R26의 고정 네 구성 비율에 얹는
full gate를 한 번 수행한다.

### R37 full R26 gate — 반려

R26 고정 비율(`0.10/0.15/0.50/0.25`)을 2023과 2024 cutoff에서 재현해 같은
residual을 적용한 결과는 반대였다. 2024 전체 Brier는 `+0.000059469126`, F Brier는
`+0.000502360537` 악화했다. component 단독의 개선은 R18 구성과 결합된 확률에
이식되지 않았다. 따라서 R37은 패키지·Dacon 제출·후속 blend 대상으로 올리지
않는다. 이 반려 결과만으로 당시 R26 제출 구성과 보관 중이던 R35 후보는 변경하지
않는다. 이후 R35의 실제 제출 결과에 따른 챔피언 승격은 위 R35 기록을 따른다.

## R36 — F-regime 계층 residual과 중립 ASOF (사전 등록)

가설: `game_type=F`의 성공률은 2022년 0.709에서 2023년 0.473으로 구조적으로
변했다. 기존 R18/R26은 F를 raw 범주로 보지만, game-type 조건부 선수 효과와
post-break 현재 시즌 상태를 별도 계층으로 표현하지 않는다. F 전용 residual은
기존 global blend의 이 영역 오차를 줄일 수 있다.

- 계층은 game type → 투수/타자 → 투수×타자 손 → 투수×pressure×타자 손,
  투수×base-out, 투수×상대팀으로 고정한다. 각 posterior에 부모 residual,
  support reliability, `reliability × residual`을 함께 제공한다.
- 현재 시즌 ASOF는 history에서 차감한 각 행 자체의 투수·타자 누적만 쓰며,
  F 변화에 오래된 높은 F prior가 스며들지 않도록 중립 0.5의 20/50/100
  smoothing posterior를 제공한다. validation/test 행 간 집계는 없다.
- F 변화 이전인 2021–2022는 판정 자료로 쓰지 않는다. 2022→2023은 discovery,
  2023→2024는 confirmation이다. CatBoost·LightGBM·HGB 모두 F 행에서 기존
  R18 direct-Brier control과 비교하고, 두 전이에서 모두 개선한 모델만 전체
  2024 F OOF 및 R26 보호 결합 gate로 승격한다.

### R36 결과 — 화면 단계 반려

100,000개 학습 행과 F 검증 25,000개 행의 독립 표본 screen에서, 계층 posterior를
직접 입력한 세 모델은 두 전이 모두 control보다 크게 악화했다. 값은 Brier의
`candidate - control`이며, 음수만 개선이다.

| 전이 | HGB | LightGBM | CatBoost |
| --- | ---: | ---: | ---: |
| 2022→2023 F | +0.015402 | +0.024947 | +0.032573 |
| 2023→2024 F | +0.023675 | +0.024204 | +0.026023 |

따라서 full OOF, R26 보호 simplex, 2024 최종 후보 평가, 패키지 및 Dacon 제출은
모두 실행하지 않는다. 과거 F의 높은 성공률을 계층 posterior가 강하게 전달해
구조 변화 첫해에 편향되는 것이 직접 원인으로 보인다. `game_type=F` 자체의
regime 분리는 유효한 관찰이지만, pre-break F label을 직접 posterior 피처로 쓰는
방식은 반려한다. 다음 가설은 과거 F posterior를 완전히 제외하고 R26 예측에서
출발하는 post-break F 전용 residual이어야 한다.

## R24 — 비정답 asof 누적률의 이전 시즌 snapshot delta (사전 등록)

가설: R18이 복원한 현재 시즌 success evidence와 달리, 공식 누적
`reverse/middle/ball/strike`, 타자 `middle`, 그리고 pitch-mix는 장기 수준만
표현한다. 이전 시즌까지의 마지막 공식 asof snapshot을 동결해 빼면, 현재
시즌의 위험 성향·구종 변화가 추가 제구 신호를 제공할 수 있다.

- 먼저 모든 rate에 대해 `n × rate`가 정수 count로 복원되는지, pitch-mix
  component 합이 denominator를 넘지 않는지, 2021·2022 cutoff에서 frozen
  snapshot delta가 유효한지를 구조 gate로 검사한다.
- 통과 시 `outcomes`, `pitchmix`, `all` 세 블록을 각각 R18 both control에
  더하고 HGB·LightGBM·CatBoost를 동일 100,000/25,000 표본 OOF에서 비교한다.
- 각 model×block은 두 시즌 모두 동일 R18 control보다 paired Brier가 낮을 때만
  전체 OOF로 승격한다. 2023·2024·블렌드·패키지·Dacon 제출은 화면 단계에서
  금지한다.
- 추론은 현재 행의 공식 asof 값과 학습 데이터 이전 시즌의 동결 snapshot만 쓴다.
  테스트 행의 집계·정렬·다른 행·현재 투구 결과는 쓰지 않는다.

### R24 결과 — 전체 OOF 반려

구조 gate는 2019–2022 OOF 976,060행에서 통과했다. 모든 `n × rate`는 허용
오차 안에서 정수 count로 복원됐고, pitch-mix component 합 초과와 두 cutoff의
snapshot delta 오류는 0건이었다. 화면 OOF에서는 아래 하나만 두 시즌 모두
R18 control을 이겨 전체 OOF로 승격했다.

| block·모델 | 2021 screen Δ | 2022 screen Δ | 판단 |
| --- | ---: | ---: | --- |
| pitch-mix delta HGB | -0.000052025 | -0.000088168 | 전체 OOF 승격 |

전체 OOF에서는 2021에 `-0.000059812` 개선했지만 2022에
`+0.000025305` 악화했다. 두 시즌 비악화 조건을 만족하지 못하므로 R24는
반려한다. 2024·패키지·Dacon 제출은 실행하지 않는다.

반려 이후 생성된 R18 joint simplex 산출물은 gate 순서를 어긴 **진단 파일**이며
후보 선택 근거로 사용하지 않는다. 코드도 full paired gate가 통과하지 않으면
joint gate를 거부하도록 수정했다. 산출물은 `artifacts/r24_asof_delta/`에 보존한다.

## R25 — TabM형 batch-ensemble 확률 앵커 (사전 등록)

가설: 현재 R18은 HGB 중심이므로, 동일 R18 피처를 입력하되 shared embedding과
rank-one batch-ensemble linear layer를 쓰는 TabM형 모델이 낮은 오차 상관을 낼 수
있다. 단독 최고점보다 R18 final과의 안정적 블렌드 이득을 목적으로 한다.

- 투수·타자·저카디널리티 상황은 fold-local vocabulary embedding, 나머지는
  fold-local median 대체·표준화한다. R18 success decomposition도 동일하게 추가한다.
- 고정 구조: member 4개, shared numeric projection 96, batch-ensemble hidden 160,
  dropout 0.1, AdamW 4e-4, cosine, 14 epoch·patience 3, `0.8 BCE + 0.2 Brier`.
- 2021·2022 각각 100,000/25,000 표본 OOF에서 R18 final의 정확한 OOF 확률과
  0.05 scalar blend를 비교한다. weight >= 0.05이고 두 시즌 모두 개선할 때만
  전체 OOF로 승격한다. 2023·2024·패키지·Dacon 제출은 금지한다.

### R25 결과 — 화면 OOF 반려

| 모델 | 2021 R18 대비 Δ Brier | 2022 R18 대비 Δ Brier | scalar blend weight | 판단 |
| --- | ---: | ---: | ---: | --- |
| TabM형 batch-ensemble | +0.001689210 | +0.002168727 | 0.00 | 반려 |

두 시즌 모두 R18 앙상블보다 크게 악화했고 0.05 격자에서 후보의 최적 가중치도
0.00이었다. TabM은 다양성 앵커 역할을 하지 못했으므로 전체 OOF·2024·패키지·
Dacon 제출로 승격하지 않는다. 산출물은 `artifacts/tabm_research/`에 보존한다.

## R26 — Trackman 학습 전용 교사 정보: 정밀 정렬 감사 (사전 등록 및 1차 결과)

가설: Trackman의 현재 구종·물리 측정치는 테스트 시점에는 없지만, 제공된 학습
기간에서만 교사 모델 및 보조 과제의 privileged information으로 사용할 수 있다.
최종 학생은 R18의 투구 전 입력만 사용한다. 먼저 `train.csv`와
`trackman_history.csv`를 경기·투구 단위로 고정밀 정렬하며, 정렬에는
`control_success`와 Trackman 물리 측정치를 사용하지 않는다.

- 매칭 토큰은 이닝·초말·볼/스트라이크·아웃·투수/타자 손뿐이다.
- 후보 경기는 같은 시즌·월·요일 안에서만 비교하고, 상호 최선·game score
  `>= 0.98`·margin `>= 0.10`·행별 exact-token coverage `>= 0.95`를 모두
  통과해야 한다.
- 불일치 구간은 SequenceMatcher의 동일 토큰 block만 남기며, 한 main/Trackman
  행이 둘 이상에 연결되면 실패한다.
- 2021·2022 OOF의 학생 예측에는 validation Trackman을 절대 입력하지 않는다.
  2024는 이번 연구에서 읽거나 선택에 사용하지 않는다.

### R26 정렬 감사 결과 — 통과

| 시즌 | 승인 경기 | 정확 정렬 행 | main 행 커버리지 |
| --- | ---: | ---: | ---: |
| 2019 | 566 | 164,458 | 69.27% |
| 2020 | 552 | 168,238 | 68.93% |
| 2021 | 552 | 167,715 | 67.88% |
| 2022 | 497 | 147,570 | 59.63% |
| 2023 | 551 | 165,594 | 67.44% |

각 시즌은 최소 100 승인 경기와 100,000 정확 정렬 행 gate를 통과했다. 따라서
R26은 다음 단계인 fold-local Trackman 교사 성능 상한 및 OOF soft-label 학생
화면 검증으로 승격한다. 정렬 산출물은
`artifacts/r26_trackman_alignment/{2019..2023}/`에 보존한다.

### R26 교사·학생 화면 OOF — LightGBM·CatBoost 승격, HGB 반려

교사는 현재 구종·구속·회전·무브먼트·릴리스값을 받고, 학생은 R18 투구 전
피처만 받는다. 학생의 matched soft label은 해당 행을 학습에 사용하지 않은
이전 시즌 교사 예측만 `0.30` 비율로 섞었다. validation Trackman은 교사 상한
측정에만 쓰고 학생 추론에는 전달하지 않았다.

| 모델 | 2021 교사 Δ | 2022 교사 Δ | 2021 학생 Δ | 2022 학생 Δ | 판단 |
| --- | ---: | ---: | ---: | ---: | --- |
| HGB | -0.000977 | -0.000635 | -0.000045 | +0.000213 | 반려 |
| LightGBM | -0.001488 | -0.000947 | -0.000875 | -0.000402 | 전체 OOF 승격 |
| CatBoost | -0.001876 | -0.000776 | -0.000821 | -0.000304 | 전체 OOF 승격 |

### R26 전체 OOF 및 실제 R18 final gate — LightGBM 통과

전체 OOF에서는 LightGBM 학생이 동일 direct-Brier control 대비 2021
`-0.000328422386`, 2022 `-0.000001865318`로 모두 개선했다. CatBoost는
2021 `-0.000458126195` 개선 뒤 2022 `+0.000091751339` 악화로 반려했다.

LightGBM만 실제 R18 final의 네 고정 성분과 0.05 simplex에서 재평가했다.
이전 s200 gate 결과는 진단용으로만 보존하며, 최종 판단에는 사용하지 않았다.

| 항목 | 2021 Brier | 2022 Brier |
| --- | ---: | ---: |
| R18 final 기준 | 0.245153436907 | 0.243123202696 |
| R26 공동 OOF blend | 0.245137413418 | 0.243103782580 |
| Δ | -0.000016023488 | -0.000019420115 |

공동 최적 가중치는 기존 LightGBM `0.10`, R18 pitcher HGB `0.15`, R18 both
HGB `0.50`, R18 both LightGBM `0.00`, R26 LightGBM 학생 `0.25`다. 독립적인
2021→2022 candidate-share transfer도 R26 `0.15`에서 두 시즌 모두 개선했다.
따라서 R26은 OOF gate를 통과했다. 다만 이미 소진·동결한 2024 및 실제 Dacon
제출 점수는 다시 사용하지 않으므로, 이 연구 턴에서는 패키지화·제출·기준선
교체를 하지 않는다. 산출물은 `artifacts/r26_trackman_teacher/`에 보존한다.

## R22 — Trackman 익명 투수 교차식별 감사 (사전 등록)

가설: 공식 Trackman 로그의 투수별 물리 특성을 활용하기 전에, 메인 익명
`pitcher_id`와 `pitcher_trackman_id`가 동일 인물임을 구종 사용 궤적으로
재현 가능하게 식별할 수 있다.

- 이전의 3차원 전체 구종비율 nearest mapping은 stable 0건으로 기각됐다.
- 새 fingerprint는 라벨·현재 투구 측정값 없이, 복원한 과거 구종군의
  시즌×월·시즌×카운트·시즌×이닝 사용 비율 및 표본량만 쓴다.
- 2021 OOF는 2019–2020만, 2022 OOF는 2019–2021만 사용한다. validation
  연도와 이후 연도의 main/Trackman 행은 매핑에 쓰지 않는다.
- 승인 기준: hand별 mutual nearest, cosine >= 0.80, 2순위 대비 margin >=
  0.015, 모든 leave-one-history-season 재학습에서 같은 pair 재현.
- R23 물리 피처·모델 학습으로 넘어가는 gate: 두 cutoff 모두 승인 pair >=
  20개이면서 validation 행 coverage >= 5%.
- 이 audit은 mapping CSV와 요약만 생성한다. 2024, Dacon 제출, 테스트 행
  집계·보정은 사용하지 않는다.

### R22 결과 — 통과

| cutoff (OOF) | history | 승인 mapping | validation 투수 coverage | validation 행 coverage | 판정 |
| --- | --- | ---: | ---: | ---: | --- |
| 2021 | 2019–2020 | 79 | 16.58% | 19.16% | 통과 |
| 2022 | 2019–2021 | 126 | 23.08% | 30.06% | 통과 |

두 cutoff 모두 최소 20 mapping·5% 행 coverage gate를 통과했다. 각 mapping은
hand별 mutual nearest이며, 해당 history의 매 season을 하나씩 제외한 재학습에서
동일 pair가 재현됐다. 산출물은 `artifacts/trackman_mapping/`에 보존한다.

## R23 — 승인 Trackman 물리 프로필 (사전 등록)

가설: R22에서 승인된 투수의 과거 Trackman 물리 프로필(구속·회전·무브먼트·
릴리스 특성)이 R18의 결과 이력과 독립적인 제구 신호를 제공한다.

- 현재 투구의 실제 구종·Trackman 측정값은 쓰지 않는다. 모든 값은 cutoff
  이전 Trackman 이력의 투수별 집계다.
- mapping이 없는 투수는 고정 과거 global fallback과 `tm_map_seen=0`만 쓴다.
- 동일 R18 both control 대 R18+물리 프로필(57개)의 **paired** 표본 OOF를
  HGB·LightGBM·CatBoost 모두에서 2021·2022에 실행한다.
- 두 시즌 모두 paired Brier가 개선한 모델만 전체 OOF로 승격한다. 그렇지
  않으면 R23을 종료하며 2023·2024·제출을 사용하지 않는다.

### R23 표본 OOF 결과 — 반려

| 모델 | 2021 paired Δ Brier | 2022 paired Δ Brier | 판정 |
| --- | ---: | ---: | --- |
| HGB | +0.000148739 | -0.000077885 | 반려 |
| LightGBM | +0.000347640 | +0.000284920 | 반려 |
| CatBoost | +0.000358307 | +0.000207768 | 반려 |

2021 mapping coverage는 19.36%, 2022는 30.11%였다. HGB는 2022에서만 작은
이득이 있었으나, 사전 등록한 양 시즌 개선 게이트를 통과하지 못했다. R23은
전체 OOF·OOF reblend·2023/2024·Dacon 제출로 승격하지 않는다. 결과는
`artifacts/trackman_physical/`에 보존한다.

## R01 — 2024 기준선 오차 지도

- 실행: `make diagnostics-2024`
- 산출물: `artifacts/diagnostics_2024/`
- 고정 앙상블 재구성 Brier: **0.247983203580**
- 10-bin calibration ECE: **0.00910906**

주요 오차 구간은 `투수 손×타자 손=2_1`, `0-2` 카운트, 9월, 무주자,
투수/타자별 이질성이었다. 이는 이후의 hand/count/month 계층 이력 가설의
근거이며, 테스트 데이터에서 해당 그룹을 집계한다는 뜻이 아니다.

## R02 — 손·카운트·월 시간 안전 계층 이력

가설: 기존 compact hand HGB의 투수/타자 손 대결 이력에 전역 손 조합,
전역 카운트, 월, 투수·타자별 손×카운트 이력을 추가하면 진단 구간의
확률 오차가 줄어든다.

- 피처 설정: `entity_hand_count_compact` (98개 피처)
- 모든 target encoding은 예측 시즌보다 앞선 시즌의 정답만 사용한다.
- 화면 검증은 HGB, LightGBM, CatBoost 모두에 동일하게 수행했다.

| 모델 | 기존 compact 2024 표본 Brier | hand/count 2024 표본 Brier | 판정 |
| --- | ---: | ---: | --- |
| HGB | 0.24826934 | 0.24828545 | 반려 |
| LightGBM | 0.24925671 | 0.24934975 | 반려 |
| CatBoost | 0.24992923 | 0.24984100 | 전체 검증 승격 |

CatBoost 전체 2024 Brier는 **0.248107533979**로 기존 CatBoost
`0.248120158631`보다 작게 개선됐다. 단독 순위는 여전히 HGB보다 낮으므로,
OOF 기반 앙상블 다양성 검증을 추가로 수행했다.

## R03 — 새 CatBoost OOF 블렌드 검증

- 새 CatBoost OOF: 2021 Brier `0.246415003710`, 2022 Brier `0.243738480584`
- 선택: 2021·2022 expanding-window OOF를 함께 사용한 0.05 simplex grid
- 2024는 가중치 고정 후 한 번만 평가

새 모델을 포함한 4모델 격자는 `HGB 0.60 + LightGBM 0.20 + compact HGB
0.20 + 새 CatBoost 0.00`을 선택했다. 이 고정 블렌드의 2024 Brier는
**0.248010392106**으로 기존 최종 앙상블 `0.247983203580`보다
**0.000027188526 악화**됐다.

결론: hand/count CatBoost는 제출 후보로 승격하지 않는다. 기존 제출 ZIP과
가중치는 변경하지 않는다.

## R04 — PyTorch 범주 임베딩 tabular 후보

가설: 투수·타자 ID와 경기 상황의 범주 임베딩을 time-safe 수치 이력과
결합하면 트리와 다른 오차를 만들어 블렌드가 개선될 수 있다.

- 구현: `baseline/pytorch_tabular.py`
- 입력: 기존 `entity_hand_compact`의 76개 피처
- 모델: 투수/타자/상황 범주 10개 embedding + 수치형 66개 표준화 + MLP
- 범주 사전과 수치 평균·표준편차는 각 학습 시즌에서만 적합했다.
- 조기 종료용 내부 분할도 학습 시즌에서만 고정 seed로 만들었다.

| 검증 | PyTorch Brier |
| --- | ---: |
| 2021 expanding-window OOF | 0.246915287681 |
| 2022 expanding-window OOF | 0.245193156712 |
| 2024 전체 holdout | 0.249041393651 |

PyTorch를 포함한 5모델 0.05 simplex 격자는 OOF에서
`HGB 0.60 + LightGBM 0.20 + compact HGB 0.15 + PyTorch 0.05`를 선택했다.
그러나 가중치를 고정한 2024 Brier는 **0.247992684256**으로 기준선보다
**0.000009480676 악화**됐다. PyTorch의 OOF 다양성은 확인됐지만, 최종
holdout 개선 게이트를 통과하지 못했으므로 제출 후보에서 제외한다.

## R05 — 실제 최종 앙상블의 nested OOF 보정 재감사

기존 affine 보정 산출물은 compact entity-hand HGB 배포 전의 가중치를
사용했다. 따라서 제출 블렌드 `CatBoost 0.05 + LightGBM 0.30 + compact
HGB 0.65`에 대해서만 새로 검증했다.

- 방법 목록은 identity, affine(ridge=1,000), beta(C=0.001), 50-bin
  isotonic으로 사전 고정했다.
- 2021 OOF로 각 보정기를 적합하고 2022 OOF에서 방법을 선택했다.
- 선택된 방법만 2021–2022 OOF 전체에 재적합한 뒤 2024를 한 번 평가했다.

| 2022 방법 선택 | Brier |
| --- | ---: |
| identity | **0.243340276889** |
| affine | 0.243415355707 |
| isotonic | 0.243449427502 |
| beta | 0.244081439310 |

identity가 선택됐고, 2024에서도 raw/calibrated Brier는 모두
**0.247983203580**이다. 시즌별 base rate 이동 때문에 과거 OOF에서 만든
전역 보정이 2025의 사후 보정 근거가 되지 않는다는 결과다. 따라서 최종
제출에 보정기를 추가하지 않는다.

## R06 — 실제 제출 ZIP 행 독립성 감사

`submit_hgbcatlgbhand.zip`을 추출한 뒤 내부 `script.py`를 black-box로
세 번 실행했다. anchor 행은 단독, 다른 행+동일 행 복제, 무작위 순서
변경 입력에서 모두 같은 확률을 반환했다.

| 검사 | 최대 절댓값 차이 |
| --- | ---: |
| 단독 vs 다른 행 혼합 | 0.0 |
| 혼합 vs 순서 변경 | 0.0 |
| 원본 행 vs 동일 복제 행 | 0.0 |

이는 모델 코드 경로에서 테스트 행 집계·빈도·순서·다른 행 label을 쓰지
않는다는 실행 증거다. 결과는
`artifacts/model_zoo_final/independence_audit.json`에 기록했다.

## R07 — 최근 시즌 가중치 HGB/LGB/CatBoost

가설: 2025 예측에는 최근 시즌이 더 가까우므로, 반감기 2년의 가중치를
entity target map과 모델 학습 손실 모두에 적용하면 일반화가 개선될 수
있다. 이 가설은 2024를 보지 않고 2021–2022 OOF로만 선별했다.

- 공통 설정: `entity_hand_compact_recent2`
- 모델 표본 화면: HGB·LightGBM·CatBoost 모두 수행
- 전체 OOF 승격: 표본 평균이 가장 좋았던 HGB만 수행

| 전체 OOF | 기존 compact HGB | recent2 HGB | recent2 - 기존 |
| --- | ---: | ---: | ---: |
| 2021 | 0.245681566204 | 0.245685201205 | +0.000003635001 |
| 2022 | 0.243370589818 | 0.243440794645 | +0.000070204827 |

두 OOF 시즌 모두 악화했으므로 최근성 가중치는 기각한다. 2024 holdout,
OOF reblend, 제출 패키지는 실행·변경하지 않았다.

## R08 — 주자 상황별 투수·타자 이력

가설: raw `base_state`만 보는 것보다 투수/타자의 base-state 조건부 과거
성공률을 계층 fallback과 함께 제공하면 확률을 개선할 수 있다. 새
`entity_hand_base_compact`은 기존 hand map에 `pitcher_base`와
`batter_base`를 더한 86개 피처이며, 모든 map은 예측 시즌 전의 label로만
적합했다.

- HGB·LightGBM·CatBoost를 2021–2022 OOF 표본에서 같은 피처로 비교했다.
- HGB만 표본 평균 개선이 있어 전체 OOF와 고정 2024 평가로 승격했다.

| 전체 OOF | 기존 compact HGB | hand/base HGB | 차이 |
| --- | ---: | ---: | ---: |
| 2021 | 0.245681566204 | 0.245628968728 | -0.000052597475 |
| 2022 | 0.243370589818 | 0.243373914498 | +0.000003324681 |

OOF 평균은 작게 개선됐지만, exact final 3모델에 이 후보만 추가한 0.05
simplex 격자는 `CatBoost 0.10 + LightGBM 0.45 + hand/base HGB 0.45`를
선택했다. 고정 2024 Brier는 **0.247989805030**으로 기준선보다
**0.000006601449 악화**됐다. 따라서 후보는 제출에 포함하지 않는다.

## R09 — 행 단위 상황 OOF 스태킹

가설: 최종 3모델의 확률을 현재 투구의 저카디널리티 상황과 함께
정규화된 logistic meta-model에 넣으면, 테스트 행 간 정보를 쓰지 않고도
조건부 보정을 만들 수 있다. ID·season·테스트 집계는 의도적으로 제외했다.

- 방법: identity, 세 base 확률만 쓰는 logistic, base 확률+카운트·주자·손·
  이닝·점수·cold-start·as-of 수치형 context logistic
- 방법 선택: 2021 OOF 적합 → 2022 OOF 평가
- 선택된 방법만 2021–2022 OOF에 재적합해 2024를 한 번 평가

| 2022 방법 선택 | Brier |
| --- | ---: |
| identity | **0.243340276889** |
| blend logistic | 0.243457002345 |
| context logistic | 0.243599335420 |

identity가 선택돼 2024 raw/stacked Brier도 모두 **0.247983203580**이다.
상황을 이용한 사후 스태킹은 현 시즌 이동을 안정적으로 일반화하지 못해
제출에 추가하지 않는다.

## R10 — stronger smoothing compact-HGB 블렌드 (제출 후보)

기존 compact hand의 target encoding smoothing `(100, 100, 300)` 주변만
사전 등록해 약한 `(50, 50, 150)`·강한 `(200, 200, 600)` 값을 동일하게
HGB·LightGBM·CatBoost에 적용했다. 2021–2022 OOF 표본에서 강한 수축 HGB
만 후보가 되었고, 전체 OOF 및 블렌드 게이트로 승격했다.

| 고정 평가 | Brier |
| --- | ---: |
| 기존 최종 블렌드 | 0.247983203580 |
| s200 후보 블렌드 | **0.247976498048** |
| 차이 | **-0.000006705533** |

가중치 `CatBoost 0.10 + LightGBM 0.45 + compact HGB 0.20 + s200 HGB 0.25`는
2021–2022 expanding-window OOF의 0.05 simplex 격자로만 선택했고, 그 뒤
2024를 한 번 평가했다.

- 제출 후보 ZIP: `artifacts/model_zoo_s200/packages/submit_s200blend.zip`
- 이름 길이: 20자 (30자 제한 통과)
- ZIP smoke: `data/`, `open/` 경로 모두 통과
- 행 독립성: 단독/혼합/중복/순서 변경의 최대 확률 차이 0.0
- 최종 ZIP 245,789행 벤치마크: 12.21초, 최대 RSS 약 1.47GiB,
  시간·메모리 게이트 통과

사용자 제출로 확인한 실제 Dacon 점수는 **833.5911856335**다. 기존 기준선의
**823.7867988131**보다 **9.8043868204점 상승**했으므로, s200을 현재의 실측
기준선으로 승격한다. 기존 ZIP은 재현·비교용 fallback으로 보존한다.

## 다음 작업

1. 현 단계에서 HGB·LightGBM·CatBoost·PyTorch·확률 보정을 각 강점에 맞춰
   검증했다. 제출 기준선은 실측 833.5911856335의 s200 ZIP으로 갱신한다.
2. 최근성 가중치는 2021–2022 OOF에서 기각했다. 다음 연구도 2024
   holdout을 더 소비하지 않고, OOF에서만 고정 가능한 피처/블렌드 가설을
   먼저 설계한다.
3. hand/base 조건부 이력은 OOF를 통과했지만 고정 2024 블렌드에서
   불합격했다. 새 s200 제출 기준선에는 추가하지 않는다.
4. 행 단위 상황 스태킹은 2021→2022 OOF에서 identity보다 약해 기각했다.
5. s200 블렌드는 로컬·실제 리더보드 승격 게이트를 통과했다. 이후 후보는
   이 실측 기준선을 넘을 때만 제출 대상으로 검토한다.
6. Trackman은 현재 strict ID 매핑이 0건이므로, 안정 매핑을 새로 입증하지
   못하는 한 재시도하지 않는다.

## R11 — compact-hand 다중 수축 posterior (사전 등록)

가설: 단일 target-encoding smoothing보다, 동일한 과거 entity 통계의
`25·100·300` 수축 posterior를 함께 제공하면 모델이 현재 행의 이력 표본 수와
상황에 맞는 수축 강도를 선택할 수 있다. 이는 테스트 행 분포나 다른 테스트
행을 사용하지 않는 고정 feature 확장이다.

- 설정: `entity_hand_compact_multiscale`; 기존 compact-hand의 core row/as-of와
  hand entity bundle만 유지하고, entity별 posterior 12개를 추가한다.
- 화면 검증: HGB·LightGBM·CatBoost 모두를 2021·2022 expanding-window OOF
  표본에서 비교한다.
- 승격 규칙: 두 OOF 시즌의 평균 Brier와 기존 블렌드 대비 다양성이 명확한
  모델만 전체 OOF로 올린다. 이 단계에서는 2024·블렌드 가중치·제출 ZIP을
  사용하거나 변경하지 않는다.

### R11 결과 — 2024 미사용, 제출 후보 불승격

표본 OOF에서는 HGB·LightGBM·CatBoost를 모두 평가했다. CatBoost는 기존
compact보다 불리했고, LightGBM은 표본 이득과 달리 전체 OOF에서 두 시즌 모두
기존 LightGBM보다 악화해 제외했다.

| 전체 OOF | s200 compact HGB | multiscale HGB | multiscale - s200 |
| --- | ---: | ---: | ---: |
| 2021 | 0.245621125795 | 0.245709043855 | +0.000087918060 |
| 2022 | 0.243394745782 | 0.243334295095 | -0.000060450688 |
| 평균 | **0.244507935788** | 0.244521669475 | +0.000013733687 |

기존 3모델, s200 HGB, multiscale HGB를 함께 둔 5모델 0.05 simplex OOF 격자는
`CatBoost 0.10 + LightGBM 0.40 + compact HGB 0.05 + s200 HGB 0.20 +
multiscale HGB 0.25`를 선택했다. 그러나 s200 4모델 OOF 평균
`0.244404832134`에 비해 `0.244399819073`으로 차이가 **-0.000005013061**에
그쳤고, 2021은 악화·2022만 개선했다.

따라서 두 OOF 시즌에서 안정적인 이득이라는 사전 승격 조건을 충족하지 못한다.
2024를 읽거나 평가하지 않았고, 제출 ZIP·가중치·기준선은 변경하지 않는다.

## R12 — 이닝 구간·경기 유형 조건부 player history (사전 등록)

가설: 전역 이닝·경기 유형 원시 변수 외에, 투수의 이닝 구간별·타자의
경기 유형별 과거 성공률을 compact-hand의 player posterior로부터 계층 fallback
시키면, 경기 맥락에 따른 선수별 제구 차이를 포착할 수 있다.

- 설정: `entity_hand_inningtype_compact`. 기존 76개 compact-hand에
  `pitcher_inning`, `batter_game_type` 시간 안전 map만 추가한다.
- 화면 검증: HGB·LightGBM·CatBoost 모두를 2021·2022 expanding-window OOF
  표본에서 비교한다.
- 승격: 두 OOF 시즌의 단독·블렌드 이득이 안정적일 때만 전체 OOF로 올린다.
  2024·제출 ZIP은 이 단계에서 읽거나 변경하지 않는다.

### R12 결과 — OOF 화면 단계 반려

| 모델 | 2021 OOF screen | 2022 OOF screen | s200 대비 판단 |
| --- | ---: | ---: | --- |
| HGB | 0.245170765395 | 0.243655326367 | 2021 악화, 2022 개선 |
| LightGBM | 0.246238213201 | 0.244614930015 | 2021 개선, 2022 악화 |
| CatBoost | 0.246950427013 | 0.245684159382 | 두 시즌 모두 악화 |

동일한 화면에서 s200 HGB/LGB/CatBoost의 결과와 비교하면 HGB·LightGBM은
각각 한 시즌에서만 개선했고 CatBoost는 일관되게 불리했다. 사전 승격 조건인
두 OOF 시즌의 안정적 이득을 만족하는 모델이 없으므로 전체 OOF·2024·블렌드
격자·제출 패키지를 실행하지 않았다.

## R13 — 레버리지 구간 조건부 player history (사전 등록)

가설: 원시 `li`와 log 변환만으로는 선수별 고레버리지 상황의 차이를 충분히
표현하지 못할 수 있다. 고정 구간 `low(≤0.7)`, `neutral(≤1.3)`,
`high(≤2.0)`, `extreme(>2.0)`별 투수·타자 과거 성공률을 compact-hand
posterior에 수축 fallback하면 보완 가능성이 있다.

- 설정: `entity_hand_leverage_compact`; test 행과 무관한 고정 `li` 구간 및
  과거 시즌 label만 사용한다.
- 화면 검증: HGB·LightGBM·CatBoost 전체를 2021·2022 OOF 표본에서 비교한다.
- 승격: 두 OOF 시즌에서 일관된 단독 또는 블렌드 이득이 확인될 때만 전체 OOF로
  올리며, 이 단계에서는 2024·제출 ZIP을 사용하지 않는다.

### R13 결과 — 전체 OOF 초기 게이트 반려

화면 OOF에서는 LightGBM만 s200 compact screen보다 두 시즌에 각각
`-0.000002893253`, `-0.000001976006` 개선했고, HGB는 시즌별 방향이
엇갈렸으며 CatBoost는 악화했다. 따라서 LightGBM만 전체 2021 OOF로 승격했다.

| 2021 전체 OOF | Brier |
| --- | ---: |
| 기존 entity LightGBM | **0.245526240039** |
| leverage compact LightGBM | 0.245914288030 |
| 차이 | +0.000388047991 |

표본 이득이 전체 OOF에서 재현되지 않았으므로 2022 전체 OOF·블렌드 격자·2024·
제출 패키지는 실행하지 않았다. 학습·제출 런타임 모두에 고정 leverage bucket과
entity 정의를 반영해 standalone 일치 테스트는 유지했다.

## R14 — 통합 상황 계층 player history (사전 등록)

가설: count, base occupancy, leverage는 각각 단독으로는 약했지만 서로 다른
투구 맥락을 나타낸다. 투수·타자의 hand posterior 위에 세 조건부 posterior를
동시에 제공하고, 각 조건부 map은 해당 선수의 단일 이력으로 수축 fallback하면
어느 한 조건부 이력이 희소해도 안정적인 보완 확률을 만들 수 있다.

- 설정: `entity_hand_situation_compact`. 기존 compact-hand의 4개 map에
  `pitcher/batter × count/base/leverage` 6개 시간 안전 map을 추가한다. 고정
  count/base/leverage bucket과 과거 시즌 label만 사용하며 평가 행 간 집계는 없다.
- 비교: HGB·LightGBM·CatBoost를 모두 2021·2022 expanding-window OOF 표본에서
  같은 후보군으로 평가한다.
- 승격 규칙: 두 시즌에서 s200 대응 모델 대비 같은 방향의 개선 또는 OOF simplex
  블렌드 다양성 이득이 확인된 모델만 전체 OOF로 올린다. 이 단계에서 2024,
  제출 ZIP, 블렌드 가중치는 읽거나 변경하지 않는다.

### R14 결과 — OOF 화면 단계 반려

| 모델 | 2021 s200 대비 | 2022 s200 대비 | 판단 |
| --- | ---: | ---: | --- |
| HGB | +0.000015870269 | -0.000080218345 | 시즌별 방향 불일치 |
| LightGBM | +0.000047213738 | +0.000293775329 | 두 시즌 모두 악화 |
| CatBoost | +0.000770010641 | +0.000248300671 | 두 시즌 모두 악화 |

통합 상황 HGB의 화면 Brier는 2021 `0.245114469729`, 2022
`0.243637314754`였다. 2022의 단독 이득은 있었지만, 사전 등록한 두 OOF 시즌의
안정성 조건을 만족하지 못했다. LightGBM과 CatBoost도 이득이 없었다. 따라서
전체 OOF·OOF simplex 블렌드·2024·제출 ZIP은 실행하거나 변경하지 않는다.

## R15 — s200 이후 세 축 OOF 연구 (사전 등록)

현 실측 기준선은 `submit_s200blend.zip`의 833.5911856335다. 다음 세 축은
2024를 읽지 않고 2021·2022 expanding-window OOF에서만 비교한다.

1. `s200_logistic_anchor`: raw pitcher/batter ID를 제외한 s200 시간 안전
   feature에 팀·손·count·base·inning·score·game type·초말을 one-hot 처리하고,
   나머지를 median+standardization한 `LogisticRegression(C=0.01, L2)`다.
2. `s200_pytorch_v2`: fold-local vocabulary·normalization, embedding+numeric
   projection+256/128 gated residual block, dropout 0.1, AdamW+cosine,
   `0.8 BCE + 0.2 Brier` loss를 고정한다.
3. `entity_hand_matchup_compact`: compact hand에 direct pitcher×batter map 한
   개를 추가하며 pitcher-hand posterior로 fallback하고 smoothing을
   `(200, 200, 600, 600, 1200)`으로 고정한다. HGB·LightGBM·CatBoost 모두
   같은 피처를 평가한다.

각 후보 예측은 row ID로 s200의 네 OOF 성분에 정렬하고 0.05 simplex grid로
평가한다. 표본 OOF에서는 후보 가중치가 0.05 이상이고 두 시즌 모두 s200보다
좋을 때만 전체 OOF로 승격한다. 전체 OOF는 두 시즌 비악화, 평균 Brier
0.000005 이상 개선, 후보 가중치 0.05 이상이 필요하다. 세 축의 통과 후보만
공동 grid로 결합하고, 최종 하나만 2024·패키지·Dacon 제출 게이트를 사용한다.

### R15 결과 — 세 축 모두 2024 미사용 반려

| 축/후보 | screen 2021 ΔBrier | screen 2022 ΔBrier | screen 판단 |
| --- | ---: | ---: | --- |
| L2 logistic anchor | -0.000113605439 | +0.000040566865 | 반려 |
| residual PyTorch v2 | -0.000095793581 | +0.000014518965 | 반려 |
| matchup HGB | -0.000259390311 | +0.000053879427 | 반려 |
| matchup LightGBM | -0.000105556252 | -0.000012477953 | 전체 OOF 승격 |
| matchup CatBoost | -0.000091814136 | +0.000008401057 | 반려 |

L2 anchor의 단독 screen Brier는 2021 `0.246027554562`, 2022
`0.244364245390`이고, PyTorch v2는 각각 `0.246147849558`,
`0.244655930836`이었다. 두 모델 모두 0.15의 OOF 가중치를 받았으나 2022
고정 s200 블렌드를 악화해 반려했다.

matchup LightGBM만 screen을 통과해 전체 OOF로 올렸다. 단독 전체 OOF Brier는
2021 `0.245968241416`, 2022 `0.243422146540`이었다. 그러나 s200 네 성분과
공동 0.05 simplex grid를 다시 적용하면 후보 가중치가 **0.00**이고 두 시즌
Brier가 s200과 동일했다. 평균 0.000005 개선·후보 가중치 0.05 조건을 통과하지
못했으므로, 공동 승자·2024 평가·패키지·Dacon 제출은 없다. 현재 s200 기준선은
변경하지 않는다.

## R16 — 누적 asof의 현재 시즌 투수 폼 분해 (사전 등록)

### 주제 발굴 감사 — 승격 근거 아님

공식 `asof_pitcher_n`과 `asof_pitcher_success_rate`를 감사한 결과, 전자는
투수별 현재 행 이전 관측 수와 일치하고 `round(n * success_rate)`는 현재 행
이전 성공 누적합과 일치했다. 이 구조를 이용해 이전 시즌까지의 동결 누적치를
빼면 테스트 배치의 다른 행이나 행 순서를 보지 않고 현재 시즌 성적만 복원할 수
있다.

주제 발굴 과정에서 이미 2021·2022 전체 OOF를 본 탐색치는 정식 승격 결과로
사용하지 않는다. `alpha=50`, 고정 5% anchor의 탐색 Brier는 2021
`0.245396898088`, 2022 `0.243340974073`이었고 s200 대비 각각
`-0.000054863841`, `-0.000016928266`이었다. 이 수치는 구현 재현 가능성을
확인한 상한 진단이며, 이후 파라미터를 다시 선택하는 근거로 사용하지 않는다.

### 고정 가설·피처·파라미터

검증연도 `y`의 학습 fold `season < y`에서 투수별 관측 수 `Hn`, 성공 수 `Hs`를
동결한다. 검증행의 공식 입력을 `N=asof_pitcher_n`,
`S=round(N * asof_pitcher_success_rate)`로 두고 다음 한 개의 확률 anchor만 만든다.

`n_cur = max(N - Hn, 0)`

`s_cur = clip(S - Hs, 0, n_cur)`

`prior = Hs / Hn`이며 과거에 없던 투수는 학습 fold 전체 성공률로 fallback한다.
최종 확률은 `q = (s_cur + 50 * prior) / (n_cur + 50)`으로 고정한다.

- smoothing `alpha=50`은 2019→2020 standalone 비교에서 고른 값으로 동결한다.
- pitcher success anchor 하나만 허용한다. batter, reverse, middle, ball/strike,
  pitchmix 확장은 R16 결과 전에 추가하지 않는다.
- history map은 전체 과거 fold로 계산한다. 표본 screen에서도 history를
  subsample하지 않고 검증행만 표본화할 수 있다.
- 추론은 행 자체의 공식 `asof`와 동결 map만 사용한다. 테스트 행 집계·정렬·앞
  행 예측 결과를 사용하지 않는다.
- `N < Hn`, 결측률, unseen flag, clip 발생률을 artifact에 기록한다.

### R16 검증 게이트

1. 고정 `0.95 * s200 + 0.05 * q`가 2021·2022 전체 OOF에서 모두 개선되어야 한다.
2. 2021 OOF에서만 선택한 0.05 simplex 가중치를 그대로 2022로 이전했을 때도
   s200보다 좋아야 한다.
3. 공동 2021·2022 0.05 simplex에서 anchor 가중치가 0.05 이상이고 두 시즌 모두
   비악화, 평균 Brier가 최소 `0.000005` 개선되어야 한다.
4. row-ID 정렬, fold-history-only fit, unseen fallback, `N < Hn` 방어, 단일행·순서
   변경·중복행 독립성 테스트를 통과해야 한다.
5. R16 통과만으로 2024를 사용하지 않는다. Direct-Brier 3모델과 조건부
   middle/reverse 확장까지 OOF 연구를 마친 뒤 최종 OOF 승자 한 개만 2024를
   한 번 평가한다.

### R16 결과 — 화면 OOF 반려, 2024 미사용

전체 과거 fold에서 `Hn/Hs`를 만들고 검증행만 25,000행 표본화해 고정
`alpha=50` anchor를 재현했다. `N < Hn`, fractional `N`, 양의 `N`에서 rate
결측, success clip은 두 시즌 모두 0건이었다.

| 화면 게이트 | 2021 ΔBrier | 2022 ΔBrier | 판단 |
| --- | ---: | ---: | --- |
| 고정 `0.95*s200 + 0.05*q` | -0.000050755702 | -0.000005716483 | 통과 |
| 2021 선택 scalar `w=0.25` 이전 | -0.000135690268 | +0.000128467488 | 반려 |
| 공동 5성분 simplex (`q=0.15`) | -0.000160914546 | +0.000037336777 | 반려 |

고정 5%의 작은 안정 이득은 확인했지만, 2021에서 선택한 anchor 강도가 2022로
이전되지 않았고 공동 평균 최적점도 2022를 악화했다. 사전 등록한 화면 승격
조건을 만족하지 못했으므로 전체 OOF·2024·패키지 평가는 실행하지 않는다.
R16에 종속된 middle/reverse 현재 시즌 확장도 실행하지 않는다. 산출물과 게이트는
`artifacts/current_season_anchor/`에 보존한다.

## R17 — Direct-Brier tree objective (사전 등록)

현재 HGB·LightGBM·CatBoost 분류기는 모두 log-loss를 학습하고 최종 평가는
Brier로 선택한다. R17은 피처·행·전처리·모델 용량을 고정하고 학습 목적함수만
제곱오차로 바꿔, metric-aligned regularization과 기존 s200 대비 오차 다양성을
검증한다.

### 고정 피처·모델

- 세 모델 모두 `entity_hand_compact_s200` 피처를 사용한다.
- 각 fold에서 동일 행·동일 전처리의 classifier를 paired control로 함께 학습한다.
- HGB regressor: `squared_error`, `max_iter=300`, learning rate `0.03`, leaf 31,
  min leaf 200, L2 10, `max_bins=64`, seed 42.
- LightGBM regressor: `regression_l2`, estimator 600, learning rate `0.03`,
  leaves 31, min child 500, lambda 20, colsample 0.8, seed 42.
- CatBoost regressor: `RMSE`, iteration 600, depth 8, learning rate `0.05`,
  L2 leaf reg 20, seed 42.
- CatBoost도 이번에는 현재 ordinal 전처리를 유지한다. native categorical 변경을
  동시에 적용하지 않는다.
- raw regression 출력과 `[0,1]` clip 후 Brier, min/max, 양쪽 clip 건수·비율을
  모두 기록한다. 비유한 출력은 즉시 실패한다.

### R17 검증 게이트

1. 화면은 학습 100,000행·검증 25,000행으로 하되 세 모델의 classifier와
   regressor가 정확히 같은 행을 사용한다. 2021·2022 이외 연도는 CLI에서 거부한다.
2. regressor가 paired classifier보다 두 시즌 모두 좋거나, s200 공동 0.05 simplex가
   후보 가중치 0.05 이상으로 두 시즌 모두 좋아질 때만 해당 모델을 전체 OOF로
   승격한다.
3. 전체 OOF는 후보 가중치 0.05 이상, s200 대비 두 시즌 비악화, 평균 Brier
   `0.000005` 이상 개선을 요구한다.
4. 세 모델을 모두 화면 평가하고, 통과 모델만 전체 OOF로 올린다. 전체 OOF 승자가
   여러 개면 한 번의 공동 0.05 simplex로 최종 하나의 블렌드만 고정한다.
5. 전체 OOF 통과 전에는 runtime·패키지 코드를 변경하지 않는다. R17 최종 OOF
   승자 한 개만 2024를 한 번 평가한다.

### R17 화면 결과 — LightGBM·CatBoost 전체 OOF 승격

동일한 100,000행 학습·25,000행 검증과 `entity_hand_compact_s200` 76개 피처에서
각 classifier/regressor pair를 비교했다. 회귀 출력은 세 모델·두 시즌 모두
`[0,1]` 안에 있어 clip 발생이 0건이었다.

| 모델 | regressor-classifier 2021 | regressor-classifier 2022 | s200 screen gate | 판단 |
| --- | ---: | ---: | --- | --- |
| HGB | +0.000126522735 | -0.000167462699 | 2022 악화 | 반려 |
| LightGBM | +0.000177836547 | +0.000355301851 | 두 시즌 개선, weight 0.10 | 전체 OOF |
| CatBoost | -0.000473559804 | -0.000881262376 | 2022 악화 | paired 조건으로 전체 OOF |

LightGBM 회귀는 단독 objective 비교에서는 불리했지만 s200 공동 simplex에서
2021 `-0.000057676526`, 2022 `-0.000014782159`로 두 시즌 모두 개선했다.
CatBoost 회귀는 s200 화면 simplex가 2022에서 `+0.000011460876` 악화했지만,
사전 등록한 paired classifier 대비 두 시즌 동시 개선 조건을 통과했다. 따라서
LightGBM과 CatBoost만 전체 2021·2022 OOF로 올리고 HGB는 더 사용하지 않는다.

### R17 전체 OOF 결과 — 두 후보 반려, 2024 미사용

| 후보 | paired Δ 2021 | paired Δ 2022 | s200 후보 weight | s200 Δ 2021 | s200 Δ 2022 | 판단 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Direct-Brier LightGBM | +0.000182108803 | +0.000065549264 | 0.00 | 0.000000000000 | 0.000000000000 | 반려 |
| Direct-Brier CatBoost | -0.000284901548 | -0.000127024125 | 0.05 | +0.000005579307 | -0.000008196949 | 반려 |

LightGBM은 화면 블렌드 다양성이 전체 OOF에서 재현되지 않아 simplex 가중치가
0이 되었다. CatBoost는 classifier 대비 제곱오차 목적함수가 두 시즌 모두 더
좋았지만, 현재 s200과 결합하면 2021을 악화했고 평균 개선도
`0.000001308821`로 최소 기준 `0.000005`에 못 미쳤다. 네 회귀 출력 모두
clip 발생은 0건이었다.

전체 OOF를 통과한 후보가 없으므로 두 Direct-Brier 모델의 공동 grid, 2024,
runtime·패키지 변경, Dacon 제출은 실행하지 않는다. R16 실패로 조건부 취소한
middle/reverse 확장도 다시 열지 않는다. 현재 실측 기준선은 계속
`submit_s200blend.zip`의 833.5911856335다.

## R18–R21 — 병렬 피처 고도화 연구 (사전 등록)

R16에서 현재 시즌 투수 anchor의 고정 5% 결합은 2021·2022 화면 OOF를 모두
개선했지만 전역 가중치 이전은 실패했다. R17에서는 손실함수만 Brier에 맞춰도
s200 전체 OOF를 넘지 못했다. 따라서 모델·목적함수 탐색을 반복하지 않고,
시간 안전한 입력 표현 네 축을 같은 행·용량에서 병렬 비교한다.

### 공통 s200 OOF 진단 — 승격 근거가 아닌 주제 배치용

정확한 s200 네 성분의 2021·2022 전체 OOF만 재구성했다. Brier는 각각
`0.245451761929`, `0.243357902339`로 동결 명세와 일치했다. 두 시즌 모두
상대적으로 오차가 큰 대규모 구간은 이력 201+ 투수·타자, 무주자, 초반 이닝,
일부 2스트라이크 count였다. 그러나 calibration gap 부호는 여러 구간에서
시즌별로 뒤집혔다. 따라서 이 진단으로 구간 보정값을 만들지 않고, 아래 피처
가설의 우선순위와 사후 해석에만 사용한다. 2023·2024는 진단하지 않는다.

### 고정 피처 가설

1. **R18 현재 시즌 분해**: 이전 시즌까지의 투수·타자 `Hn/Hs`를 fold에서
   고정하고 공식 누적 `asof N/S`에서 현재 시즌 `N/S`를 복원한다. alpha 50의
   posterior, 장기 이력 대비 gap, 양쪽 confidence, seen/cold를 만든다.
   `pitcher_only`, `batter_only`, `both`를 별도 블록으로 평가한다. 학습행도 각
   시즌보다 이전 시즌만 이용해 변환한다.
2. **R19 asof 신뢰도·프로필**: fold 중앙값 prior와 smoothing 100을 고정해
   success/reverse/middle/ball/strike의 posterior·불확실성을 만든다. 최근
   1/3/5경기 차이는 누적 표본 confidence로만 gate하며 가짜 pitch 표본 수를
   만들지 않는다. pitchmix는 smoothing 100의 Dirichlet posterior·entropy·
   concentration으로 표현한다. `outcome`, `recent`, `pitchmix`, `all`을 평가한다.
3. **R20 투수 스타일**: target·선수 ID 없이 5개 제구 프로필과 3개 pitchmix
   비율을 fold-local median/standardization 후 고정 K=8 KMeans(seed 42)로
   군집화한다. style ID·거리·margin·confidence와 style×hand/count만 추가한다.
4. **R21 경기 상황 구조**: 현재 행만으로 투수팀 관점 승리 기대확률,
   base×out, 득점권·force chain, count pressure/full count, late-close 및
   `count/risp/late-close × log1p(LI)`를 고정 계산한다. label·행 집계는 없다.

### 모델·검증 게이트

- 모든 블록은 `entity_hand_compact_s200`에 하나씩만 더하고 HGB·LightGBM·
  CatBoost를 모두 평가한다. HGB는 기존 ordinal+64 bins, LightGBM·CatBoost는
  학습 fold vocabulary만 사용하는 native low-cardinality 경로와 기존 용량을
  사용한다. 같은 경로의 무피처 control을 같은 행에 함께 적합한다.
- 화면은 각 연도 과거 이력 전체로 피처 fitter를 고정하고 모델 학습 100,000행,
  검증 25,000행을 seed=연도로 고정한다. 2021·2022 이외 연도는 CLI에서
  거부한다.
- 같은 모델 control보다 두 시즌 모두 좋아지거나, s200 공동 0.05 simplex에서
  후보 weight 0.05 이상·두 시즌 모두 개선할 때만 해당 feature×model 후보를
  전체 OOF로 올린다.
- 전체 OOF는 후보 weight 0.05 이상, 두 시즌 비악화(수치 허용오차 `1e-15`), 평균 Brier 최소
  `0.000005` 개선을 모두 요구한다. 통과 후보만 한 번의 공동 0.05 simplex로
  결합한다.
- 최종 OOF 승자 한 개만 2024를 한 번 평가한다. 그 전에는 runtime·패키지·
  제출 ZIP을 변경하지 않는다. 모든 반려 수치와 사유는 artifact와 이 로그에
  보존한다.

산출물은 `artifacts/s200_oof_diagnostics/`와
`artifacts/parallel_features/`에 분리한다.

### R18–R21 표본 OOF 결과 — 16개 전체 OOF 승격, 2024 미사용

각 연도에서 과거 이력 전체로 feature fitter를 고정하고, 동일한 100,000행 학습·
25,000행 검증으로 HGB·LightGBM·CatBoost의 9개 feature block을 모두 비교했다.
표본 s200 reference Brier는 2021 `0.245375710820`, 2022
`0.243138648558`이다. 아래 `paired Δ`는 같은 행·용량의 무피처 control 대비,
`s200 Δ`는 후보를 포함한 0.05 simplex 대비이며 음수가 개선이다.

| 모델 | 승격 | 반려 판정 | 전체 OOF 승격 후보 |
| --- | ---: | ---: | --- |
| HGB | 3 | 15 | R18 pitcher, R18 both, R20 style |
| LightGBM | 8 | 10 | R18 pitcher/batter/both, R19 outcome/recent/pitchmix/all, R20 style |
| CatBoost | 5 | 13 | R18 pitcher/batter/both, R19 recent, R21 context |
| 합계 | **16** | **38** | — |

| 모델 | 후보 | 승격 경로 | 2021 대표 Δ | 2022 대표 Δ | 후보 weight |
| --- | --- | --- | ---: | ---: | ---: |
| HGB | R18 pitcher | paired | -0.000184183692 | -0.000262464025 | — |
| HGB | R18 both | paired | -0.000296559983 | -0.000210480892 | — |
| HGB | R20 style | paired | -0.000052766811 | -0.000119825921 | — |
| LightGBM | R18 pitcher | paired | -0.000091227631 | -0.000229249716 | — |
| LightGBM | R18 batter | s200 | -0.000095641916 | -0.000012384689 | 0.15 |
| LightGBM | R18 both | paired | -0.000137720651 | -0.000232842080 | — |
| LightGBM | R19 outcome | paired | -0.000128828668 | -0.000064226171 | — |
| LightGBM | R19 recent | s200 | -0.000127211366 | -0.000009969846 | 0.20 |
| LightGBM | R19 pitchmix | s200 | -0.000095009077 | -0.000024219319 | 0.15 |
| LightGBM | R19 all | s200 | -0.000076050856 | -0.000022299872 | 0.15 |
| LightGBM | R20 style | s200 | -0.000024155539 | -0.000020886835 | 0.05 |
| CatBoost | R18 pitcher | s200 | -0.000082819674 | -0.000034096554 | 0.15 |
| CatBoost | R18 batter | s200 | -0.000034160677 | -0.000004836816 | 0.05 |
| CatBoost | R18 both | s200 | -0.000073105463 | -0.000049383562 | 0.15 |
| CatBoost | R19 recent | paired | -0.000006125585 | -0.000188446710 | — |
| CatBoost | R21 context | paired | -0.000072957799 | -0.000595469812 | — |

반려 판정은 주로 두 가지였다. paired 후보가 한 시즌만 개선하거나 두 시즌 모두
악화했고, 동시에 s200 simplex도 2022를 악화한 경우가 대부분이었다. HGB의 완전
반려 후보는 R18 batter, R19 outcome/recent/pitchmix/all, R21 context였고,
LightGBM은 R21 context 하나였다. CatBoost는 R19 outcome/all의 시즌 방향이
뒤집혔고, R19 pitchmix는 paired가 두 시즌 모두 악화하면서 simplex weight가
0.00이었으며, R20 style도 paired 양 시즌 악화와 s200 2022 악화로 반려됐다.

대표적으로 LightGBM R21 context의 paired Δ는 2021 `+0.002466578912`,
2022 `+0.002899181360`이고 s200 2022도 `+0.000011851573`이었다. HGB 반려군은
s200 2022 Δ가 `+0.000028305180`~`+0.000080855239`로 방향이 불안정했다.
CatBoost R19 pitchmix의 paired Δ도 각각 `+0.000508549866`,
`+0.000494897889`였다. 따라서 이 반려 결과는 전체 OOF로 올리지 않는다.

근거 산출물은 `artifacts/parallel_features/screen_summary.json`,
`screen_gates/`, 세 `oof_screen_metrics_*.csv` 및 정렬된 NPZ다. 이 단계에서는
2023·2024를 읽거나 평가하지 않았고, runtime·패키지·제출 ZIP도 변경하지 않았다.
위 16개는 표본 게이트 통과일 뿐이며 전체 OOF 결과나 최종 승격을 뜻하지 않는다.

#### HGB 전체 OOF 결과 — R18 두 후보 통과, R20 반려

표본 paired 조건으로 승격한 HGB 세 후보를 2021·2022 전체 행에서 다시
평가했다. `paired Δ`는 동일 행·동일 용량의 HGB control 대비, `s200 Δ`는
후보를 포함한 전체 OOF 0.05 simplex 대비이며 음수가 개선이다.

| 후보 | paired Δ 2021 | paired Δ 2022 | s200 weight | s200 Δ 2021 | s200 Δ 2022 | 평균 Δ | 판단 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R18 pitcher HGB | -0.000362535296 | -0.000204962109 | 0.75 | -0.000237714463 | -0.000179700816 | -0.000208707639 | 통과 |
| R18 both HGB | -0.000445732630 | -0.000234211251 | 0.80 | -0.000305936933 | -0.000217329514 | -0.000261633224 | 통과 |
| R20 pitcher style HGB | +0.000055179942 | -0.000006665281 | 0.15 | +0.000000277789 | -0.000003944601 | -0.000001833406 | 반려 |

R18 pitcher와 R18 both는 후보 weight 0.05 이상, 두 시즌 비악화, 평균 Brier
`0.000005` 이상 개선 조건을 모두 만족했다. 그중 R18 both가 paired 개선과
s200 결합 평균 개선 모두 가장 커 현재 완료된 HGB 전체 OOF의 선두다.

R20 pitcher style은 표본의 양 시즌 paired 이득이 전체 OOF에서 재현되지 않았다.
2021 paired Brier가 악화했고, s200 결합도 2021에서 아주 작게 악화했으며 평균
개선 `0.000001833406`도 최소 기준에 못 미쳐 반려한다.

여기까지는 HGB 전체 OOF만 완료된 중간 결과다. 승격된 LightGBM·CatBoost
후보들의 전체 OOF와, 모든 통과 후보를 대상으로 한 최종 공동 gate는 아직
완료하지 않았다. 따라서 R18 both를 최종 모델로 확정하지 않으며 2023·2024,
runtime·패키지·제출 ZIP은 사용하거나 변경하지 않았다. 근거 산출물은
`artifacts/parallel_features/full_metrics_hgb.csv`, `full_predictions/`,
`full_gates/`, `full_summary.json`에 보존한다.

#### LightGBM 전체 OOF 결과 — R18 both 한 후보 통과

표본 게이트를 통과한 LightGBM 여덟 후보를 별도 컨테이너에서 후보·연도별로
분리해 2021·2022 전체 행에서 평가했다. 동일 행·동일 용량의 LightGBM control
Brier는 2021 `0.246128090332`, 2022 `0.243371499519`다. `paired Δ`는 이
control 대비, `s200 Δ`는 후보를 포함한 전체 OOF 0.05 simplex 대비이며
음수가 개선이다.

| 후보 | paired Δ 2021 | paired Δ 2022 | s200 weight | s200 Δ 2021 | s200 Δ 2022 | 평균 Δ | 판단 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| R18 pitcher LightGBM | -0.000338605107 | -0.000108525494 | 0.35 | +0.000021384710 | -0.000124513435 | -0.000051564363 | 반려 |
| R18 batter LightGBM | -0.000209388401 | -0.000045928590 | 0.20 | +0.000025975510 | -0.000056529833 | -0.000015277161 | 반려 |
| R18 both LightGBM | -0.000489502783 | -0.000120954470 | 0.45 | -0.000022235105 | -0.000158331954 | -0.000090283529 | 통과 |
| R19 outcome LightGBM | +0.000032703460 | +0.000013898471 | 0.00 | 0.000000000000 | 0.000000000000 | 0.000000000000 | 반려 |
| R19 recent LightGBM | -0.000105224631 | +0.000075736682 | 0.05 | +0.000011716714 | -0.000012808039 | -0.000000545663 | 반려 |
| R19 pitchmix LightGBM | -0.000044832840 | -0.000025181488 | 0.05 | +0.000012881943 | -0.000016631090 | -0.000001874574 | 반려 |
| R19 all LightGBM | -0.000054525456 | +0.000051564601 | 0.05 | +0.000012625984 | -0.000014564855 | -0.000000969435 | 반려 |
| R20 pitcher style LightGBM | +0.000240654304 | +0.000058294650 | 0.10 | +0.000027991302 | -0.000037916469 | -0.000004962584 | 반려 |

R18 both만 후보 weight 0.05 이상, s200 대비 두 시즌 비악화, 평균 Brier
`0.000005` 이상 개선 조건을 모두 만족했다. R18 pitcher와 batter는 단독
paired 결과가 두 시즌 모두 좋았지만 s200 결합 시 2021이 악화해 반려했다.
R19 pitchmix도 paired는 두 시즌 모두 개선했으나 s200 2021이 악화했고 평균
개선이 최소 기준보다 작았다. R19 outcome/recent/all과 R20 style은 paired
시즌 방향이 재현되지 않았고, 모두 s200 2021 악화 또는 0 가중치 조건에 걸렸다.

따라서 LightGBM 전체 OOF는 8개 중 R18 both 1개 통과, 7개 반려다. 다만
R18 both LightGBM의 s200 평균 개선 `0.000090283529`는 현재 HGB 선두인
R18 both HGB의 `0.000261633224`보다 작아 HGB 선두가 유지된다. CatBoost
전체 OOF와 모델 간 최종 공동 gate는 아직 완료하지 않았으므로 최종 후보는
확정하지 않는다. 이번 실행의 loader는 2019~2022 OOF 데이터만 읽었고
2023·2024는 읽거나 평가하지 않았다. runtime·패키지·제출 ZIP도 변경하지
않았다. 근거 산출물은 `artifacts/parallel_features/full_metrics_lightgbm.csv`,
`full_predictions/`, `full_gates/`, `full_summary.json`에 보존한다.

#### CatBoost 전체 OOF 결과 — 5개 모두 반려

표본에서 승격한 CatBoost 다섯 후보도 2021·2022 전체 행에서 동일하게
평가했다. 단독 paired Brier가 양 시즌 좋아진 후보도 있었지만, s200과의 결합은
모두 2021을 악화했다.

| 후보 | s200 weight | s200 Δ 2021 | s200 Δ 2022 | 평균 Δ | 판단 |
| --- | ---: | ---: | ---: | ---: | --- |
| R18 pitcher CatBoost | 0.20 | +0.000034549216 | -0.000088608337 | -0.000027029560 | 반려 |
| R18 batter CatBoost | 0.15 | +0.000002277538 | -0.000034833791 | -0.000016278126 | 반려 |
| R18 both CatBoost | 0.25 | +0.000010608969 | -0.000094600119 | -0.000041995575 | 반려 |
| R19 recent CatBoost | 0.10 | +0.000009493717 | -0.000022266560 | -0.000006386421 | 반려 |
| R21 context CatBoost | 0.05 | +0.000015199467 | -0.000017607279 | -0.000001203906 | 반려 |

따라서 CatBoost는 전체 OOF 통과 후보가 없다. 이 결과로 16개 전체 OOF 승격
후보 중 최종 단독 gate 통과는 R18 pitcher HGB, R18 both HGB, R18 both
LightGBM 세 개로 확정됐다. CatBoost 전체 실행은 2019~2022 OOF 구간만
읽었고 2023·2024는 사용하지 않았다.

#### R18–R21 공동 전체 OOF gate — 통과

세 최종 통과 후보와 고정 s200 네 성분을 한 번의 0.05 simplex로 결합했다.
가중치는 OOF 후 고정하며 2024에서 다시 탐색하지 않는다.

| 성분 | 고정 가중치 |
| --- | ---: |
| 기존 entity LightGBM | 0.15 |
| R18 pitcher HGB | 0.20 |
| R18 both HGB | 0.60 |
| R18 both LightGBM | 0.05 |

기존 s200 대비 Brier는 2021 `0.245451761929 → 0.245153436907`
(Δ `-0.000298325022`), 2022 `0.243357902339 → 0.243123202696`
(Δ `-0.000234699643`)이며 평균 Δ는 `-0.000266512333`이다. 새 후보 총
가중치 `0.85`와 두 시즌 비악화·평균 `0.000005` 이상 개선 조건을 모두
통과했다. 이 단일 앙상블만 2024 평가로 승격한다.

#### 단일 2024 평가 및 패키지 — 통과

OOF에서 고정한 위 가중치를 바꾸지 않고, 2019~2023으로 R18 세 성분을 학습해
2024 253,507행을 한 번 평가했다. 기존 s200 LightGBM 2024 prediction은
동결 artifact를 그대로 사용했다.

| 항목 | Brier |
| --- | ---: |
| s200 기준 | 0.247976498048 |
| R18 최종 앙상블 | 0.247782825048 |
| 개선 | -0.000193673000 |

최소 개선 기준 `0.000005`를 통과했으므로 제출 패키지를 만들었다. 메모리
8GiB 환경에서 전체 1,475,092행의 R18 both HGB 최종 fit은 OOM이 났다.
따라서 최종 세 새 성분은 고정 seed 42의 1,200,000행 모델 fit으로 학습하되,
각 샘플 행의 base/R18 과거 통계는 모든 이전 라벨 행으로 계산하고 테스트
encoder도 전체 라벨 행으로 fit했다. 이는 메모리 제약만 해결하며 시간 안전한
통계 범위를 줄이지 않는다.

`artifacts/r18_final/packages/submit_r18final.zip`은 19자 파일명, 3.8MB이며
`data/`와 `open/` 경로 모두 smoke를 통과했다. ZIP에는 고정 가중치, 기존 s200
LightGBM, R18 HGB 두 성분과 R18 LightGBM 한 성분이 포함된다. 실제 Dacon
점수는 아직 미사용이며, 제출 결과가 기존 833.5911856335를 넘을 때만 s200을
교체한다.

## Phase 2 — season-domain generalized R35 student (첫 screen 무효화, split 수정)

R-only hierarchical residual과 pitch-family×failure expected residual이 protected
screen에서 안정적인 개선을 만들지 못했으므로, 작은 blend/threshold 조정 대신
student 표현의 시즌 의존성을 줄이는 구조적 후보를 등록했다. 기존 Phase 2
relation backbone/`RelationPreprocessor`와 검증된 R35 chronological component OOF
cache를 재사용하며, historical season domain head에는 고정 gradient reversal을
적용한다.

- 구현: `baseline/phase2/domain_generalized_r35_student.py`
- 테스트: `baseline/tests/test_phase2_domain_generalized.py`
- 명령: `make phase2-domain-generalized-screen`, 이후 protected gate
  `make phase2-domain-generalized-gate`
- inference 계약: official-main pre-pitch success head만 사용. season environment
  label, R35 soft target, domain head, Trackman 및 validation/test batch 집계는
  training/진단 외에 사용하지 않는다.
- 고정 objective: `0.8 BCE + 0.2 hard Brier + 0.15 R35 distillation Brier +
  0.10 domain loss`, seed `42`; 2021/22/23만 screen, 2024는 confirmation-only.
- 첫 Docker screen은 실행됐지만, season-ordered 100,000행 sample의 마지막 15%를
  tune으로 떼는 구현 버그가 확인됐다. 따라서
  `artifacts/phase2/domain_generalized_r35_student/v1/` 아래 첫 screen artifact와
  `screen_summary.json`은 무효(invalid)이며 gate 근거로 사용할 수 없다. 최신 history
  season과 R35 teacher-covered 행이 optimizer에서 전부 빠졌고, tune에는 early
  stopping/domain probe만 적용됐다.
- 코드는 각 history season 내부 row ID의 process-independent BLAKE2b-64 hash를 쓰는
  season-stratified train/tune split으로 수정했다. 수정 후 screen을 재실행해야 하며,
  이 감사에서는 full OOF·gate·2024 평가를 다시 실행하지 않았다.

## Phase 2 후보 4 — measurement-aware joint latent student (사전등록·screen 전)

R38 audit에서 `success`와 `reverse/middle/ball/strike` indicator가 서로 배타적이지
않고 동일 row에서 2개 이상 동시에 관측되는 중첩 구조를 확인했다(전체 유효
979,531행 중 다중 error-positive 685,313행). 따라서 네 error 확률을 독립적으로
합산하거나 직접 `y-p_r35` residual로 보정하지 않고, 관측값을 noisy measurement로
취급하는 fold-local K=6 Bernoulli mixture를 다음 후보로 등록한다.

- 구현 예정/완료: `baseline/phase2/measurement_aware_joint_latent.py`
- 관측 순서: `success, reverse, middle, ball, strike`; latent state 순서는
  `clean, ball, strike, middle, reverse, mixed`로 고정하고 prototype 기반 canonicalization을
  적용한다. EM profile은 seed `42`, restart `4`, 최대 150회, tolerance `1e-6` 한 개다.
- exact-aligned Trackman row와 R38 ASOF label은 `R` history의 fold cutoff 이전
  training-only measurement로만 사용한다. 결측 mask를 likelihood에 반영하고, mixture
  posterior `q(z|observed)`는 aligned training row의 auxiliary soft target으로만 쓴다.
- student는 기존 R18 relation backbone/`RelationPreprocessor`의 success+latent head다.
  고정 objective는 `0.8 hard BCE + 0.2 hard Brier + 0.15 R35 distillation Brier +
  0.15 latent KL`이다. R35 cache가 없으면 in-sample teacher 없이 hard-only fallback을
  manifest에 기록한다.
- raw student는 진단용으로만 남기고, protected candidate는 R35와 student를 `0.75:0.25`
  로 고정해 R에만 적용한다. F는 reference exact identity로 보존한다. EM log-likelihood,
  convergence/restarts, state mass/entropy/effective states, observation probability,
  overlap/missing-mask, auxiliary coverage, raw/protected R/F·aligned/unaligned scorecard를
  artifact에 기록한다. collapse fold는 `fold_failed`로 표시하고 승격하지 않는다.
- 명령: `make phase2-joint-latent-screen` → 조건을 만족할 때만
  `make phase2-joint-latent-gate`. screen은 실행됐으나 세 fold protected overall/R
  delta가 각각 `+0.00002103/+0.00003713/+0.00012450`,
  `+0.00002349/+0.00004234/+0.00013905`로 모두 악화했다. F는 세 fold exact
  identity였지만 R 악화를 상쇄하지 못해 반려했으며, gate/full OOF/2024 confirmation은
  실행하지 않았다. EM은 세 fold 모두 고정 150회에서 `converged=false`였고,
  state collapse check만 통과했다.

## Phase 2 후보 5 — contextual R35 MoE (screen 반려)

R35 protected reference의 네 chronological component probability가 이미
`artifacts/phase2/r35_logistic_meta/nested_oof/component_oof/`에 존재하고,
2020–2023 cache는 각 연도 cutoff manifest·row ID·target과 일치하며 fixed weights
`(0.10, 0.15, 0.50, 0.25)`로 reference를 max absolute `0`으로 재구성한다.
component pairwise correlation은 높지만 disagreement std가 최소 약 `0.0100`,
R-only simplex oracle headroom은 최소 약 `0.00000356`이어서 사전등록 최소치
`0.005`/`0.000001`을 충족한다. 따라서 global logistic meta를 반복하지 않고,
official-main pre-pitch context로만 작은 bounded softmax gate를 학습하는 후보를
등록한다.

- 구현 완료·screen 전: `baseline/phase2/contextual_r35_moe.py`
- gate fit은 cutoff 이전 R rows의 유효 chronological component cache만 사용한다.
  validation component는 해당 평가연도 이전 cutoff로 fit한 기존 OOF cache를 읽으며,
  cache 부재·manifest 불일치·invalid component는 in-sample 대체 없이 blocker 또는
  exact R35 fallback으로 처리한다.
- 고정 gate는 `softmax(log(w_R35)+0.35*tanh(CΘ))`, objective
  `0.75 Brier + 0.25 BCE + 0.10 delta² + 0.01 Θ²`, seed 42와 단일 Adam profile다.
  C는 official-main pre-pitch context만 사용하고 season/target/Trackman/R38/test
  aggregation은 inference 경로에 없다. OOV/invalid row는 R35로 fallback한다.
- raw contextual mixture와 component diversity/standalone/oracle 진단을 보존하되,
  protected candidate는 R-only `0.75 R35 + 0.25 raw`, F exact identity로 고정한다.
  screen에서 overall/R/F/aligned/unaligned ref/raw/protected scorecard, gate weight,
  entropy/effective experts, fallback coverage, cutoff/provenance/runtime/seed를
  남겼다. protected overall delta는 2021 `-0.0000002694`, 2022
  `+0.0000001194`, 2023 `+0.0000004884`였고 R-only delta는 각각
  `-0.0000003009`, `+0.0000001362`, `+0.0000005455`였다. F는 세 fold
  exact identity였지만 두 fold 악화로 strict protected gate를 통과하지 못해
  반려했다. full OOF·2024 confirmation은 실행하지 않았다.

## Phase 2 잔여 축 — Track A/B 병렬 등록 (screen 전)

다음 두 구조 후보는 동일한 R35 protected reference와 기존 chronological student
cache를 read-only로만 공유하고, 학습 표현과 artifact 경로는 분리한다. 두 후보 모두
2021/2022/2023 cutoff fold만 사용하며 2024는 confirmation-only다.

- Track A: [`PHASE2_STATE_SPACE.md`](../phase2/PHASE2_STATE_SPACE.md)와
  [`baseline/phase2/main_only_chronological_state_space.py`](../../baseline/phase2/main_only_chronological_state_space.py).
  Trackman·failure·external 입력 없이 official-main causal prefix에서 다음
  pre-pitch state delta를 self-supervised ridge로 학습하고, row-local success
  student에 auxiliary feature로 전달한다. artifact는
  `artifacts/phase2/main_only_chronological_state_space/v1/`에 쓴다.
- Track B: [`PHASE2_SELF_SUPERVISED.md`](../phase2/PHASE2_SELF_SUPERVISED.md)와
  [`baseline/phase2/self_supervised_tabular_pretrain.py`](../../baseline/phase2/self_supervised_tabular_pretrain.py).
  masked feature-token denoising으로 official-main 표현을 사전학습한 뒤 hard
  success/R35 distillation student를 fit한다. artifact는
  `artifacts/phase2/self_supervised_tabular_pretrain/v1/`에 쓴다.

둘 다 구현·전용 unit/static 검증만 완료했고 screen/gate/full OOF/2024 confirmation은
아직 실행하지 않았다. 안전한 실행 순서는 `make phase2-parallel-research-build`
1회 후 별도 터미널에서 `make SKIP_BUILD=1 phase2-state-space-screen`과
`make SKIP_BUILD=1 phase2-self-supervised-screen`이며, screen 통과 후보만 해당
protected gate로 진행한다. Track A는 `lg-aimers-baseline`, Track B는
`lg-aimers-torch` tag를 사용하므로 artifact/cache 충돌은 없지만, 선행 build로
동시 Docker tag/build 경쟁을 제거한다.

## Autoresearch 운영체계 (ledger 준비)

Karpathy autoresearch의 fixed harness·mutable candidate·`keep`/`discard`/`crash`
루프를 Dacon 제약에 맞게 적용한 계약을 [`AUTORESEARCH.md`](../../AUTORESEARCH.md)에
추가했다. `baseline/phase2/autoresearch.py`와 curated
`baseline/phase2/autoresearch_registry.json`은 `results.tsv`를 append-only로
초기화·backfill·audit·status 조회한다. R35 champion/R26 rollback, 2021–2023
selection, 2024 confirmation-only, protected gate와 28GB/10분 package 상한을
원장 정책으로 고정했다.

현재 registry는 기존 Phase 2 summary/manifest의 확인 가능한 fold Brier를
`keep`(R35 baseline), `discard`(실행됐지만 gate 근거 없음/악화), `invalid`(sampled
또는 ambiguous/historical bug), `planned`(supervised FT-Transformer feasibility
pending)로 명시한다. 상태는 adapter가 추측하지 않으며, memory/commit이 없는
artifact는 `NA`다. `autoresearch-init`, `autoresearch-backfill`,
`autoresearch-audit`, `autoresearch-status`, `autoresearch-test` Make target을
마련했으며 실제 후보 학습·screen·gate·2024 확인은 아직 실행하지 않았다.
