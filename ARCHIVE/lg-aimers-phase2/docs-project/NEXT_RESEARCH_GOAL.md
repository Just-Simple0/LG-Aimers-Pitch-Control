# 다음 실행 계획 — Phase 2 Breakthrough Program

## 현재 상태

R35 `submit_r35final.zip`이 실제 Dacon에서 **925.5406511304점**을 기록해 R26
(`919.8912804847`)을 넘어섰다. R35는 다중 Trackman 교사(HGB·LightGBM·CatBoost)의
합의 soft label을 Trackman-free LightGBM 학생으로 증류한 제출물이다.

이 결과로 Trackman 정보의 학습 전용 증류가 실전에서도 유효함은 확인됐다. 반면
1200점까지 **274.4593488696점**이 남아 있어, 다음 작업을 단일 피처나 작은
calibration 실험으로 한정하지 않는다. 전체 목표와 제약은 `GOAL.md`, 과거 실험
근거는 `../research/RESEARCH_LOG.md`를 기준으로 한다.

## 실행 순서

### 0. 챔피언 운영

- R35를 현재 champion package로 동결한다.
- R26은 rollback 및 실제 점수 비교 기준으로 보존한다.
- 새 결과는 실제 Dacon 점수, ZIP 경로, 학습 명세, 독립성 감사와 함께 즉시 기록한다.

### 1. 공통 데이터 자산 구축

개별 모델 작업에 앞서 다음을 재현 가능한 공통 산출물로 만든다.

1. `asof_*` 누적 상태·현재 시즌 변화·표본 신뢰도·오류 mode의 row-level provenance
2. main–Trackman exact alignment의 연도별/엔터티별 coverage와 충돌 감사
3. 2019–2024 season shift 및 2025 추론 가능 정보의 데이터 계보

이 단계는 target leakage 검사와 모든 후속 모델의 입력 계약을 겸한다.

### 2. 병렬 돌파구 탐색

아래 축은 서로 다른 실패 원인을 겨냥하므로, 동일한 작은 GBDT 피처 실험으로
통합하지 않는다.

| 축 | 질문 | 우선 산출물 |
| --- | --- | --- |
| 관계 표현 | 투수–타자–팀의 과거 상호작용을 더 잘 표현할 수 있는가 | 시간 안전 graph/embedding + unseen fallback |
| privileged 교사 | Trackman 물리·구종·오류 mode의 정보를 학생에게 안정적으로 옮길 수 있는가 | 교사 신뢰도/합의도 기반 multi-task distillation |
| 모델 다양성 | GBDT와 다른 일반화 오차를 만드는가 | 관계 임베딩·다중 과제·GBDT의 비교 가능한 OOF |
| 구조적 변화 | 장기 이력과 현재 시즌 상태의 비정상성을 분리할 수 있는가 | season-shift audit와 상태별 전문가 |

### 3. 검증 정책

- 개발 선택은 2020→2021, 2021→2022, 2022→2023 forward OOF로 사전 등록한다.
- 2024는 이미 과거 연구에서 사용됐으므로 새 후보 선택에는 사용하지 않는다.
- 전체 평균뿐 아니라 cold-start, established entity, game type, count, season segment의
  Brier와 R35 residual 다양성을 함께 본다.
- 후보가 full OOF·행 독립성·ZIP smoke·runtime을 모두 통과할 때만 challenger가 된다.

### 4. 제출 정책

실제 제출은 R35와 학습 원리가 다른 challenger에만 사용한다. 작은 blend weight,
단일 구간 보정, 이미 반려된 Trackman profile/strategy/residual 가설의 재실행은
제출 슬롯을 사용하지 않는다. 실전 점수가 R35를 넘을 때만 챔피언을 교체한다.

## Phase 2 실행 판정 (2026-08-25)

- Track A 감사는 완료됐다. R38 error pseudo-label은 979,531개(정렬 행의 98.86%)에서
  유효하고 official success와 100% 일치한다. 정확 Trackman alignment는 990,812행
  (67.17%)이며, 외부 데이터는 source·license·익명 ID 연결·2025 시점 안전성 감사 전
  `blocked_pending_source_review`로 유지한다.
- Track B/C의 첫 challenger는 반려됐다. 관계 모델과 세 multi-task profile 모두 2022
  R35 protected blend에서 challenger 최적 가중치가 0.00이었다. full OOF, GPU 3-seed,
  package 단계는 실행하지 않는다.
- R35 forward residual 감사는 `F`가 2021/2022의 과소예측에서 2023의 대규모
  과대예측으로 반전한 구조변화임을 확인했다. 이 현상은 R에 일반화되지 않는다.
  다음 후보는 F residual/conditional calibration을 재시도하지 않고, provenance를
  통과한 독립 정보원 또는 season-invariant representation만 대상으로 한다.
- 외부 identity 감사는 main↔제공 Trackman 상호 안정 연결이 투수 695개(정렬 행
  99.87%)·타자 672개(99.02%)임을 확인했다. supplied Trackman ID가 KBO playerId
  namespace와 기술적으로 이어질 가능성은 확인됐지만, KBO 웹 기록과 Sports-Reference는
  각 이용정책상 모델 학습용 수집/사용 권한이 없어 `rejected`다. 명시적 서면 라이선스
  또는 재사용 가능한 API가 생기기 전에는 외부 모델 축을 열지 않는다.

## Active Track D — 동결 historical player-state foundation

R28의 물리 평균, R32의 현재 물리값 surrogate, R44의 구종 선택 prior와 구별되는 새
축이다. 매 forward fold에서 직전 시즌까지의 Trackman 물리값·구종군의 career/recent
분포와 변화량을 target 없이 PCA state로 압축한다. 이 state는 prior-only exact
main→Trackman mutual mapping으로만 anonymous pitcher/batter ID에 연결한다.

- 현재/평가 연도 Trackman, 현재 투구 Trackman, 외부 레코드, 다른 test row 집계는 금지한다.
- 추론 후보에는 Trackman 파일이 아니라, gate 통과 후 패키지에 동결될 main-ID→state
  lookup만 포함할 수 있다. 미연결 ID는 모두 0/OOV fallback이다.
- 첫 screen은 R35 protected reference와 동일한 2021–2023 전체 forward 행을 사용한다.
  단독 Brier와 protected blend의 3개 fold 비악화·최소 0.10 challenger weight를 모두
  통과한 경우에만 package feasibility와 multi-seed 모델 다양성 평가를 연다.
- 실행: `make phase2-player-state-screen`, 이어서 통과 여부와 무관하게
  `make phase2-player-state-gate`로 결과를 기록한다. 이 gate 전에는 full/package/Dacon을
  실행하지 않는다.

### Track D 결과 — protected gate 반려

동결 player-state 학생의 단독 Brier는 2021 `0.245509863`, 2022 `0.243190119`,
2023 `0.252112596`이었다. R35 protected blend는 candidate weight `0.35`에서 평균
`-0.000030566` 개선을 보였고, 2022 `-0.000014756`, 2023 `-0.000116396`으로
개선했다. 그러나 2021이 `+0.000039453` 악화해 모든 fold 비악화 조건을 충족하지
못했다. repeated slice regression은 없었지만 gate는 `false`다. 따라서 Track D는
full/package/Dacon 제출로 올리지 않으며, 이 embedding의 재가중·2021 조건부 보정도
새 가설 없이 재실행하지 않는다.

## Active Track E — physical matchup memory

Track D는 pitcher/batter를 각각의 동결 상태로만 표현했다. Track E는 provided
Trackman의 과거 direct pitcher–batter encounter를 target 없이 압축해, pair exposure
표본수·최근 pair 노출·pitch-family familiarity와 pitcher style 대비 batter가 과거
경험한 물리 분포의 거리로 확장한다. 이는 raw-ID relation, R28 단독 profile, R34의
정적 양측 contrast와 달리 **실제 prior matchup 노출**을 핵심 신호로 삼는다.

- pair table·individual physical profile·main↔Trackman mapping은 각 evaluation year보다
  이전 시즌까지만 읽는다. 현재/평가시즌 Trackman과 다른 test row는 읽지 않는다.
- runtime 후보는 passing gate 뒤 동결될 main-ID pair lookup만 사용하며, Trackman
  파일·현재 pitch 물리값은 포함하지 않는다. mapping 또는 pair가 없으면 0/OOV fallback이다.
- 실행: `make phase2-matchup-memory-screen`, `make phase2-matchup-memory-gate`.
  3개 forward fold protected gate를 통과하기 전에는 package 및 Dacon 제출을 금지한다.

### Track E 결과 — screen 즉시 반려

matchup-memory 학생의 단독 Brier는 2021 `0.245702381`, 2022 `0.243323361`,
2023 `0.252564622`로 R35 reference보다 세 fold 모두 낮지 않았다. protected gate의
최적 challenger weight는 `0.00`, 평균 개선도 `0.0`이다. validation의 mapped pair
coverage는 70.53/71.85/76.02%였지만, 최소 20개 직접 대결을 가진 seen pair는
17.74/22.58/25.61%에 그쳤다. 따라서 물리 matchup familiarity는 R35와 독립적인
제출-side 신호가 아니며 full/package/Dacon 및 같은 feature의 재가중을 진행하지 않는다.

## Active Track F — chronological Trackman sequence distillation

정적 physical profile과 direct matchup memory가 반려된 뒤, Trackman의 **순서 정보**를
교사에만 사용한다. prior season의 투수·타자 Trackman 시퀀스에서 물리값 드리프트,
구종 전이 행렬, recency를 target-free latent state로 압축한다. 각 teacher year의
current Trackman과 prior state를 넣은 LightGBM 교사는 해당 year보다 이전 main label로만
학습하고, chronological OOF 확률만 학생 soft label로 쓴다. 최종 학생과 validation
prediction은 R18 main pre-pitch input만 사용한다.

- 실행: `make phase2-sequence-distill-screen`, 이어서
  `make phase2-sequence-distill-gate`.
- 평가 Trackman과 다른 test 행을 읽는 경로는 없다. gate 전 full/package/Dacon 제출은
  막는다.

## Active Track G — license-gated TabICL foundation challenger

공식 규칙이 허용하는 공개·비상업 이용 가능 사전학습 가중치만 후보로 삼는다. TabICL은
official historical main rows의 고정된 context만 읽고, query를 batch 실행 단위로 분할해도
다른 validation/test 행을 정보원으로 쓰지 않는다. package는 exact checkpoint binary와
upstream weight license text가 artifact에 동결되어 SHA256으로 기록되기 전까지 금지한다.

- 실행: `make phase2-tabicl-audit`, `make phase2-tabicl-screen`,
  `make phase2-tabicl-gate`.
- `license_audit.json`의 `package_allowed=false`는 정상적인 초기 상태이며, screen 통과와
  라이선스 증빙은 별도 gate다.
