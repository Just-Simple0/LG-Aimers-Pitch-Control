# 최종 제출 모델 카드

## 식별

- 제출 파일: `artifacts/model_zoo_final/packages/submit_hgbcatlgbhand.zip`
- 실제 리더보드 기준선: **823.7867988131**
- 모델: CatBoost 0.05 + LightGBM 0.30 + compact entity-hand HGB 0.65
- 선택 규칙: 2022 expanding-window OOF의 0.05 simplex 격자로 가중치를
  고정하고, 2024 전체 시즌은 한 번의 holdout 평가로만 사용했다.

## 입력과 피처

공식 `train.csv`의 투구 전 상태, 선수/팀/손 정보와 제공된 `asof_*`
이력만 사용한다. 기본 파생 피처는 count 상태, 같은 손 여부, 점수
절댓값, 이력 결측 수, cold-start 표시, 수축된 성공률, 이력 신뢰도와
최근-전체 이력 차이다.

주력 HGB에는 투수·타자·투수×타자 손·타자×투수 손의 target encoding을
추가한다. 모든 encoding 표는 학습 데이터로 고정되어 있으며, 새 평가
행의 분포·빈도·순서·다른 행을 사용하지 않는다. 희소 조합은 상위 집계
또는 전역 prior로 fallback한다.

## 검증 성적

| 구간 | Brier |
| --- | ---: |
| 2022 OOF — 가중치 선택 | 0.243340276889 |
| 2024 전체 holdout — 고정 블렌드 | **0.247983203580** |
| 2024 CatBoost 단독 | 0.248120158631 |
| 2024 LightGBM 단독 | 0.248126075839 |
| 2024 compact entity-hand HGB 단독 | 0.248035402404 |

2021–2022 OOF의 재블렌드, hand/count CatBoost, PyTorch embedding MLP,
native categorical CatBoost, Trackman 직접 ID 결합, 전역 affine/beta/
isotonic 보정은 기준선 개선 게이트를 통과하지 못해 제출에 포함하지
않았다. 상세 수치는 `../research/RESEARCH_LOG.md`에 있다.

## 규칙·재현성

- 추론은 각 행의 입력과 사전 고정된 모델/통계만 사용한다.
- black-box ZIP 감사에서 단독·혼합·중복·순서 변경의 anchor 예측 차이는
  모두 0이었다. 결과: `artifacts/model_zoo_final/independence_audit.json`.
- ZIP 최상위에는 `model/`, `script.py`, `requirements.txt`가 있다.
- ZIP 파일명은 24자이며 30자 제한을 충족한다.
- 150만 행 반복 입력 벤치마크: 약 129초, 최대 RSS 약 6.55 GiB.
  공식 245,789행/10분/28GiB 조건보다 여유가 있다.

## 재현 명령

```bash
make model-zoo-train
make model-zoo-package
make model-zoo-smoke
make model-zoo-benchmark
make model-zoo-independence
```

## 한계와 운영 원칙

2025의 실제 target base rate는 알 수 없으므로 테스트 전체 분포로 보정하지
않는다. 2021→2022 nested OOF에서는 identity 보정이 선택됐으므로, 현재
제출에도 별도 보정기를 넣지 않았다. 새 후보는 먼저 OOF에서 가설을 고정한
후에만 2024 holdout과 패키지 게이트로 승격 검토한다.
