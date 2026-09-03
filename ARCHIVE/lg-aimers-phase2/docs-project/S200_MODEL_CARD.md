# s200 제출 기준선 모델 카드

## 현재 제출 기준선

- ZIP: `artifacts/model_zoo_s200/packages/submit_s200blend.zip`
- ZIP 파일명: 20자, 대회 30자 제한 충족
- 기준선 ZIP: `artifacts/model_zoo_final/packages/submit_hgbcatlgbhand.zip` (보존)
- 실제 Dacon 점수: **833.5911856335**
- 이전 실측 기준선 대비: **+9.8043868204** (`823.7867988131` → `833.5911856335`)

## 구성과 선택

| 구성요소 | 가중치 |
| --- | ---: |
| CatBoost | 0.10 |
| LightGBM | 0.45 |
| compact entity-hand HGB | 0.20 |
| stronger-smoothing compact entity-hand HGB | 0.25 |

새 HGB의 player/hand target encoding smoothing은 `(200, 200, 600)`이다.
이는 기존 `(100, 100, 300)`보다 희소 entity 조합을 더 강하게 상위 prior로
수축한다. 모든 표는 학습 데이터로 사전 고정되며, 평가 행 간 집계나
분포를 사용하지 않는다.

가중치는 2021·2022 expanding-window OOF 0.05 simplex 격자에서 선택했고,
2024 전체 holdout은 가중치 고정 후 한 번만 사용했다.

| 검증 | Brier |
| --- | ---: |
| 2021 OOF | 0.245451761929 |
| 2022 OOF | 0.243357902339 |
| 2024 기준선 | 0.247983203580 |
| 2024 s200 후보 | **0.247976498048** |

## 규칙·실행 검증

- ZIP 최상위: `model/`, `script.py`, `requirements.txt`
- `data/`와 `open/` 경로 smoke 통과
- black-box 행 독립성: 단독·혼합·중복·순서 변경 모두 확률 차이 0.0
- 최종 ZIP 245,789행: 12.21초, 최대 RSS 1,536,420KiB(약 1.47GiB)
- 요구 패키지: `catboost==1.2.8`, `lightgbm==4.6.0`

## 재현

```bash
make model-zoo-s200-train
make model-zoo-s200-package
make model-zoo-s200-smoke
make model-zoo-s200-independence
```

사용자 제출로 실제 Dacon 점수 **833.5911856335**를 확인했다. 이전 기준선
`submit_hgbcatlgbhand.zip`의 823.7867988131보다 높으므로, 이 ZIP을 현재의
실측 제출 기준선으로 승격한다. 이전 ZIP은 재현·비교용으로 유지한다.
