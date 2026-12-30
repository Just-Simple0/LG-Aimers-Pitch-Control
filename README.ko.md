<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg"><img src="docs/assets/banner-light.svg" width="100%" alt="투구 제구 성공 확률 예측 모델"></picture>

[English](README.md) | **한국어**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square) ![CatBoost](https://img.shields.io/badge/CatBoost-FFCC00?style=flat-square&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

Dacon에서 열린 LG Aimers 9기 온라인 해커톤 출품작입니다. KBO 투구 한 개를 한 행으로 보고, 던지기 전에 알 수 있는 정보만으로 그 공의 "제구 성공" 확률을 예측합니다.

| 개요 | |
|---|---|
| 평가지표 | Brier Skill Score, 0~100,000 (순위만큼 확률 보정이 중요) |
| 모델 | LightGBM + CatBoost 각 5시드, 로지스틱 회귀 스태킹 |
| 피처 | 111개 |
| 최고 리더보드 점수 | **1029.23** (v34), v1의 848.64에서 상승. 수료 기준은 549.51 |

## 점수 변화

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/scores-dark.svg"><img src="docs/assets/scores-light.svg" width="100%" alt="리더보드 점수 848.64(v1)에서 1029.23(v34)"></picture>

실제 리더보드 점수가 오른 버전만 표시했습니다. 이후 20개 이상의 후보는 모두 기각했습니다.

## 파이프라인

```mermaid
flowchart TD
  A["투구 1개, 투구 전 정보만"] --> B["행 단위 파생 피처<br/>카운트, 레버리지, 주기"]
  A --> C["시즌 분해<br/>당해 시즌 폼"]
  T[("Trackman 2019-2024")] --> D["카운트 상태별 리그 lookup"]
  U["팀 x 투수 성공률 lookup"] --> F
  B --> F["111개 피처"]
  C --> F
  D --> F
  F --> G["LightGBM x5 seeds"]
  F --> H["CatBoost x5 seeds"]
  G --> I["로지스틱 회귀 메타러너"]
  H --> I
  I --> P(["제구 성공 확률"])
```

## 배운 점

- **로컬 점수가 올라도 실제 점수는 떨어질 수 있습니다.** 더 엄밀해 보이는 검증으로 바꾼 뒤 세 버전 연속 로컬은 오르고 리더보드는 내렸습니다. 이후에는 재제출로 확인한 것만 채택했습니다.
- **홀드아웃 한 시즌은 대표성이 없습니다.** 2022·2023·2024 롤링 홀드아웃으로 잘못 채택할 뻔한 후보 5개를 걸렀습니다.
- **직접 연결할 수 없는 데이터도 쓸 수 있습니다.** Trackman 기록은 선수 ID가 겹치지 않지만, 볼·스트라이크·아웃 상태별 리그 집계는 누수 규칙을 지키면서 신호를 더했습니다.
- **외부 코드 리뷰가 실제 버그를 잡았습니다.** lookup에 검증 시즌 정보가 섞이는 누수가 그 예입니다.
- **가장 큰 상승은 이식에서 나왔습니다.** 자매 실험의 시즌 분해를 가져와 +72.34.

## 안전장치

- 투구 뒤에야 알 수 있는 정보는 쓰지 않고, 테스트 행은 하나씩 독립적으로 예측합니다.
- 학습 노트북, 추론 노트북, `src/script.py`의 피처 코드가 같은지 AST 비교로 확인합니다.
- 제출 전 스크립트가 메타러너 균형, 예측 분포, 로컬 게이트 두 개를 검사합니다.

## 구성

| 경로 | 내용 |
|---|---|
| `notebooks/` | 학습·추론 노트북 |
| `src/` | 제출에 쓰는 추론 진입점 |
| `docs/` | 데이터 설명, 진단 기록, [상세 작업 노트](docs/PROJECT_NOTES.ko.md) |
| `submissions/` | 버전별 제출 모델 |
| `ARCHIVE/` | 자매 실험 두 개의 연구 기록 |

대회 데이터는 저장소에 없어 학습 재현에는 데이터가 필요합니다. 절차는 [작업 노트](docs/PROJECT_NOTES.ko.md)에 있습니다.
