# 작업 노트: LG Aimers 9기 투구 제구 성공 확률 예측

[← README (English)](../README.md) · [README (한국어)](../README.ko.md)

Dacon 대회 저장소의 상세 기록입니다. 각 행은 KBO 투구 1건이며, **투구 직전까지 알 수 있는 정보만으로** 해당 투구가 "제구 성공"일 확률을 예측합니다.

| 항목 | 내용 |
|---|---|
| 평가지표 | Brier Skill Score (0~100,000) |
| 현재 모델 | LightGBM + CatBoost, 로지스틱 회귀 스태킹 (`main`, v34) |
| 실측 최고 점수 | **1029.2329884294** (v34) |
| 피처 | 111개 |
| 기준 문서 | [CLAUDE.md](../CLAUDE.md) (source of truth), [데이터 설명](data_description.md) (컬럼·안티리키지 규칙·제출 제약) |

## 목차

1. [평가지표](#1-평가지표)
2. [현재 모델](#2-현재-모델)
3. [리더보드 점수 변천사](#3-리더보드-점수-변천사)
4. [핵심 교훈](#4-핵심-교훈)
5. [v35 이후 기각 기록](#5-v35-이후-기각-기록)
6. [저장소 통합](#6-저장소-통합)
7. [저장소 구조](#7-저장소-구조)
8. [재현 방법](#8-재현-방법)
9. [실험 워크플로](#9-실험-워크플로)

---

## 1. 평가지표

Brier Skill Score를 0~100,000으로 스케일링합니다.

```
BrierScore     = mean((p_i - y_i) ** 2)
baseline_brier = r * (1 - r)          # r = 평가셋의 평균 control_success
Score          = max(0, 100000 * (1 - BrierScore / baseline_brier))
```

Brier score를 직접 최소화하는 지표라서, 순위(ranking)뿐 아니라 **확률 보정(calibration)** 품질이 점수에 그대로 반영됩니다.

## 2. 현재 모델

> 이 절은 저장소가 **지금 실제로 동작하는 구조**만 요약합니다(`main`, v34 기준). 각 결정의 배경, 기각한 대안, 실험 수치는 [점수 변천사](#3-리더보드-점수-변천사)와 [CLAUDE.md](../CLAUDE.md)에 있습니다.

**LightGBM + CatBoost 앙상블을 로지스틱 회귀 메타러너로 스태킹**하는 2단계 구조입니다.

### 피처 구성 (총 111개)

| 그룹 | 개수 | 도입 버전 | 비고 |
|---|---:|---|---|
| `test.csv` 원본 컬럼(`FEATURES`) | 헤더 기준 고정 | baseline | 투구 전 확인 가능한 원본 값만 |
| 카운트·레버리지 상호작용 등 파생 (`build_features()`) | 38 | v1~v8 누적 | `li`(leverage index) 기반 3개(v8) 포함 |
| Trackman 카운트 상황별 리그 lookup | 12→21 (v21에서 확장) | v3, v21 | 선수·팀 ID가 아닌 **카운트 상태**로만 매칭(안티리키지) |
| Season Decomposition (당해 시즌 폼 분해) | 16 | v14 (자매 프로젝트 이식) | 커리어 누적치 − 과거 시즌 동결값 |
| 팀×투수성공률 상호작용 lookup (`team_pscore_posterior`) | 1 | v34 (현재 최고) | `(batter_team_id, pitcher_success_rate_smooth 5분위)` |

`pitcher_team_id`/`batter_team_id`는 v31부터 범주형으로 선언합니다.

### 추론 파이프라인

```mermaid
flowchart TD
    A["test.csv 1행"] --> B["build_features()<br/>카운트·레버리지·사이클릭 등 38개 파생"]
    B --> C["Trackman count-state lookup 병합<br/>카운트 상태로만 매칭 +21"]
    C --> D["SeasonDecompositionEncoder.transform()<br/>당해 시즌 폼 분해 +16"]
    D --> E["team_pscore lookup 병합 +1"]
    E --> F["최종 111 피처"]
    F --> G["LightGBM x5 seed<br/>predict_proba 평균 → p_lgb"]
    F --> H["CatBoost x5 seed<br/>predict_proba 평균 → p_cb"]
    G --> I["[p_lgb, p_cb]"]
    H --> I
    I --> J["로지스틱 회귀 메타러너<br/>stack_model.predict_proba (추가 보정 없음)"]
    J --> K["row_id 순서로 병합<br/>output/submission.csv"]
```

<details>
<summary><b>단계별 설명 펼치기</b></summary>

1. `model/ensemble.pkl`을 로드합니다. LightGBM 5시드, CatBoost 5시드, 로지스틱 회귀 메타러너(`stack_model`), 피처 목록, `global_mean`, Trackman lookup, Season Decomposition 인코더, team_pscore lookup을 모두 담은 단일 아티팩트입니다. `trackman_history.csv`는 학습 때만 읽고 lookup 결과를 아티팩트에 넣으므로, 추론에는 이 파일이 없어도 됩니다.
2. `test.csv`와 `sample_submission.csv`를 읽습니다.
3. `build_features()`로 행 독립 파생 피처 38개를 계산합니다.
4. 저장된 Trackman lookup을 `(balls_before, strikes_before, outs_before)` 키로 병합합니다(`validate="many_to_one"`으로 중복 키 방지). +21
5. 저장된 `SeasonDecompositionEncoder`로 `.transform()`을 한 번 실행합니다. +16
6. `team_pscore` lookup을 병합합니다. +1. 학습 때와 정확히 같은 111개 피처가 갖춰집니다.
7. LightGBM 5개, CatBoost 5개 시드 모델의 `predict_proba`를 각각 시드 평균합니다(v28, 분산항을 1/M로 줄임).
8. `[p_lgb, p_cb]` 2컬럼을 메타러너(`stack_model`)에 넣고 그 `predict_proba`를 최종 확률로 씁니다. 추가 isotonic 보정은 없습니다(v10에서 raw 출력이 보정 후보다 좋았던 결과, PR #12).
9. `sample_submission`의 `row_id` 순서로 병합해 `output/submission.csv`를 씁니다. 매칭되지 않는 행은 placeholder 값을 유지합니다.

</details>

### 누수 방지: Trackman 기록을 쓰는 방법

- `trackman_history.csv`의 `pitcher_trackman_id`/`batter_trackman_id`는 `train.csv`/`test.csv`의 `pitcher_id`/`batter_id`와 **겹치는 값이 0건**입니다(직접 확인).
- 팀 코드(`pitcher_team`, 26종)도 `pitcher_team_id`(13종)와 신뢰성 있게 대응시킬 수 없어, **선수·팀 단위로는 결합할 수 없습니다.**
- 대신 두 데이터셋에 공통이고 투구 직전에 알 수 있는 카운트 상황 키(`balls_before`, `strikes_before`, `outs_before`)로 리그 전체를 집계한 정적 lookup만 씁니다.
- lookup은 **검증용**(`TK_LOOKUP_VAL`, 시즌 ≤ 2023)과 **최종 제출용**(`TK_LOOKUP_FULL`, 시즌 ≤ 2024)을 분리해 만듭니다. 처음에는 분리하지 않아 "2024 홀드아웃"에 2024년 Trackman 정보가 섞였고, PR #3 코드 리뷰에서 뒤늦게 발견했습니다.
- Season Decomposition(v14)도 같은 season-split 원칙을 따릅니다.

### 제출 전 안전장치

| 도구 | 검사 내용 |
|---|---|
| `docs/check_pipeline_parity.py` | `notebooks/train.ipynb`, `notebooks/inference.ipynb`, `src/script.py`의 `build_features`, `SeasonDecompositionEncoder`, `apply_team_pscore_*`, `CAT_COLS` 등이 **문자 그대로 같은지** AST로 비교. 피처 엔지니어링이 `Pipeline`으로 묶이지 않은 순수 함수라, `script.py` 반영을 빠뜨리면 추론이 조용히 학습과 어긋납니다 |
| `validate_submission()` | 제출 zip을 만들기 직전 행수·ID 집합·중복·NaN·확률 범위(0~1)·컬럼 구성을 fail-fast로 강제 |
| `docs/pre_submit_guardrail.py` | 메타러너 계수 균형, 245,789행 예측 분포, 로컬 dual-gate(2022/2024 롤링 홀드아웃 + OOF)를 제출 전에 검사 |

## 3. 리더보드 점수 변천사

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/scores-dark.svg"><img src="assets/scores-light.svg" width="100%" alt="리더보드 점수 848.64(v1)에서 1029.23(v34)"></picture>

**실측(Dacon 재제출) 점수만** 잇고, 그중 점수가 오른 지점만 간추렸습니다. 상세 배경·기각한 대안·수치는 `experiment/vN-설명` 브랜치의 PR과 [CLAUDE.md](../CLAUDE.md)에 있습니다.

| 버전 | 점수 | 상승 | 바꾼 것 |
|---|---:|---:|---|
| v1 | 848.64 | | LightGBM + isotonic 보정 |
| v2 | 881.22 | +32.58 | LightGBM + CatBoost 블렌드 |
| v3 | 882.11 | +0.89 | Trackman count-state lookup |
| v4~v6 | 871까지 하락 | | OOF 설계를 잘못 바꿔 3연속 하락, v7에서 원인을 찾고 원복 |
| v8 | 895.44 | +13.33 | leverage index 상호작용 피처 |
| v10 | 904.93 | +9.49 | 로지스틱 회귀 메타러너 스태킹 |
| v14 | 977.27 | **+72.34** | Season Decomposition, 자매 프로젝트에서 실측 확인 후 이식 (역대 최대) |
| v15 | 977.49 | +0.22 | KFold OOF 5→10-fold |
| v21 | 995.78 | +18.29 | Trackman lookup 집계 확장, 롤링 멀티시즌 검증 도입 |
| v28 | 997.78 | +2.00 | LightGBM/CatBoost 5시드 평균 |
| v31 | 1025.13 | +27.35 | team_id 범주형 선언 누락 버그 수정 |
| **v34** | **★ 1029.23** | +4.11 | team×투수성공률 lookup. 현재 최고, v35 이후는 모두 기각 |

## 4. 핵심 교훈

가장 중요한 방법론적 교훈은 **로컬 검증 개선이 실제 Dacon 점수 개선을 보장하지 않는다**는 것이었습니다.

- **로컬 개선 ≠ 실측 개선.** v4~v6에서 "더 엄밀해 보이는" 검증(시즌 expanding-window OOF)으로 바꾸자 로컬 점수는 계속 올랐지만 실측은 3연속 하락했습니다. 이후 모든 후보는 실측 재제출로 확인한 뒤에만 채택합니다.
- **단일 홀드아웃은 대표성이 없습니다.** 2022/2023/2024 롤링 멀티시즌 홀드아웃(v21)을 도입한 뒤에야 잘못 채택할 뻔한 후보 5개를 걸러냈습니다.
- **명목상 못 쓰는 데이터도 비식별 키로는 쓸 수 있습니다.** `trackman_history.csv`는 선수·팀 ID가 전혀 겹치지 않지만, 카운트 상태처럼 두 데이터셋에 공통인 키로 리그 집계 lookup을 만들면 안티리키지 규칙을 지키면서 신호를 끌어낼 수 있었습니다(v3).
- **외부 코드 리뷰가 실제 리크와 버그를 잡았습니다.** v3 도입 때 lookup에 검증 대상 시즌 정보가 섞이는 리크와 CatBoost `best_iteration` off-by-one을 발견해 고쳤습니다. 이후 모든 lookup·집계 피처는 검증용과 제출용을 시즌 기준으로 분리합니다.
- **자매 프로젝트 이식이 최대 성과였습니다.** `LG-Aimers-New`가 실측으로 확인한 Season Decomposition을 이식한 v14가 최대 단일 도약(+72.34)이었습니다.

## 5. v35 이후 기각 기록

- v35 이후 작성 시점의 v49까지 시도한 신규 피처·구조 변경(20개 이상)은 재검증에서 **모두 REJECT**였습니다. `main`은 v34에서 바뀌지 않았고, 이 프로젝트의 실질적 최고점은 v34입니다.
- 상세 근거와 스크립트는 `experiment/v42-v44-missed-axes` 브랜치의 `RESEARCH/missed_axes_slope_and_process_20260831/01_findings.md`에 있습니다. 기각 라운드는 `main`에 머지하지 않고, 해당 브랜치 자체를 감사용 기록으로 남기는 것이 이 저장소의 관례입니다.

> [!WARNING]
> LightGBM의 `colsample_bytree=0.8`은 피처 개수만 바뀌어도 순수 노이즈와 구분되지 않는 점수 변동(2022 arm 기준 ±50~66점)을 냅니다. 단일 피처를 비대칭 구조로 비교할 때는 **컬럼 수가 같은 순수 노이즈 대조군**을 반드시 함께 돌려야 합니다.

## 6. 저장소 통합

2026-09-03에 세 갈래 프로젝트를 조사해, 실측 점수가 가장 높은 이 저장소를 `LG-Aimers-Pitch-Control`로 통합·정리했습니다. 다른 두 프로젝트는 텍스트 연구 기록만 [`ARCHIVE/`](../ARCHIVE)로 옮겼습니다.

| 프로젝트 | 계보 | 실측 점수 |
|---|---|---:|
| **이 저장소** | 같은 v10 계보 | 최고점 유지 |
| `LG-Aimers-New` | 같은 v10 계보에서 갈라져 독립 실행 | 976.51 |
| `LG-Aimers-Phase2` | 별도 feature 계보 (Codex/Autoresearch 기반 구조적 축 탐색) | 925.54 |

## 7. 저장소 구조

```
ARCHIVE/                 자매 프로젝트(LG-Aimers-New, LG-Aimers-Phase2) 텍스트 연구 기록
RESEARCH/                주제별 조사 기록
data/                    대회 원본 데이터 (저장소에는 없음)
docs/
  data_description.md    데이터 컬럼별 설명, 안티리키지 규칙 원문
  check_pipeline_parity.py   노트북/script.py 함수 AST 동일성 검사 (제출 전 게이트)
  pre_submit_guardrail.py    메타러너 계수·예측 분포·dual-gate 제출 전 검사
notebooks/
  train.ipynb            학습 노트북. model/ensemble.pkl 생성 (경로 기준: notebooks/)
  inference.ipynb        추론 노트북. src/script.py의 원본 (경로 기준: notebooks/)
src/
  script.py              제출 zip의 추론 엔트리포인트 (경로 기준: zip 루트)
  requirements.txt       제출 zip의 의존성 목록
submissions/
  baseline_submit.zip    Dacon 제공 베이스라인 참고용 (저장소에는 없음)
  vN_<짧은태그>.zip        버전별 제출 zip (model/ + script.py + requirements.txt), 파일명 30자 제한
model/, output/          재생성 가능한 산출물 (.gitignore 처리)
```

> [!NOTE]
> `notebooks/*.ipynb`와 `src/script.py`는 같은 `build_features()` 로직을 담지만 **경로 접두사가 다릅니다.** 노트북은 `notebooks/` 안에서 실행되어 `../data`, `../model`을 쓰고, `script.py`는 제출 zip 안에서 `model/`과 나란히 있어 `./data`, `./model`을 씁니다. 노트북에서 피처 엔지니어링을 바꾸면 `src/script.py`에도 경로만 맞춰 똑같이 반영해야 합니다.

## 8. 재현 방법

대회 데이터가 `data/`에 있어야 합니다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r src/requirements.txt jupyter nbclient ipykernel
python -m ipykernel install --user --name python3

jupyter nbconvert --to notebook --execute --inplace notebooks/train.ipynb
# -> model/ensemble.pkl 생성 (notebooks/ 안에서 실행되어 "../model" 에 저장됨)

mkdir -p submit_build/model
cp model/ensemble.pkl submit_build/model/
cp src/script.py src/requirements.txt submit_build/
cd submit_build && zip -r ../submissions/vN_짧은태그.zip model script.py requirements.txt
```

## 9. 실험 워크플로

새 실험을 시작할 때마다 다음 순서를 따릅니다.

```bash
git checkout main && git pull
git checkout -b experiment/vN-설명
# ... 학습/검증/노트북 수정 ...
git add -A && git commit -m "..."
git push -u origin experiment/vN-설명
gh pr create --base main --head experiment/vN-설명 --title "..." --body "..."
gh pr merge --merge
```
