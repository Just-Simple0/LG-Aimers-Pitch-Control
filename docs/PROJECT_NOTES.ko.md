# LG Aimers 9기 — 투구 제구 성공 확률 예측 AI 온라인 해커톤

Dacon 대회 저장소. 각 행은 KBO 투구 1건이며, 투구 직전까지 알 수 있는 정보만으로
해당 투구가 "제구 성공"일 확률을 예측한다.

- 데이터/규칙 상세: [docs/data_description.md](data_description.md)
- 대회/프로젝트 컨텍스트, 안티리키지 규칙, 제출 포맷 제약: [CLAUDE.md](../CLAUDE.md)

## 평가지표

Brier Skill Score, 0~100000로 스케일링:

```
BrierScore     = mean((p_i - y_i) ** 2)
baseline_brier = r * (1 - r)          # r = 평가셋의 평균 control_success
Score          = max(0, 100000 * (1 - BrierScore / baseline_brier))
```

Brier score를 직접 최소화하는 지표이므로 순위(ranking)뿐 아니라 **확률 보정(calibration)**
품질이 점수에 그대로 반영된다.

## 현재 모델 (main, v34 기준 — 실측 1029.2329884294)

> 이 절은 이 저장소가 **지금 이 순간 실제로 동작하는 구조**만 요약한다. 각
> 결정의 배경/기각된 대안/실험 수치는 이 파일 하단 "리더보드 점수 변천사"와
> [CLAUDE.md](../CLAUDE.md)(source of truth)에 자세히 있다.

**LightGBM + CatBoost 앙상블을 로지스틱 회귀 메타러너로 스태킹**하는 2단계
구조다.

### 피처 구성 (총 111개)

| 그룹 | 개수 | 도입 버전 | 비고 |
|---|---:|---|---|
| `test.csv` 원본 컬럼(`FEATURES`) | 헤더 기준 고정 | baseline | 투구 전 확인 가능한 원본 값만 |
| 카운트/레버리지 상호작용 등 파생 (`build_features()`) | 38 | v1~v8 누적 | `li`(leverage index) 기반 3개(v8) 포함 |
| Trackman 카운트-상황 리그 lookup | 12→21 (v21에서 확장) | v3, v21 | 선수/팀 ID가 아닌 **카운트 상태**로만 매칭(안티리키지) |
| Season Decomposition (당해 시즌 폼 분해) | 16 | v14 (자매 프로젝트 이식) | 커리어 누적치 − 과거 시즌 동결값 |
| 팀×투수성공률 상호작용 lookup (`team_pscore_posterior`) | 1 | v34 (현재 최고) | `(batter_team_id, pitcher_success_rate_smooth 5분위)` |

`pitcher_team_id`/`batter_team_id`는 v31부터 범주형으로 선언한다.

### 추론 파이프라인 — 한 행의 확률이 나오기까지

```mermaid
flowchart TD
    A["test.csv 1행"] --> B["build_features()\n카운트·레버리지·사이클릭 등 38개 파생"]
    B --> C["Trackman count-state lookup 병합\n카운트 상태로만 매칭 +21"]
    C --> D["SeasonDecompositionEncoder.transform()\n당해 시즌 폼 분해 +16"]
    D --> E["team_pscore lookup 병합 +1"]
    E --> F["최종 111 피처"]
    F --> G["LightGBM x5 seed\npredict_proba 평균 -> p_lgb"]
    F --> H["CatBoost x5 seed\npredict_proba 평균 -> p_cb"]
    G --> I["[p_lgb, p_cb]"]
    H --> I
    I --> J["로지스틱 회귀 메타러너\nstack_model.predict_proba (추가 보정 없음)"]
    J --> K["row_id 순서로 병합\noutput/submission.csv"]
```

1. `model/ensemble.pkl`을 로드한다 — LightGBM 5시드 + CatBoost 5시드 + 로지스틱
   회귀 메타러너(`stack_model`) + 피처 목록 + `global_mean` + Trackman lookup +
   Season Decomposition 인코더 + team_pscore lookup을 전부 포함한 단일
   아티팩트다. (`trackman_history.csv`는 학습 시점에만 읽고 lookup 결과를
   아티팩트에 구워 넣으므로, 추론은 이 파일이 없어도 된다.)
2. `test.csv` + `sample_submission.csv`를 읽는다.
3. `build_features()`로 행 독립 파생 피처 38개를 계산한다.
4. 아티팩트에 저장된 Trackman lookup을 `(balls_before, strikes_before,
   outs_before)` 키로 병합한다(`validate="many_to_one"`으로 중복 키 방지) — +21.
5. 아티팩트에 저장된 `SeasonDecompositionEncoder`로 `.transform()` 한 번 — +16.
6. `team_pscore` lookup을 병합 — +1. 학습 시점과 정확히 같은 111개 피처가 갖춰진다.
7. LightGBM 5개 시드 모델과 CatBoost 5개 시드 모델 각각 `predict_proba`를 구해
   시드 평균을 낸다(v28 — 분산항을 1/M로 줄인다).
8. `[p_lgb, p_cb]` 2컬럼을 로지스틱 회귀 메타러너(`stack_model`)에 넣어
   `predict_proba`를 최종 확률로 그대로 쓴다 — 추가 isotonic 보정은 없다(v10에서
   raw 출력이 보정 후 출력보다 더 좋았던 실험 결과, PR #12 참고).
9. `sample_submission`의 `row_id` 순서로 병합해 `output/submission.csv`를 쓴다
   (매칭 안 되는 행은 placeholder 값 유지).

### 제출 전 안전장치

- `docs/check_pipeline_parity.py` — `notebooks/train.ipynb`,
  `notebooks/inference.ipynb`, `src/script.py` 세 곳에 `build_features`,
  `SeasonDecompositionEncoder`, `apply_team_pscore_*`, `CAT_COLS` 등이
  **문자 그대로 동일하게** 존재하는지 AST 비교로 자동 검사한다 (피처
  엔지니어링은 `Pipeline`으로 묶이지 않은 순수 Python 함수라, 노트북에서
  바꾸고 `script.py` 반영을 빠뜨리면 추론이 조용히 학습과 어긋난다).
- `validate_submission()` — 제출 zip을 만들기 직전 행수/ID 집합/중복/NaN/
  확률범위(0~1)/컬럼 구성을 fail-fast로 강제한다.
- `docs/pre_submit_guardrail.py` — 메타러너 계수 균형, 245,789행 예측 분포,
  로컬 dual-gate(2022/2024 롤링 홀드아웃 + OOF) 3종을 실제 제출 전에 검사한다.

`trackman_history.csv`의 `pitcher_trackman_id`/`batter_trackman_id`는
`train.csv`/`test.csv`의 `pitcher_id`/`batter_id`와 겹치는 값이 0건이고(직접 확인),
팀 코드(`pitcher_team`, 26종)도 `pitcher_team_id`(13종)와 신뢰성 있게 대응시킬 수
없어 **선수/팀 단위로는 결합할 수 없다.** 대신 두 데이터셋에 공통으로 존재하는,
투구 직전에 이미 알 수 있는 카운트 상황 키(`balls_before`, `strikes_before`,
`outs_before`)로 리그 전체를 집계한 정적 lookup만 쓴다. lookup은 **검증용
(`TK_LOOKUP_VAL`, 시즌 ≤ 2023)과 최종 제출용(`TK_LOOKUP_FULL`, 시즌 ≤ 2024)을
분리**해서 만든다 — 처음에는 이 분리 없이 만들어 "2024 홀드아웃"에 2024년 자체
Trackman 정보가 섞이는 리크를 PR #3 코드 리뷰에서 뒤늦게 발견했다(아래 "리더보드
점수 변천사"의 핵심 교훈 참고). Season Decomposition(v14)도 동일한 season-split
원칙을 따른다.

v35 이후(이 파일 커밋 시점 기준 v49까지) 시도한 신규 피처/구조 변경은
모두 재검증 결과 REJECT였다 — `main`은 v34에서 변경되지 않았다. 상세 근거와
스크립트는 `experiment/v42-v44-missed-axes` 브랜치의
`RESEARCH/missed_axes_slope_and_process_20260831/01_findings.md`에 있다
(main에는 머지하지 않는다 — 이 저장소의 관례대로 기각 라운드는 해당
브랜치 자체가 감사용 기록이다). 특히 LGB의 `colsample_bytree=0.8`이 피처
개수 변화만으로도 순수 노이즈와 구분 안 되는 점수 변동(2022 arm 기준
±50~66점)을 낸다는 방법론적 함정을 발견했다 — 앞으로 단일 피처를
비대칭 구조로 비교할 때는 반드시 동일 컬럼 수의 순수 노이즈 대조군을
같이 돌려야 한다.

## 리더보드 점수 변천사

가장 중요한 방법론적 교훈은 **로컬 검증 개선이 실제 Dacon 점수 개선을 보장하지
않는다**는 것이었다 — 그래서 이 표는 로컬 수치가 아니라 **실측(Dacon 재제출)
점수만** 잇는다. v35 이후로는 20개 이상의 후보를 더 시도했지만 전부 재검증에서
기각됐고(축 소진), 이 프로젝트의 실질적 최고점은 여전히 v34다. 각 항목의 상세
배경·기각된 대안·수치는 `experiment/vN-설명` 브랜치의 PR과 [CLAUDE.md](../CLAUDE.md)에
있다 — 이 표는 그 중 **점수가 오른 지점만** 간추린 것이다.

```
848.64 (v1: LightGBM + isotonic 보정)
   │
   ▼ +32.58
881.22 (v2: LightGBM + CatBoost 블렌드)
   │
   ▼ +0.89
882.11 (v3: Trackman count-state lookup)
   │
   ▼ (v4~v6: OOF 설계를 잘못 바꿔 871까지 3연속 하락 → v7에서 원인 규명 후 원복)
   │
   ▼ +13.33
895.44 (v8: leverage index 상호작용 피처)
   │
   ▼ +9.49
904.93 (v10: 로지스틱 회귀 메타러너 스태킹)
   │
   ▼ +72.34 (역대 최대 도약)
977.27 (v14: Season Decomposition — 자매 프로젝트에서 실측 확인 후 이식)
   │
   ▼ +0.22
977.49 (v15: KFold OOF 5→10-fold)
   │
   ▼ +18.29
995.78 (v21: Trackman lookup 집계 확장 + 롤링 멀티시즌 검증 도입)
   │
   ▼ +2.00
997.78 (v28: LightGBM/CatBoost 5시드 평균)
   │
   ▼ +27.35
1025.13 (v31: team_id 범주형 선언 누락 버그 수정)
   │
   ▼ +4.11
★ 1029.23 (v34: team×투수성공률 lookup — 현재 최고, v35 이후 전부 기각) ★
```

**핵심 교훈**

- **로컬 개선 ≠ 실측 개선**: v4~v6에서 "더 엄밀해 보이는" 검증 방식(시즌
  expanding-window OOF)으로 바꾸자 로컬 점수는 계속 올랐지만 실측은 3연속
  하락했다. 이후 모든 후보는 로컬 신호만으로 채택하지 않고 실측 재제출로
  확인한다.
- **단일 홀드아웃은 대표성이 없다**: 2022/2023/2024 롤링 멀티시즌 홀드아웃
  도입(v21) 이후로만 잘못된 채택 후보 5개를 걸러냈다.
- **명목상 못 쓰는 데이터도 비식별 키로는 쓸 수 있다**: `trackman_history.csv`는
  선수/팀 ID가 전혀 겹치지 않지만, 카운트 상태(`balls_before`/`strikes_before`/
  `outs_before`)처럼 두 데이터셋에 공통으로 존재하는 키로 리그 집계 lookup을
  만들면 안티리키지 규칙을 지키면서도 신호를 끌어낼 수 있었다(v3).
- **외부 코드 리뷰가 실제 리크/버그를 잡았다**: v3 도입 과정에서 lookup에
  검증 대상 시즌 정보가 섞이는 리크, CatBoost `best_iteration` off-by-one을
  외부 리뷰로 발견·수정했다 — 이후 모든 lookup/집계 피처는 검증용과 최종
  제출용을 시즌 기준으로 분리해서 만드는 것을 기본값으로 삼는다.
- **자매 프로젝트 이식이 최대 성과**: 같은 계보에서 독립 실행되던 자매
  프로젝트(`LG-Aimers-New`)가 실측으로 확인한 Season Decomposition을 이식한
  v14가 이 프로젝트 역대 최대 단일 도약(+72.34)이었다 — 저장소 통합(아래) 전
  단계에서도 이미 교차 검증의 가치를 보여준 사례다.

### 저장소 통합 (2026-09-03)

같은 v10 계보에서 갈라져 독립 실행되던 자매 프로젝트 `LG-Aimers-New`(실측
976.51)와, 다른 feature 계보로 별도 진행된 `LG-Aimers-Phase2`(실측 925.54,
Codex/Autoresearch 기반 구조적 축 탐색)를 조사한 결과 이 저장소가 최고 실측
점수를 유지하고 있음을 확인했다. 두 프로젝트의 텍스트 연구 기록만
[`ARCHIVE/`](../ARCHIVE)로 옮기고 이 저장소를 `LG-Aimers-Pitch-Control`로 통합·
정리했다.

## 저장소 구조

```
ARCHIVE/                           자매 프로젝트(LG-Aimers-New, LG-Aimers-Phase2) 텍스트 연구기록 (통합 후 참고용)
data/                              대회 원본 데이터
docs/
  data_description.md              데이터 컬럼별 설명, 안티리키지 규칙 원문
  check_pipeline_parity.py         노트북/script.py 함수 AST 동일성 검사 (제출 전 게이트)
  pre_submit_guardrail.py          메타러너 계수·예측 분포·dual-gate 제출 전 검사
notebooks/
  train.ipynb                      학습 노트북 — model/ensemble.pkl 생성 (경로 기준: notebooks/, "../data" 등)
  inference.ipynb                  추론 노트북 — src/script.py의 원본 (경로 기준: notebooks/, "../data" 등)
src/
  script.py                        제출 zip에 들어가는 추론 엔트리포인트 (경로 기준: zip 루트, "./data" 등)
  requirements.txt                 제출 zip에 들어가는 의존성 목록
submissions/
  baseline_submit.zip              Dacon 제공 베이스라인 참고용 예시
  vN_<짧은태그>.zip                 버전별 제출 zip (model/ + script.py + requirements.txt),
                                    파일명 30자 제한 때문에 짧게 (예: v2_lgb_cat_blend.zip)
model/, output/                    재생성 가능한 아티팩트 (.gitignore 처리됨)
```

`notebooks/*.ipynb`와 `src/script.py`는 같은 `build_features()` 로직을 담고 있지만
**경로 접두사가 다르다** — 노트북은 `notebooks/` 안에서 실행되므로 저장소 루트를
`../data`, `../model` 처럼 가리키고, `script.py`는 제출 zip 안에서 `model/`과 나란히
있으므로 `./data`, `./model` 을 쓴다. 노트북에서 피처 엔지니어링을 바꾸면 반드시
`src/script.py`에도 (경로 접두사를 맞춰서) 동일하게 반영해야 한다.

## 재현 방법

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

## 실험 워크플로

새 실험을 시작할 때마다:

```bash
git checkout main && git pull
git checkout -b experiment/vN-설명
# ... 학습/검증/노트북 수정 ...
git add -A && git commit -m "..."
git push -u origin experiment/vN-설명
gh pr create --base main --head experiment/vN-설명 --title "..." --body "..."
gh pr merge --merge
```
