# LG Aimers 9기 — 투구 제구 성공 확률 예측 AI 온라인 해커톤

Dacon 대회 저장소. 각 행은 KBO 투구 1건이며, 투구 직전까지 알 수 있는 정보만으로
해당 투구가 "제구 성공"일 확률을 예측한다.

- 데이터/규칙 상세: [docs/data_description.md](docs/data_description.md)
- 대회/프로젝트 컨텍스트, 안티리키지 규칙, 제출 포맷 제약: [CLAUDE.md](CLAUDE.md)

## 평가지표

Brier Skill Score, 0~100000로 스케일링:

```
BrierScore     = mean((p_i - y_i) ** 2)
baseline_brier = r * (1 - r)          # r = 평가셋의 평균 control_success
Score          = max(0, 100000 * (1 - BrierScore / baseline_brier))
```

Brier score를 직접 최소화하는 지표이므로 순위(ranking)뿐 아니라 **확률 보정(calibration)**
품질이 점수에 그대로 반영된다.

## 현재 파이프라인 (main)

1. `test.csv` 헤더로 사용 가능한 피처 47개를 고정 (`train.csv`에만 있는 컬럼은 사용 불가)
2. 같은 행 내부 값만으로 23개 파생 피처 생성 — 카운트/레버리지 상호작용, cold-start
   스무딩된 asof 성공률, 매치업 차이, 구종 성향, 주기성 인코딩 등 (`build_features()`,
   학습 노트북과 `script.py`에 동일하게 존재)
3. **LightGBM + CatBoost** 를 각각 학습 후 50:50 블렌드
4. 블렌드 예측에 **5-fold out-of-fold isotonic 회귀**로 확률 보정
5. `model/ensemble.pkl` (LightGBM 모델 + CatBoost 모델 + 블렌드 비율 + 보정기 +
   피처 목록 + global_mean)로 저장 → `src/script.py` + `src/requirements.txt` 와
   함께 제출용 zip으로 패키징 (`submissions/`)

`trackman_history.csv`는 `pitcher_trackman_id`/`batter_trackman_id`가
`train.csv`/`test.csv`의 `pitcher_id`/`batter_id`와 겹치는 값이 0건이라 행 단위로
결합할 수 없어(직접 확인) 사용하지 않았다.

## 실험 이력

각 실험 단계는 `experiment/vN-설명` 브랜치에서 진행하고, PR로 `main`에 merge한다.
로컬 검증은 2024 시즌을 홀드아웃(2019~2023 학습)으로 사용한 Brier Skill Score.

| 버전 | 제출 파일 | 브랜치 | 방법 | 로컬 검증 | Dacon 점수 |
|---|---|---|---|---|---|
| baseline | — | `main` (초기 커밋) | RandomForest, 중앙값 대치 | ~454 | — |
| v1 | [`v1_lgb_isotonic.zip`](submissions/v1_lgb_isotonic.zip) | [`experiment/v1-lightgbm-isotonic`](../../pull/1) | LightGBM + 피처 엔지니어링 + isotonic 보정 | 692.66 → 722.50 | **848.64484** |
| v2 | [`v2_lgb_cat_blend.zip`](submissions/v2_lgb_cat_blend.zip) | [`experiment/v2-lgbm-catboost-blend`](../../pull/2) | LightGBM+CatBoost 50:50 블렌드 + isotonic 보정 | 692.66 / 713.18 / 721.52 → **748.36** | **881.22099** (697/1127위) |

> Dacon 제출 파일명은 30자 제한(`.zip` 포함)이 있어 `vN_<짧은태그>.zip` 형식을 쓴다.

v2에서 얻은 핵심 발견: 단일 2024 홀드아웃 대신 2022/2023/2024 롤링 검증을 돌려보니,
**하이퍼파라미터 튜닝보다 학습 데이터의 최신성(검증 대상 시즌에 가까운 시즌까지 포함)이
점수에 훨씬 큰 영향**을 미쳤다. 2019~2021만으로 학습한 모델은 2023 시즌 검증에서
베이스라인(상수 예측)보다도 낮은 점수를 기록했는데, 이는 시즌 간 제구 성공률의
레벨 시프트(2022: 0.529 → 2023: 0.500) 때문이었다. 그래서 최종 제출 모델은 항상
가용한 전체 시즌(2019~2024)으로 재학습한다.

## 저장소 구조

```
data/                              대회 원본 데이터
docs/
  data_description.md              데이터 컬럼별 설명, 안티리키지 규칙 원문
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
