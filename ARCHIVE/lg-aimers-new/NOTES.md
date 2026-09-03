# LG-Aimers-New (구 GitHub: `Just-Simple0/LG-Aimers-Gemini`) 아카이브 노트

이 폴더는 통합 전 별도 로컬 저장소였던 `LG-Aimers-New`의 텍스트 기록만 보존한다.
`data/`, `model/`, `.venv/`, `submissions/`(zip), `catboost_info/` 등 재생성 가능한
바이너리/대용량 아티팩트는 옮기지 않았다 — 전부 이 저장소(Pitch-Control)가 이미
동일한 대회 데이터로 갖고 있다.

## 배경

`LG-Aimers-New`는 Antigravity 에이전트가 이 프로젝트(당시 v10 계보)에서 포크해
독자적으로 실행한 자매 프로젝트였다. 실측 최고 점수는 **976.51 (v14)**.

## 이미 본체로 역포팅된 내용

- **Season Decomposition (v14)**: `SeasonDecompositionEncoder` 및 관련 피처 —
  이 저장소의 `notebooks/train.ipynb` / `src/script.py`에 이미 병합 완료
  (PR #13, 실측 977.2715605709, v10 대비 +72.34). `RESEARCH/` 하위
  `tabular_calibration_methods_20260824_132220/`, `trackman_teacher_ensemble_20260825_004206/`
  디렉토리도 이 저장소에 동일하게 존재 — 중복 보관하지 않았다.

## 역포팅되지 않고 남은 실험 (results.tsv 참고, 실측 미확인)

`results.tsv`에 기록된 v50~v71 구간 실험들(SVD 매치업, Bradley-Terry EB +
5-Fold Stacking 등)은 `LG-Aimers-New`에서만 로컬로 진행되었고 Dacon 실측
제출로 확인된 적이 없다. 이 저장소(Pitch-Control) 쪽에서는 SVD 매치업 계열이
독자적으로 시도되어 기각된 바 있다 (`v15_tier1_antigravity_delegation` 메모리 참고).
Bradley-Terry EB는 이 저장소에서 시도된 적이 없으므로, 향후 다시 축을 여는 경우
참고할 만하다 — 단, 로컬 홀드아웃 점수만으로 축을 확정하지 말 것 (이 저장소의
v28/v34 교훈: 단일 시드/로컬 비교는 노이즈가 커서 실측 확인 없이는 신뢰하기 어렵다).

## 처리

원본 로컬 디렉토리(`Project/LG-Aimers-New`)는 이 아카이브 생성 후 삭제됨.
GitHub 원격 저장소(`Just-Simple0/LG-Aimers-Gemini`)는 기록 보존을 위해 삭제하지 않고 그대로 둠.
