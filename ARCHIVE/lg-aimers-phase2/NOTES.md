# LG-Aimers-Phase2 (구 GitHub: `Just-Simple0/LG-Aimers-9th`) 아카이브 노트

이 폴더는 통합 전 별도 로컬 저장소였던 `LG-Aimers-Phase2`의 텍스트 기록만 보존한다.
`data/`, `artifacts/`(1.8G), `Study/`(436M), `tmp/`(80M), `.venv/` 등 재생성 가능한
바이너리/대용량 아티팩트는 옮기지 않았다.

## 배경

`LG-Aimers-Phase2`는 Codex/Autoresearch 계약(`AUTORESEARCH.md`, append-only
`results.tsv` 원장) 기반으로 운영된 독자적인 실험 프로그램 — 이 저장소와는
다른 feature 계보를 사용한다. 실측 최고 점수는 **925.5406511304 (R35, 다중
Trackman 교사 합의 증류 사용)** — 이 저장소(Pitch-Control)의 1029.23보다 낮다.

## Phase 2 Breakthrough Program — 감사·기각된 구조적 축

`docs-phase2/`, `docs-research/RESEARCH_LOG.md`에 상세 기록. 트리 모델의 미세
피처/가중치 튜닝을 넘어, 서로 다른 정보원/모델군을 탐색한 대규모 축들이며
대부분 R35 보호 게이트를 통과하지 못해 기각되었다:

- 관계 임베딩(relation factorization), privileged multi-task 학습 — challenger
  weight 0.00으로 기각
- R35 4성분 nested logistic meta-learner — 최적 weight 0.05, 평균 개선
  -0.000001274로 기각 (연도별 계수 방향 불안정)
- month/day-of-week 순환 인코딩, `li × (balls−strikes)` 교호작용 — 각각
  weight 0.00 / 0.10이지만 평균 개선 음수로 기각
- state-space, self-supervised tabular pretraining, contextual MoE, TabICL
  파운데이션 모델, 시퀀스 증류, 선수 상태 동결 표현 등 — `docs-phase2/README.md`
  및 각 `PHASE2_*.md` 참고 (다수가 screen 단계에서 미통과)
- 2023 `F` 경기 유형의 label regime 반전이 잔차 구조 변화의 원인으로 특정됨
  (`PHASE2_R35_REGIME_SAFE_CALIBRATION_AUDIT.md`) — `R` 경기는 안정적 (forward
  Brier 0.248581 → 0.248235 → 0.248080)

이 저장소(Pitch-Control)의 v34 단계에서도 독립적으로 유사한 축들이 다수
문헌 검토로 종결되었다 (`v34_final_day_axis_exhaustion` 메모리 참고, 문헌으로
닫은 축 6종). 두 프로젝트가 서로 다른 계보에서 비슷한 결론(단순 구조 확장으로는
더 이상 유의미한 이득이 없다)에 도달했다는 점은 교차 검증 성격의 정황 증거다.

## 대회 최종 심사 참고 자료

`docs-project/PRESENTATION_OUTLINE.md`, `docs-project/MODEL_CARD.md`,
`docs-project/S200_MODEL_CARD.md`, `docs-project/GOAL.md`는 Dacon 상위 100팀
코드/PPT 심사 대비 발표자료 개요·모델카드 초안으로, 이 저장소의 최종 제출
정리 단계에서 구조를 참고할 수 있다 (단, 점수·모델 세부 내용은 Phase2 기준이므로
Pitch-Control의 실제 파이프라인/점수로 교체 필요).

## 처리

원본 로컬 디렉토리(`Project/LG-Aimers-Phase2`)는 이 아카이브 생성 후 삭제됨.
GitHub 원격 저장소(`Just-Simple0/LG-Aimers-9th`)는 기록 보존을 위해 삭제하지 않고 그대로 둠.
