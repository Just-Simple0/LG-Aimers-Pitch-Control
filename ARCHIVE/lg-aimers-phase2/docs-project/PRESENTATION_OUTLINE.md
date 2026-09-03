# Phase 3 발표 근거 초안

## 1. 문제와 목표

- 투구 직전 정보로 제구 성공 확률을 예측
- Brier Score 최소화, 현 실측 기준선 833.5911856335 초과 목표
- 행 독립 추론과 재현 가능한 ZIP을 비기능 요구사항으로 고정

## 2. 데이터·규칙

- 공식 train과 2019–2024 Trackman만 사용
- `asof_*`는 허용된 투구 직전 이력
- 평가 행 간 집계·빈도·순서·사후 보정은 금지

## 3. 검증 설계

- 2024 전체 시즌: 주 선택 holdout
- 2021–2022 expanding-window OOF: 가중치·보정 선택 전용
- 2023: 이상 탐지 기록, 독립 탈락 기준으로 사용하지 않음

## 4. 피처 설계

- 상황/손/점수/cold-start의 행 단위 파생
- 수축된 as-of 성공률·신뢰도·최근성
- 시간 안전 투수/타자/손 상호작용 encoding 및 fallback

## 5. 모델군 비교

- HGB: 수치형 이력과 메모리 효율
- LightGBM: 희소 상호작용
- CatBoost: 범주·고차 상호작용
- PyTorch embedding: ID·상황 임베딩, OOF 다양성은 있으나 최종 불합격

## 6. 실측 기준선 — s200 제출

- 이전 구성: CatBoost 0.05 / LightGBM 0.30 / compact entity-hand HGB 0.65
- 이전 2024 Brier 0.247983203580, 실제 점수 823.7867988131
- s200 구성: CatBoost 0.10 / LightGBM 0.45 / compact HGB 0.20 /
  s200 HGB 0.25
- 가중치는 2021–2022 OOF 0.05 simplex 격자로 고정
- 2024 Brier 0.247976498048, 실제 점수 **833.5911856335** (+9.8043868204)

## 7. 제외 실험과 판단

- hand/count CatBoost·PyTorch·native CatBoost: 고정 2024 블렌드 개선 실패
- Trackman 직접 매핑: leave-one-season-out 안정 매핑 0건
- affine/beta/isotonic: 2021→2022 nested OOF에서 identity보다 불리

## 8. 코드 검증·재현

- ZIP 구조 smoke, 150만 행 벤치마크, 28GiB 미만
- 실제 ZIP의 단독/혼합/중복/순서 변경 불변성 감사 통과
- 모델 카드, 실험 로그, 고정 가중치 명세를 함께 제출 근거로 보관
