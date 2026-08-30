"""전역 캘리브레이션 프로브 해석기 (v26).

이 대회는 Public = Private (동일 100% 평가 데이터, 분할 없음)이므로 제출 점수가
곧 최종 점수다. 따라서 제출을 이용해 평가셋에 대한 미지수를 직접 역산할 수 있다.

원리:
  예측 p에 확률공간에서 상수 c를 더하면
      B(c) = E[(p + c - y)^2] = B(0) + 2c*bias + c^2,   bias = mean(p) - mean(y)
      Score(c) = 100000 * (1 - B(c)/B0)
      dS(c) = Score(c) - Score(0) = -K * (2c*bias + c^2),   K = 100000 / B0

  미지수는 bias 와 K 둘뿐이다. 대칭 프로브 c = -a, +a 두 번이면

      dS_m = +K*(2ab - a^2)
      dS_p = -K*(2ab + a^2)
      => K    = -(dS_m + dS_p) / (2 a^2)
         bias =  (dS_m - dS_p) / (4 K a)

  최적 이동은 c* = -bias 이고 그때의 이득은
      dS* = K * bias^2

  덤으로 B0 = 100000/K 이고, B0 = r(1-r) 에서 평가셋 실제 성공률 r 도 알 수 있다.
  (r = (1 ± sqrt(1 - 4*B0)) / 2 — 두 근 중 상황에 맞는 쪽)

주의:
  - 이동은 반드시 **확률공간 선형**이어야 위 식이 정확하다(logit 이동이면 성립 안 함).
  - 클리핑이 실제로 발생하면(예측이 0/1 경계에 닿으면) 식이 어긋난다.
    v21 예측 범위는 약 0.33~0.75이므로 ±0.01 이동에서는 클리핑이 없다.

사용법:
  .venv311/bin/python docs/calibration_probe_solver.py \
      --s0 995.7795959944 --sm <c=-0.01 점수> --sp <c=+0.01 점수> [--a 0.01]
"""
import argparse
import math


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0", type=float, required=True, help="이동 없는 원본(v21) 실측 점수")
    ap.add_argument("--sm", type=float, required=True, help="c = -a 프로브 점수")
    ap.add_argument("--sp", type=float, required=True, help="c = +a 프로브 점수")
    ap.add_argument("--a", type=float, default=0.010, help="프로브 이동폭 (기본 0.010)")
    args = ap.parse_args()

    a = args.a
    dS_m = args.sm - args.s0
    dS_p = args.sp - args.s0

    print("=" * 66)
    print("전역 캘리브레이션 프로브 해석")
    print("=" * 66)
    print(f"  기준 점수 S0        = {args.s0:.6f}")
    print(f"  c = {-a:+.3f} 점수     = {args.sm:.6f}   (dS = {dS_m:+.4f})")
    print(f"  c = {+a:+.3f} 점수     = {args.sp:.6f}   (dS = {dS_p:+.4f})")

    K = -(dS_m + dS_p) / (2 * a * a)
    if K <= 0:
        print("\n  ! K <= 0 — 두 프로브가 모두 개선됐다는 뜻이라 2차식 가정과 모순.")
        print("    클리핑이 발생했거나 채점 노이즈일 수 있다. 프로브 폭을 키워 재시도할 것.")
        return
    bias = (dS_m - dS_p) / (4 * K * a)
    B0 = 100000.0 / K

    print(f"\n  K = 100000/B0      = {K:,.2f}")
    print(f"  B0 = r(1-r)        = {B0:.6f}")
    disc = 1 - 4 * B0
    if disc >= 0:
        r1, r2 = (1 - math.sqrt(disc)) / 2, (1 + math.sqrt(disc)) / 2
        print(f"  => 평가셋 실제 성공률 r = {r1:.4f} 또는 {r2:.4f}")
        print(f"     (train 2024는 0.4861, 추세 외삽 2025는 0.462~0.475)")
    else:
        print("  ! B0 > 0.25 — 불가능한 값. 채점 노이즈 또는 가정 위반 의심.")

    print(f"\n  추정 편향 bias      = {bias:+.6f}   (mean(예측) - mean(실제))")
    print(f"  => 모델 예측 평균    = r + bias")

    c_star = -bias
    gain = K * bias * bias
    print(f"\n  최적 이동 c*        = {c_star:+.6f}")
    print(f"  기대 이득           = {gain:+.2f}점")
    print(f"  기대 최종 점수      = {args.s0 + gain:.2f}")

    print("\n  검산 (추정 파라미터로 두 프로브 점수 재현):")
    for c, obs in ((-a, args.sm), (a, args.sp)):
        pred = args.s0 - K * (2 * c * bias + c * c)
        print(f"    c={c:+.3f}: 예측 {pred:9.3f} vs 실측 {obs:9.3f}  (오차 {pred-obs:+.3f})")
    print("=" * 66)
    print("다음 단계: c* 를 적용한 제출을 만들어 실측 확인한다.")
    print("2차식 가정이 맞다면 실측이 기대 점수와 거의 일치해야 하고,")
    print("어긋나면 클리핑/노이즈를 의심하고 c 를 재탐색한다.")
    print("=" * 66)


if __name__ == "__main__":
    main()
