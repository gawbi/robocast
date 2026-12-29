"""영상에 보여 줄 지연을 미리 정한 규칙대로 고른다 (규칙은 results/README.md 의 "추종 집기 정책 실험" 설계).
  지연을 모르는 로봇의 성공률이 처음으로 10% 아래가 되는 격자값. 0.3초까지 그런 값이 없으면 아는 로봇과 모르는 로봇의 차이가 가장 큰 값.
  python pick_demo_delay.py final_delay.csv demo_delay.txt   -> 표준 출력에 스텝 수 하나, 파일에 근거
"""
import csv, sys
from collections import defaultdict

agg = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    a = agg[(r["adapt_c"], int(r["delay_steps"]))]
    a[0] += int(r["successes"]); a[1] += int(r["episodes"])
rate = {k: s / n for k, (s, n) in agg.items()}
delays = sorted(d for (c, d) in rate if c == "assume:0" and d > 0)
under = [d for d in delays if rate[("assume:0", d)] < 0.10]
if under:
    D, why = under[0], "지연을 모르는 로봇의 성공률이 처음으로 10% 아래가 되는 격자값"
else:
    D = max(delays, key=lambda d: rate[("assume:true", d)] - rate[("assume:0", d)])
    why = "10% 아래가 되는 격자값이 없어서 아는 로봇과 모르는 로봇의 차이가 가장 큰 값"
lines = [f"D={D} ({D * 0.02:.2f}초): {why}"]
for d in [0] + delays:
    u, k = agg[("assume:0", d)], agg[("assume:true", d)]
    lines.append(f"  {d:2d}스텝 {d * 0.02:.2f}초  모름 {u[0]}/{u[1]} = {100 * u[0] / u[1]:.1f}%   앎 {k[0]}/{k[1]} = {100 * k[0] / k[1]:.1f}%")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(D)
