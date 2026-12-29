"""지연 실험 요약: 지연을 모르는 로봇(assume:0)과 아는 로봇(assume:true)의 성공률과 Wilson 95% 신뢰구간(시드 합산).
사용: delay_stats.py final_delay.csv"""
import csv, math, sys
from collections import defaultdict

g = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    g[(r["adapt_c"], int(float(r["delay_ms"])))][0] += int(r["successes"])
    g[(r["adapt_c"], int(float(r["delay_ms"])))][1] += int(r["episodes"])

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

for a, name in (("assume:0", "지연을 모름"), ("assume:true", "지연을 앎")):
    for (aa, ms), (k, n) in sorted(g.items()):
        if aa != a: continue
        lo, hi = wilson(k, n)
        print("%-8s 지연 %3dms  %5.1f%%  (%d/%d)  [%.1f, %.1f]" % (name, ms, 100 * k / n, k, n, lo, hi))
