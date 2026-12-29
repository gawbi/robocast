"""에피소드 기록에서 로봇 종류별 성공률, 완료 시간 중앙값, 예보 없음 대비 차이(정규근사 95% 신뢰구간)를 낸다.
사용: lead_stats.py 에피소드.csv [기준 arm]"""
import csv, math, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
base = sys.argv[2] if len(sys.argv) > 2 else "local:2:25"
g = defaultdict(list)
for r in rows:
    g[(r["arm"], int(r["L"]))].append(r)

def stat(rs):
    n = len(rs); k = sum(int(r["success"]) for r in rs)
    ts = sorted(float(r["t_succ"]) if int(r["success"]) else float("inf") for r in rs)
    med = ts[n // 2] if n % 2 else (ts[n // 2 - 1] + ts[n // 2]) / 2
    return n, k, k / n, med * 0.02

for L in sorted({k[1] for k in g}):
    b = stat(g[(base, L)]) if (base, L) in g else None
    for (arm, l), rs in sorted(g.items()):
        if l != L: continue
        n, k, p, med = stat(rs)
        s = "L=%3d %-14s n=%d 성공 %5.2f%% 완료 %.2f초 예보적중 %.3f" % (L, arm, n, 100 * p, med, sum(int(r["hit"]) for r in rs) / n)
        if b and arm != base:
            d = p - b[2]; se = math.sqrt(p * (1 - p) / n + b[2] * (1 - b[2]) / b[0])
            s += "  차이 %+.2f%%p [%+.2f, %+.2f]  시간 %+.2f초" % (100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), med - b[3])
        print(s)
