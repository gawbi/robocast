"""끊김 실험 요약: 로봇 종류와 끊김 길이별 성공률(Wilson 95%), 완료 시간 중앙값(실패는 무한대로 침), 일찍 끝난 비율.
사용: blackout_stats.py final_blackout_episodes.csv [기준 arm]"""
import csv, math, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
base = sys.argv[2] if len(sys.argv) > 2 else "local:2:25"
g = defaultdict(list)
for r in rows:
    g[(r["arm"], int(r["L"]))].append(r)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

def stat(rs):
    n = len(rs); k = sum(int(r["success"]) for r in rs)
    ts = sorted(float(r["t_succ"]) if int(r["success"]) else float("inf") for r in rs)
    med = ts[n // 2] if n % 2 else (ts[n // 2 - 1] + ts[n // 2]) / 2
    term = sum(int(r["term"]) for r in rs) / n
    return n, k, k / n, med * 0.02, term

NAME = {"ride": "대책 없음", "brake": "그 자리에 멈춤", "local:2:25": "내장 AI, 예보 없음", "fore:2:25:50": "내장 AI, 예보 1초 전", "local:2:0": "내장 AI, 늘 준비됨"}
for L in sorted({k[1] for k in g}):
    b = stat(g[(base, L)]) if (base, L) in g else None
    print("== 끊김 %.1f초" % (L * 0.02))
    for arm in ("ride", "brake", "local:2:25", "fore:2:25:50", "local:2:0"):
        if (arm, L) not in g: continue
        n, k, p, med, term = stat(g[(arm, L)]); lo, hi = wilson(k, n)
        s = "  %-18s n=%d 성공 %5.1f%% [%.1f, %.1f] 완료 %s초 일찍 끝남 %.1f%%" % (NAME[arm], n, 100 * p, lo, hi, ("%.2f" % med) if med < 1e6 else "-", 100 * term)
        if b and arm != base:
            d = p - b[2]; se = math.sqrt(p * (1 - p) / n + b[2] * (1 - b[2]) / b[0])
            s += "  | 예보 없음 대비 %+.1f%%p [%+.1f, %+.1f]" % (100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se))
        print(s)
