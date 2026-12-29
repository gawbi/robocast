"""보정 세기 격자(step4_gain_grid.csv)와 최종 스윕(final_sweep.csv)을 시드 합산해 표로 낸다."""
import collections
import csv
import math
import os

here = os.path.dirname(os.path.abspath(__file__))


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


agg = collections.defaultdict(lambda: [0, 0])
per = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(here, "step4_gain_grid.csv"))):
    key = (r["adapt_c"].split("fixed_g")[1], int(r["delay_ms"]))
    agg[key][0] += int(r["successes"]); agg[key][1] += int(r["episodes"])
    per[key][r["seed"]] = 100 * float(r["success_rate"])
for r in csv.DictReader(open(os.path.join(here, "final_sweep.csv"))):
    d = int(r["delay_ms"])
    if d <= 80:
        key = ("0 (보정 없음)" if r["mode"] == "none" else "지연에 맞춤", d)
        agg[key][0] += int(r["successes"]); agg[key][1] += int(r["episodes"])
        per[key][r["seed"]] = 100 * float(r["success_rate"])
ds = [0, 20, 40, 60, 80]
print("| 보정 세기 g | " + " | ".join(f"{d}ms" for d in ds) + " |")
print("|---|" + "---|" * len(ds))
for g in ["0 (보정 없음)", "0.25", "0.5", "0.75", "1.0", "지연에 맞춤"]:
    cells = []
    for d in ds:
        k, n = agg[(g, d)]
        lo, hi = wilson(k, n)
        cells.append(f"{100 * k / n:.1f}% ({100 * lo:.1f}~{100 * hi:.1f})")
    print(f"| {g} | " + " | ".join(cells) + " |")
print("\n에피소드 수:", sorted({v[1] for v in agg.values()}))
print("시드별:")
for g in ["0.25", "0.5", "0.75", "1.0", "지연에 맞춤"]:
    print(" ", g, {d: [round(per[(g, d)][s], 1) for s in sorted(per[(g, d)])] for d in ds})
