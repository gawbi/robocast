"""학습 시드를 바꿔 따로 만든 모델들의 결과를 나란히 본다(첫 모델 = results/conveyor_act, 재현 = rep1 ~ rep9).
조건마다 첫 모델의 성공률, 모델별 성공률의 평균과 최소, 최대를 낸다. 끝난 모델만 센다(둘 다 3시드가 다 있는 것).
사용: rep_summary.py [--csv out.csv]"""
import csv, os, sys
from collections import defaultdict

C = os.path.dirname(os.path.abspath(__file__))
MODELS = [("첫 모델", C)] + [(f"rep{k}", os.path.join(C, f"rep{k}")) for k in range(1, 10)]
ARM = {"ride": "대책 없음", "brake": "그 자리에 멈춤", "local:2:25": "내장 AI, 예보 없음", "fore:2:25:50": "내장 AI, 예보 1초 전", "local:2:0": "내장 AI, 늘 준비됨"}

def load(path, key):
    g, seeds = defaultdict(lambda: [0, 0]), set()
    for r in csv.DictReader(open(path, encoding="utf-8")):
        a = g[key(r)]; a[0] += int(r["successes"]); a[1] += int(r["episodes"]); seeds.add(r["seed"])
    return g, seeds

done, skipped = [], []
for name, d in MODELS:
    fd, fb = os.path.join(d, "final_delay.csv"), os.path.join(d, "final_blackout.csv")
    if not (os.path.exists(fd) and os.path.exists(fb)):
        skipped.append(f"{name}(측정 파일 없음)"); continue
    dl, s1 = load(fd, lambda r: (r["adapt_c"], int(r["delay_steps"])))
    bo, s2 = load(fb, lambda r: (r["arm"], int(r["L"])))
    if s1 != {"1", "2", "3"} or s2 != {"1", "2", "3"}:
        skipped.append(f"{name}(시드 {sorted(s1)} / {sorted(s2)})"); continue
    pilot = None
    pp = os.path.join(d, "pilot_seed0.csv")
    if os.path.exists(pp):
        r = next(csv.DictReader(open(pp, encoding="utf-8"))); pilot = (int(r["successes"]), int(r["episodes"]))
    done.append((name, dl, bo, pilot))

print(f"끝난 모델 {len(done)}개: {', '.join(n for n, *_ in done)}")
if skipped: print(f"빠진 것: {', '.join(skipped)}")
print("\n== 합격 점검(시드 0, 지연과 끊김 없음. 기준 90%)")
for name, _, _, pilot in done:
    print(f"  {name}: " + ("기록 없음" if pilot is None else f"{pilot[0]}/{pilot[1]} = {100 * pilot[0] / pilot[1]:.1f}%"))
rows = []
def table(title, which, keys, label):
    print(f"\n== {title}  (첫 모델 | 모델 {len(done)}개의 평균, 최소 ~ 최대)")
    for k in keys:
        rs = [100 * m[which][k][0] / m[which][k][1] for m in done if k in m[which]]
        if not rs: continue
        print(f"  {label(k):34s} {rs[0]:5.1f}% | 평균 {sum(rs) / len(rs):5.1f}%, {min(rs):5.1f} ~ {max(rs):5.1f}%   모델별: " + " ".join(f"{r:.1f}" for r in rs))
        rows.append([title, label(k), len(rs), f"{rs[0]:.1f}", f"{sum(rs) / len(rs):.1f}", f"{min(rs):.1f}", f"{max(rs):.1f}"] + [f"{r:.1f}" for r in rs])
if done:
    delays = sorted({d for (_, d) in done[0][1]})
    table("지연을 모르는 로봇", 1, [("assume:0", d) for d in delays], lambda k: f"지연 {k[1]:2d}스텝 {k[1] * 0.02:.2f}초")
    table("지연 값을 아는 로봇", 1, [("assume:true", d) for d in delays], lambda k: f"지연 {k[1]:2d}스텝 {k[1] * 0.02:.2f}초")
    Ls = sorted({L for (_, L) in done[0][2]})
    table("끊김", 2, [(a, L) for L in Ls for a in ARM], lambda k: f"끊김 {k[1] * 0.02:.1f}초, {ARM[k[0]]}")
    print("\n== 끊김 2초에서 예보 1초 전과 예보 없음의 차이(%p), 모델별")
    ds = [100 * (m[2][("fore:2:25:50", 100)][0] / m[2][("fore:2:25:50", 100)][1] - m[2][("local:2:25", 100)][0] / m[2][("local:2:25", 100)][1])
          for m in done if ("fore:2:25:50", 100) in m[2] and ("local:2:25", 100) in m[2]]
    if ds: print(f"  첫 모델 {ds[0]:+.1f} | 평균 {sum(ds) / len(ds):+.1f}, {min(ds):+.1f} ~ {max(ds):+.1f}   모델별: " + " ".join(f"{d:+.1f}" for d in ds))
# 사후 분석(깨우는 시간에 대한 민감도, wake_sweep.sh)을 돌린 모델이 있으면 함께 본다
WAKE = [(n, os.path.join(d, "wake_blackout.csv")) for n, d in MODELS if os.path.exists(os.path.join(d, "wake_blackout.csv"))]
wk = []
for name, path in WAKE:
    g, seeds = load(path, lambda r: r["arm"])
    if seeds == {"1", "2", "3"}:
        wk.append((name, g))
if wk:
    print(f"\n== 사후 분석: 깨우는 시간별 2초 끊김의 성공률  (모델 {len(wk)}개: {', '.join(n for n, _ in wk)})")
    for W in (25, 50, 75):
        a = [100 * g[f"local:2:{W}"][0] / g[f"local:2:{W}"][1] for _, g in wk if f"local:2:{W}" in g]
        b = [100 * g[f"fore:2:{W}:50"][0] / g[f"fore:2:{W}:50"][1] for _, g in wk if f"fore:2:{W}:50" in g]
        if not a or len(a) != len(b): continue
        d = [y - x for x, y in zip(a, b)]
        for lab, v, fmt in (("예보 없음", a, "{:.1f}"), ("예보 받음", b, "{:.1f}"), ("차이(%p)", d, "{:+.1f}")):
            print(f"  깨우는 데 {W * 0.02:.1f}초, {lab}: 첫 모델 " + fmt.format(v[0]) + " | 평균 " + fmt.format(sum(v) / len(v)) + ", " + fmt.format(min(v)) + " ~ " + fmt.format(max(v))
                  + "   모델별: " + " ".join(fmt.format(x) for x in v))
            rows.append(["사후 분석(깨우는 시간)", f"깨우는 데 {W * 0.02:.1f}초, {lab}", len(v), fmt.format(v[0]), fmt.format(sum(v) / len(v)), fmt.format(min(v)), fmt.format(max(v))] + [fmt.format(x) for x in v])
if "--csv" in sys.argv:
    out = sys.argv[sys.argv.index("--csv") + 1]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["실험", "조건", "모델 수", "첫 모델(%)", "평균(%)", "최소(%)", "최대(%)"] + [n for n, *_ in done]); w.writerows(rows)
    print("saved", out)
