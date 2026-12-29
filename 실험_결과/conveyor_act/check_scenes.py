"""찍은 장면(시드 0의 첫 에피소드)의 결과가 그 조건의 다수 결과와 같은지 보고, 다르면 시드 1, 2 순으로 다시 찍는다.
규칙은 results/README.md 의 "추종 집기 정책 실험" 설계에 미리 적어 둔 것이다(다수 결과 = 성공률이 50%를 넘으면 성공, 아니면 실패).
  - 나란히 붙여 보여 주는 장면들은 같은 시드여야 하므로 묶음으로 넘어간다: 지연 장면 다섯(lc_delay0, lc_delay_unknown, lc_delay_known,
    lc_hd_delay0, lc_hd_delay_unknown)이 한 묶음, 끊김 장면 셋(lc_blackout_brake, local, fore)이 한 묶음이다.
    묶음 안의 하나라도 다수 결과와 다르면 묶음 전체를 다음 시드로 다시 찍는다.
  - 끊김 장면은 끊김이 10스텝에 시작하는 경우를 찍으므로, 다수 결과도 최종 측정의 에피소드 가운데 끊김 2초이고 시작이 5~15스텝인 것으로 본다.
  - 시드 0, 1, 2 가 모두 맞지 않으면 시드 0 으로 되돌려 찍고 맞지 않았다고 적는다(맞는 것을 찾아 더 넘어가지 않는다).
  python check_scenes.py <D>        결과는 video/scene_seeds.txt
"""
import csv, os, re, subprocess, sys
from collections import defaultdict

D = int(sys.argv[1])
C = "results/conveyor_act"
V = os.environ.get("V", f"{C}/video")
ONSET, WIN = 10, 5

dl = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(f"{C}/final_delay.csv", encoding="utf-8")):
    a = dl[(r["adapt_c"], int(r["delay_steps"]))]; a[0] += int(r["successes"]); a[1] += int(r["episodes"])
bo = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(f"{C}/final_blackout_episodes.csv", encoding="utf-8")):
    if int(r["L"]) == 100 and abs(int(r["onset"]) - ONSET) <= WIN:
        a = bo[r["arm"]]; a[0] += int(r["success"]); a[1] += 1
near = f"끊김 2초, 시작 {ONSET - WIN}~{ONSET + WIN}스텝"
GROUPS = [
    ("지연", [("lc_delay0", "지연 없음", dl[("assume:0", 0)]),
              ("lc_delay_unknown", f"지연 {D}스텝, 모름", dl[("assume:0", D)]),
              ("lc_delay_known", f"지연 {D}스텝, 앎", dl[("assume:true", D)]),
              ("lc_hd_delay0", "지연 없음(큰 화면)", dl[("assume:0", 0)]),
              ("lc_hd_delay_unknown", f"지연 {D}스텝, 모름(큰 화면)", dl[("assume:0", D)])]),
    ("끊김", [("lc_blackout_brake", f"{near}, 그 자리에 멈춤", bo["brake"]),
              ("lc_blackout_local", f"{near}, 내장 AI(예보 없음)", bo["local:2:25"]),
              ("lc_blackout_fore", f"{near}, 내장 AI(예보)", bo["fore:2:25:50"])]),
]

def outcome(name):
    try:
        m = re.findall(r"success=(True|False)", open(f"{V}/{name}.log", encoding="utf-8", errors="replace").read())
    except FileNotFoundError:
        return None
    return (m[-1] == "True") if m else None

def shoot(name, seed):
    env = dict(os.environ, D=str(D), SEED=str(seed), NAME=name)
    subprocess.run(["bash", f"{C}/shoot_demo.sh", "all"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

out = []
for gname, members in GROUPS:
    major = {n: (s / t > 0.5 if t else None) for n, _, (s, t) in members}
    seed, tried = 0, []
    while True:
        got = {n: outcome(n) for n, _, _ in members}
        bad = [n for n in got if got[n] is None or major[n] is None or got[n] != major[n]]
        tried.append((seed, dict(got), list(bad)))
        if not bad or seed == 2:
            break
        seed += 1
        for n, _, _ in members:
            shoot(n, seed)
    if bad and seed != 0:   # 세 시드 모두 맞지 않았다: 시드 0 으로 되돌린다
        seed = 0
        for n, _, _ in members:
            shoot(n, 0)
        got = {n: outcome(n) for n, _, _ in members}
        bad = [n for n in got if got[n] is None or major[n] is None or got[n] != major[n]]
    out.append(f"[{gname} 묶음] 쓴 시드 {seed}" + ("" if not bad else f" (다수 결과와 다른 장면이 남았다: {', '.join(bad)})")
               + "".join(f" | 시드 {s}: 다른 장면 {len(b)}개" for s, _, b in tried))
    for n, cond, (s, t) in members:
        g = got[n]
        out.append(f"  {n}: {cond} | 측정 {s}/{t} = {100 * s / max(t, 1):.1f}% (다수 결과 {'성공' if major[n] else '실패'}) | "
                   f"장면 결과 {'없음' if g is None else '성공' if g else '실패'} | {'일치' if n not in bad else '불일치'}")
open(f"{V}/scene_seeds.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
