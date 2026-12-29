#!/bin/bash
# 사후 분석: 내장 AI 를 깨우는 시간에 대한 민감도 (results/README.md "깨우는 시간에 대한 민감도").
# 2초 끊김에서 깨우는 시간을 0.5, 1.0, 1.5, 2.0초로 바꿔 예보 없음(local:2:W)과 예보 받음(fore:2:W:50)을 잰다. 나머지는 최종 측정과 같다.
#   bash results/conveyor_act/wake_sweep.sh [모델 폴더(기본 results/conveyor_act)]
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
C=${1:-results/conveyor_act}
T=$(cat $C/onset_max.txt)
B="--task RoboCast-Conveyor-Pick-Franka-Play-v0 --policy $C/act_policy.pt --chunk_H 32 --headless --num_envs 512 --episodes 2 --thresh 0.02"
rm -f $C/wake_blackout.csv $C/wake_blackout_episodes.csv
for s in 1 2 3; do
  timeout -k 10 1800 $PY -u blackout_sweep.py $B --seed $s --onset_max $T --recall 0.90 --L 100 \
      --arms local:2:25 fore:2:25:50 local:2:50 fore:2:50:50 local:2:75 fore:2:75:50 local:2:100 fore:2:100:50 \
      --out $C/wake_blackout.csv --episodes_out $C/wake_blackout_episodes.csv > $C/wake_blackout_seed$s.log 2>&1
  echo "wake seed $s done $(date +%H:%M:%S)"
done
# Isaac Sim 은 GPU 를 못 열어도 종료 코드 0 으로 끝난다. 결과 파일에 시드 1, 2, 3 이 다 있는지로 확인한다(12월 8일에 더했다)
$PY -I - $C/wake_blackout.csv <<'PYEOF'
import csv, os, sys
ok = os.path.exists(sys.argv[1]) and {r["seed"] for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))} == {"1", "2", "3"}
print(sys.argv[1], "시드 1~3 있음" if ok else "시드가 빠졌다")
sys.exit(0 if ok else 1)
PYEOF
