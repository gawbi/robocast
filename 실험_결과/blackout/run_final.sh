#!/bin/bash
# 긴 끊김 실험 본 실행. 끊김 시작 범위(onset_max.txt)와 로봇 종류는 개발용 시드 0 에서 정했다(blackout_sweep.py 머리말).
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
F=results/blackout
T=$(cat $F/onset_max.txt)
for s in 1 2 3; do
  timeout -k 10 1200 $PY -u blackout_sweep.py --policy results/chunk/chunk_policy.pt --headless --num_envs 512 --episodes 2 \
      --seed $s --thresh 0.02 --onset_max $T --L 0 10 25 50 100 \
      --arms ride stop brake local:2:0 local:3:0 local:2:25 local:3:25 localb:2:25 localb:3:25 \
      --out $F/final_blackout.csv --episodes_out $F/final_blackout_episodes.csv > $F/final_seed$s.log 2>&1
  echo "seed $s done $(date +%H:%M:%S)"
done
