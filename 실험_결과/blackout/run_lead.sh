#!/bin/bash
# 예보 리드 타임 실험 본 실행. 설계는 blackout_sweep.py 머리말의 "예보 리드 타임 실험".
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
F=results/blackout
T=$(cat $F/onset_max.txt)
for s in 1 2 3; do
  timeout -k 10 900 $PY -u blackout_sweep.py --policy results/chunk/chunk_policy.pt --headless --num_envs 512 --episodes 2 \
      --seed $s --thresh 0.02 --onset_max $T --recall 0.89 --L 50 100 \
      --arms local:2:5 local:2:10 local:2:15 local:2:20 fore:2:25:5 fore:2:25:15 fore:2:25:25 \
      --out $F/final_lead.csv --episodes_out $F/final_lead_episodes.csv > $F/final_lead_seed$s.log 2>&1
  echo "seed $s done $(date +%H:%M:%S)"
done
