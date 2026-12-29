#!/bin/bash
# 예보 조건을 인용 연구에 맞춘 실행: 끊김을 1초 앞서 90%로 예측했다는 실측 연구(arXiv:2111.14805)의 수준.
# 재현율 0.90, 예보 1초 전(fore:2:25:50). 견줄 대상으로 0.1초, 0.3초, 0.5초 전과 예보 없음(local:2:25)을 같은 재현율로 함께 돌린다.
# 첫 리드 타임 실험(run_lead.sh, 재현율 0.89)을 본 뒤에 더한 것이다. 성공 기준과 시드, 끊김 시작 범위는 그대로다.
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
F=results/blackout
T=$(cat $F/onset_max.txt)
for s in 1 2 3; do
  timeout -k 10 900 $PY -u blackout_sweep.py --policy results/chunk/chunk_policy.pt --headless --num_envs 512 --episodes 2 \
      --seed $s --thresh 0.02 --onset_max $T --recall 0.90 --L 50 100 \
      --arms local:2:25 fore:2:25:5 fore:2:25:15 fore:2:25:25 fore:2:25:50 \
      --out $F/final_lead90.csv --episodes_out $F/final_lead90_episodes.csv > $F/final_lead90_seed$s.log 2>&1
  echo "seed $s done $(date +%H:%M:%S)"
done
