#!/bin/bash
# 1단계: 학습한 전문가 정책을 내보내고, 지연이 없을 때와 있을 때의 성공률을 개발용 시드 0으로 본다.
# 통과 기준(학습 전에 정함): 지연 0에서 성공률 90% 이상(성공 = 에피소드 중 한 번이라도 목표 2cm 안).
set -e
cd ~/Desktop/idea/results/conveyor
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
TASK=RoboCast-Conveyor-Pick-Franka-Play-v0
timeout -k 10 180 $PY -u ~/isaaclab_ws/IsaacLab/scripts/reinforcement_learning/rsl_rl/play.py --task $TASK --headless --num_envs 16 > play_export.log 2>&1 || true
RUN=$(ls -dt logs/rsl_rl/franka_conveyor_pick/*/ | head -1)
cp "$RUN/exported/policy.pt" policy.pt
echo "exported from $RUN"
cd ~/Desktop/idea
timeout -k 10 900 $PY -u delay_sweep.py --task $TASK --policy results/conveyor/policy.pt --headless --num_envs 512 --episodes 2 \
    --seed 0 --thresh 0.02 --delays 0 1 2 3 5 --out results/conveyor/dev_expert_seed0.csv \
    --episodes_out results/conveyor/dev_expert_seed0_episodes.csv > results/conveyor/dev_expert_seed0.log 2>&1
cut -d, -f1-12 results/conveyor/dev_expert_seed0.csv | column -s, -t | cut -c1-200
