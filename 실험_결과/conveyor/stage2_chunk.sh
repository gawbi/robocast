#!/bin/bash
# 2단계: 전문가 정책에서 동작 묶음 정책(H=16)을 만든다. 큐브 과제 때와 같은 절차다(수집 -> 학습 -> DAgger 2회).
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
TASK=RoboCast-Conveyor-Pick-Franka-Play-v0
C=results/conveyor
timeout -k 10 900 $PY -u chunk_collect.py --task $TASK --policy $C/policy.pt --headless --out $C/expert_data.pt > $C/collect.log 2>&1
$PY -u chunk_train.py --data $C/expert_data.pt --out $C/chunk_policy_v0.pt > $C/train_v0.log 2>&1
echo "v0 done $(date +%H:%M:%S)"
for r in 1 2; do
  prev=$((r-1))
  timeout -k 10 900 $PY -u chunk_collect.py --task $TASK --policy $C/policy.pt --chunk_policy $C/chunk_policy_v$prev.pt \
      --headless --seed $((100+r)) --out $C/dagger_$r.pt > $C/collect_dagger_$r.log 2>&1
  DATA="$C/expert_data.pt"; for k in $(seq 1 $r); do DATA="$DATA $C/dagger_$k.pt"; done
  $PY -u chunk_train.py --data $DATA --out $C/chunk_policy_v$r.pt > $C/train_v$r.log 2>&1
  timeout -k 10 900 $PY -u delay_sweep.py --task $TASK --policy $C/chunk_policy_v$r.pt --chunk_H 16 --assume 0 true --headless --num_envs 512 \
      --episodes 2 --seed 0 --thresh 0.02 --delays 0 1 2 3 5 8 10 --out $C/dev_seed0_v$r.csv > $C/dev_seed0_v$r.log 2>&1
  echo "round $r done $(date +%H:%M:%S)"
done
cp $C/chunk_policy_v2.pt $C/chunk_policy.pt
