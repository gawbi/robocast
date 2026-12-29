#!/bin/bash
# DAgger 2회: 현재 청크 정책을 지연 0~200ms 조건에서 굴려 전문가 답을 모으고 다시 학습한다.
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
C=results/chunk
for r in 1 2; do
  prev=$((r-1))
  timeout -k 10 600 $PY -u chunk_collect.py --policy results/policy/policy.pt --chunk_policy $C/chunk_policy_v$prev.pt \
      --headless --seed $((100+r)) --out $C/dagger_$r.pt > $C/collect_dagger_$r.log 2>&1
  DATA="$C/expert_data.pt"; for k in $(seq 1 $r); do DATA="$DATA $C/dagger_$k.pt"; done
  $PY -u chunk_train.py --data $DATA --out $C/chunk_policy_v$r.pt > $C/train_v$r.log 2>&1
  timeout -k 10 600 $PY -u delay_sweep.py --policy $C/chunk_policy_v$r.pt --chunk_H 16 --assume 0 true --headless --num_envs 512 \
      --episodes 2 --seed 0 --thresh 0.02 --delays 0 1 2 3 5 8 10 --out $C/dev_seed0_v$r.csv > $C/dev_seed0_v$r.log 2>&1
  echo "round $r done"
done
