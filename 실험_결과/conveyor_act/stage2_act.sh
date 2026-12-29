#!/bin/bash
# 2단계: 스크립트 전문가의 시연으로 ACT(H=32)를 만든다. 절차는 컨베이어 실험과 같다(수집 -> 학습 -> DAgger 2회).
# DAgger 에서는 학생이 지연 0~15스텝 조건에서 로봇을 굴리고 전문가가 답만 단다. 최종 정책은 v2 로 미리 정했다.
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/isaaclab_ws/venv/bin/python
TASK=RoboCast-Conveyor-Pick-Franka-Play-v0
C=results/conveyor_act
ITERS=(10000 14000 18000)  # 묶음 1024, 초당 10스텝쯤. 세 번 합쳐 70분쯤
if [ ! -f $C/expert_data.pt ]; then
  timeout -k 10 1200 $PY -u chunk_collect.py --task $TASK --policy script --headless --out $C/expert_data.pt > $C/collect.log 2>&1
fi
$PY -u act_train.py --data $C/expert_data.pt --iters ${ITERS[0]} --out $C/act_v0.pt > $C/train_v0.log 2>&1
echo "v0 done $(date +%H:%M:%S)"
timeout -k 10 900 $PY -u delay_sweep.py --task $TASK --policy $C/act_v0.pt --chunk_H 32 --assume 0 --headless --num_envs 512 \
    --episodes 2 --seed 0 --thresh 0.02 --delays 0 --out $C/dev_seed0_v0.csv > $C/dev_seed0_v0.log 2>&1
echo "v0 dev $(grep '^\[chunk\]' $C/dev_seed0_v0.log | tail -1)"
for r in 1 2; do
  prev=$((r-1))
  timeout -k 10 1500 $PY -u chunk_collect.py --task $TASK --policy script --chunk_policy $C/act_v$prev.pt --chunk_H 32 --max_delay 15 \
      --headless --seed $((100+r)) --out $C/dagger_$r.pt > $C/collect_dagger_$r.log 2>&1
  DATA="$C/expert_data.pt"; for k in $(seq 1 $r); do DATA="$DATA $C/dagger_$k.pt"; done
  $PY -u act_train.py --data $DATA --iters ${ITERS[$r]} --out $C/act_v$r.pt > $C/train_v$r.log 2>&1
  timeout -k 10 1500 $PY -u delay_sweep.py --task $TASK --policy $C/act_v$r.pt --chunk_H 32 --assume 0 true --headless --num_envs 512 \
      --episodes 2 --seed 0 --thresh 0.02 --delays 0 2 5 10 15 --out $C/dev_seed0_v$r.csv > $C/dev_seed0_v$r.log 2>&1
  echo "round $r done $(date +%H:%M:%S)"
  grep '^\[chunk\]' $C/dev_seed0_v$r.log
done
cp $C/act_v2.pt $C/act_policy.pt
