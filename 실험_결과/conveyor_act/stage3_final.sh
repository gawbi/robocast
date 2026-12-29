#!/bin/bash
# 3단계: 최종 측정(시드 1~3). 컨베이어 실험과 같은 절차와 같은 기준(성공 = 목표 2cm 안, 조건당 512환경 x 2에피소드 x 3시드 = 3,072회).
#  (1) 끊김 시작 범위: 끊김 없는 시드 0에서 성공한 에피소드의 90%가 끝난 스텝(같은 규칙)
#  (2) 지연 실험: ACT(v2, 미리 최종으로 정함)로 지연을 모르는 로봇과 아는 로봇. 지연 0~15스텝(0~0.3초)
#  (3) 끊김 실험: 대책 없음, 그 자리에 멈춤, 내장 AI로 전환(예보 없음, 예보 1초 전 90%, 늘 준비됨)
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
TASK=RoboCast-Conveyor-Pick-Franka-Play-v0
C=results/conveyor_act
B="--task $TASK --policy $C/act_policy.pt --chunk_H 32 --headless --num_envs 512 --episodes 2 --thresh 0.02"
rm -f $C/pilot_seed0.csv $C/pilot_seed0_episodes.csv
timeout -k 10 900 $PY -u blackout_sweep.py $B --seed 0 --L 0 --arms ride --out $C/pilot_seed0.csv --episodes_out $C/pilot_seed0_episodes.csv > $C/pilot_seed0.log 2>&1
$PY -I - $C/pilot_seed0_episodes.csv $C/onset_max.txt <<'PYEOF'
import csv, sys
import numpy as np
t = [int(r["t_succ"]) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")) if int(r["success"])]
T = int(round(float(np.percentile(t, 90))))
open(sys.argv[2], "w").write(str(T))
print("pilot: successes", len(t), "median t_succ", float(np.median(t)), "onset_max", T)
PYEOF
T=$(cat $C/onset_max.txt)
echo "onset_max $T $(date +%H:%M:%S)"
rm -f $C/final_delay.csv $C/final_delay_episodes.csv $C/final_blackout.csv $C/final_blackout_episodes.csv
for s in 1 2 3; do
  timeout -k 10 2400 $PY -u delay_sweep.py $B --assume 0 true --delays 0 1 2 3 4 5 6 8 10 12 15 --seed $s \
      --out $C/final_delay.csv --episodes_out $C/final_delay_episodes.csv > $C/final_delay_seed$s.log 2>&1
  echo "delay seed $s done $(date +%H:%M:%S)"
done
for s in 1 2 3; do
  timeout -k 10 2400 $PY -u blackout_sweep.py $B --seed $s --onset_max $T --recall 0.90 --L 0 25 50 100 \
      --arms ride brake local:2:25 fore:2:25:50 local:2:0 \
      --out $C/final_blackout.csv --episodes_out $C/final_blackout_episodes.csv > $C/final_blackout_seed$s.log 2>&1
  echo "blackout seed $s done $(date +%H:%M:%S)"
done
