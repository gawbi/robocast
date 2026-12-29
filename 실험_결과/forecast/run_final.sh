#!/bin/bash
# 예보 효과 실험 본 실행. 요청 주기 K=3 은 개발용 시드 0(pilot_seed0.csv)에서 미리 정한 규칙으로 골랐다.
set -e
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
F=results/forecast
NETS="none 3:50 5:50 3:25 5:25"
for s in 1 2 3; do
  timeout -k 10 1200 $PY -u forecast_sweep.py --policy results/chunk/chunk_policy.pt --headless --num_envs 512 --episodes 2 \
      --seed $s --thresh 0.02 --K 3 --nets $NETS --arms naive stamp stamp_extra fore fore_pr \
      --out $F/final_forecast.csv > $F/final_K3_seed$s.log 2>&1
  timeout -k 10 900 $PY -u forecast_sweep.py --policy results/chunk/chunk_policy.pt --headless --num_envs 512 --episodes 2 \
      --seed $s --thresh 0.02 --K 1 --nets $NETS --arms stamp fore \
      --out $F/final_forecast.csv > $F/final_K1_seed$s.log 2>&1
  echo "seed $s done $(date +%H:%M:%S)"
done
