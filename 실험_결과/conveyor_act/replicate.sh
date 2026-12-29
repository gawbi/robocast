#!/bin/bash
# 재현: 학습 시드만 바꿔 같은 절차로 모델을 하나 더 만들고 같은 측정을 한다. "모델 하나의 결과 아니냐"는 물음에 답하려는 것이다.
#   bash results/conveyor_act/replicate.sh 1     # rep1: 수집 시드 200, DAgger 시드 201 202, 학습 시드 1
#   bash results/conveyor_act/replicate.sh k     # repk: 수집 시드 100 + 100k, DAgger 시드는 거기에 1과 2를 더한 값, 학습 시드 k (k 는 1~9)
# 결과는 results/conveyor_act/rep<k>/ 에 둔다. 디스크가 모자라서 시연 데이터(.pt 세 개, 1.1GB)와 중간 모델(v0, v1)은
# 다 쓰고 나면 지우고 최종 모델(act_policy.pt)만 남긴다. 모두 시드로 다시 만들 수 있다.
# 여러 개를 이어서 돌리는 것은 replicate_all.sh 가 한다.
set -e
k=${1:?재현 번호(1~9)}
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/isaaclab_ws/venv/bin/python
TASK=RoboCast-Conveyor-Pick-Franka-Play-v0
C=results/conveyor_act/rep$k
S0=$((100 + 100 * k))
ITERS=(10000 14000 18000)
mkdir -p $C
echo "rep$k start $(date +%H:%M:%S)"
# 측정 파일에 시드 1, 2, 3 이 다 들어 있는지 본다. Isaac Sim 은 GPU 를 못 열어도 종료 코드 0 으로 끝나서 파일로 확인해야 한다(12월 8일에 더했다)
have_seeds() {
  $PY -I - "$1" <<'PYEOF'
import csv, os, sys
ok = os.path.exists(sys.argv[1]) and {r["seed"] for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))} == {"1", "2", "3"}
print(sys.argv[1], "시드 1~3 있음" if ok else "시드가 빠졌다")
sys.exit(0 if ok else 1)
PYEOF
}
# SKIP_TRAIN=1: 학습이 이미 끝나 act_policy.pt 가 있는 모델은 측정만 다시 한다(12월 8일, 드라이버 라이브러리 자동 업데이트로 rep5 의 측정이 실패해서 더했다)
if [ -n "$SKIP_TRAIN" ] && [ -f $C/act_policy.pt ] && grep -q "iter ${ITERS[2]}/${ITERS[2]}" $C/train_v2.log; then
echo "rep$k: 학습은 끝나 있다. act_policy.pt 로 측정만 한다"
else
timeout -k 10 1200 $PY -u chunk_collect.py --task $TASK --policy script --headless --seed $S0 --out $C/expert_data.pt > $C/collect.log 2>&1
$PY -u act_train.py --data $C/expert_data.pt --iters ${ITERS[0]} --seed $k --out $C/act_v0.pt > $C/train_v0.log 2>&1
for r in 1 2; do
  prev=$((r-1))
  timeout -k 10 1500 $PY -u chunk_collect.py --task $TASK --policy script --chunk_policy $C/act_v$prev.pt --chunk_H 32 --max_delay 15 \
      --headless --seed $((S0 + r)) --out $C/dagger_$r.pt > $C/collect_dagger_$r.log 2>&1
  DATA="$C/expert_data.pt"; for j in $(seq 1 $r); do DATA="$DATA $C/dagger_$j.pt"; done
  $PY -u act_train.py --data $DATA --iters ${ITERS[$r]} --seed $k --out $C/act_v$r.pt > $C/train_v$r.log 2>&1
done
mv $C/act_v2.pt $C/act_policy.pt
rm -f $C/expert_data.pt $C/dagger_1.pt $C/dagger_2.pt $C/act_v0.pt $C/act_v1.pt
echo "rep$k trained $(date +%H:%M:%S)"
fi
B="--task $TASK --policy $C/act_policy.pt --chunk_H 32 --headless --num_envs 512 --episodes 2 --thresh 0.02"
df -h ~ | tail -1
rm -f $C/pilot_seed0.csv $C/pilot_seed0_episodes.csv
timeout -k 10 900 $PY -u blackout_sweep.py $B --seed 0 --L 0 --arms ride --out $C/pilot_seed0.csv --episodes_out $C/pilot_seed0_episodes.csv > $C/pilot_seed0.log 2>&1
$PY -I - $C/pilot_seed0_episodes.csv $C/onset_max.txt <<'PYEOF'
import csv, sys
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
t = [int(r["t_succ"]) for r in rows if int(r["success"])]
T = int(round(float(np.percentile(t, 90))))
open(sys.argv[2], "w").write(str(T))
print("pilot: episodes", len(rows), "successes", len(t), "median t_succ", float(np.median(t)), "onset_max", T)
PYEOF
T=$(cat $C/onset_max.txt)
rm -f $C/final_delay.csv $C/final_delay_episodes.csv $C/final_blackout.csv $C/final_blackout_episodes.csv
for s in 1 2 3; do
  timeout -k 10 2400 $PY -u delay_sweep.py $B --assume 0 true --delays 0 1 2 3 4 5 6 8 10 12 15 --seed $s \
      --out $C/final_delay.csv --episodes_out $C/final_delay_episodes.csv > $C/final_delay_seed$s.log 2>&1
done
have_seeds $C/final_delay.csv
echo "rep$k delay done $(date +%H:%M:%S)"
for s in 1 2 3; do
  timeout -k 10 2400 $PY -u blackout_sweep.py $B --seed $s --onset_max $T --recall 0.90 --L 0 25 50 100 \
      --arms ride brake local:2:25 fore:2:25:50 local:2:0 \
      --out $C/final_blackout.csv --episodes_out $C/final_blackout_episodes.csv > $C/final_blackout_seed$s.log 2>&1
done
have_seeds $C/final_blackout.csv
echo "rep$k done $(date +%H:%M:%S)"
