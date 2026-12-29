#!/bin/bash
# 재현 모델이 다 끝나면: 사후 분석(깨우는 시간에 대한 민감도)을 재현 모델에도 같은 조건으로 돌리고, 열 모델의 요약을 만든다.
# 민감도 분석은 결과를 본 뒤에 더한 것이라 미리 정한 측정(replicate.sh)과 따로 둔다. 기록은 after_replicates.log
cd ~/Desktop/idea
C=results/conveyor_act; L=$C/after_replicates.log
while ! grep -q "^all done" $C/replicate_all.log 2>/dev/null; do sleep 30; done
echo "replicates finished $(date '+%m-%d %H:%M:%S')" >> $L
for k in 1 2 3 4 5 6 7 8 9; do
  if [ -f $C/rep$k/act_policy.pt ] && [ -f $C/rep$k/onset_max.txt ] && [ -f $C/rep$k/final_blackout.csv ]; then
    if bash $C/wake_sweep.sh $C/rep$k >> $L 2>&1; then echo "rep$k wake done $(date +%H:%M:%S)" >> $L; else echo "rep$k wake FAILED $(date +%H:%M:%S)" >> $L; fi
  else
    echo "rep$k wake 건너뜀(모델이나 측정이 없다)" >> $L
  fi
done
~/isaaclab_ws/venv/bin/python -I $C/rep_summary.py --csv $C/rep_summary.csv > $C/rep_summary.txt 2>&1
echo "night all done $(date '+%m-%d %H:%M:%S')" >> $L
