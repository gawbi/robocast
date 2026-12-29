#!/bin/bash
# 밤샘 구동(12월 7일 밤): 최종 측정(stage3)이 끝나면 (1) 영상용 지연을 미리 정한 규칙대로 고르고 (2) 물류 판 장면을 찍고
# (3) 장면이 다수 결과와 맞는지 보고 (4) 재현 모델 아홉을 이어서 만든다. 진행은 night_chain.log 에 남는다.
cd ~/Desktop/idea
C=results/conveyor_act; L=$C/night_chain.log
PY=~/isaaclab_ws/venv/bin/python
while pgrep -f "after_stage[2]" > /dev/null; do sleep 5; done
echo "after_stage2 ended $(date '+%m-%d %H:%M:%S')" >> $L
if grep -q "stage3 exit 0" $C/after_stage2.log 2>/dev/null && [ -f $C/final_delay.csv ] && [ -f $C/final_blackout.csv ]; then
  D=$($PY -I $C/pick_demo_delay.py $C/final_delay.csv $C/demo_delay.txt 2>> $L)
  cat $C/demo_delay.txt >> $L
  if [ -n "$D" ]; then
    echo "shoot start D=$D $(date +%H:%M:%S)" >> $L
    D=$D bash $C/shoot_demo.sh all >> $L 2>&1
    echo "shoot done $(date +%H:%M:%S)" >> $L
    $PY -I $C/check_scenes.py $D >> $L 2>&1
    echo "scenes checked $(date +%H:%M:%S)" >> $L
  else
    echo "SHOOT SKIPPED: 영상용 지연을 못 골랐다" >> $L
  fi
else
  echo "SHOOT SKIPPED: stage3 가 정상으로 끝나지 않았다. 재현 모델 학습은 그대로 진행한다" >> $L
fi
echo "replicates start $(date '+%m-%d %H:%M:%S')" >> $L
bash $C/replicate_all.sh 1 2 3 4 5 6 7 8 9
echo "night chain done $(date '+%m-%d %H:%M:%S')" >> $L
