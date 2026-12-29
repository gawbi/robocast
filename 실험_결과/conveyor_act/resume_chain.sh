#!/bin/bash
# 12월 8일 06시 49분의 드라이버 라이브러리 자동 업데이트로 rep5 의 측정과 rep6~9 가 실패했다(replicate_all.log 의 07시 11분~12분).
# 커널 모듈과 같은 버전의 라이브러리를 덧씌우고(driver_env.sh) 이어서 돌린다: rep5 는 측정만, rep6~9 는 처음부터,
# 그 뒤 깨우는 시간 분석을 재현 모델마다 돌리고 열 모델의 요약을 만든다. 기록은 replicate_all.log 와 after_replicates.log
cd ~/Desktop/idea
C=results/conveyor_act; L=$C/replicate_all.log; A=$C/after_replicates.log
echo "resume start $(date '+%m-%d %H:%M:%S')" >> $L
. $C/driver_env.sh >> $L
if SKIP_TRAIN=1 bash $C/replicate.sh 5 >> $L 2>&1; then :; else echo "rep5 FAILED(측정만) $(date '+%m-%d %H:%M:%S')" >> $L; fi
bash $C/replicate_all.sh 6 7 8 9
echo "07시 12분~13분의 'wake done' 줄은 GPU 를 열지 못한 헛돈 실행이다(결과 파일 없음). 아래가 다시 돌린 것이다. $(date '+%m-%d %H:%M:%S')" >> $A
for k in 1 2 3 4 5 6 7 8 9; do
  if [ -f $C/rep$k/act_policy.pt ] && [ -f $C/rep$k/onset_max.txt ] && [ -f $C/rep$k/final_blackout.csv ]; then
    if bash $C/wake_sweep.sh $C/rep$k >> $A 2>&1; then echo "rep$k wake done $(date +%H:%M:%S)" >> $A; else echo "rep$k wake FAILED $(date +%H:%M:%S)" >> $A; fi
  else
    echo "rep$k wake 건너뜀(모델이나 측정이 없다)" >> $A
  fi
done
~/isaaclab_ws/venv/bin/python -I $C/rep_summary.py --csv $C/rep_summary.csv > $C/rep_summary.txt 2>&1
echo "resume all done $(date '+%m-%d %H:%M:%S')" >> $A
