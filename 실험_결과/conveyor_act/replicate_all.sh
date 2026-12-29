#!/bin/bash
# 재현 모델 여러 개를 이어서 만든다. 하나가 중간에 죽어도 다음으로 넘어가고, 죽은 것은 끝에 한 번씩 다시 해 본다.
#   bash results/conveyor_act/replicate_all.sh 1 2 3 4 5 6 7 8 9
# 진행은 replicate_all.log 에 남는다. results/conveyor_act/PAUSE 파일이 있으면 다음 모델을 시작하지 않고 기다린다.
cd ~/Desktop/idea
C=results/conveyor_act; L=$C/replicate_all.log
one() {
  k=$1
  while [ -f $C/PAUSE ]; do sleep 10; done
  if [ -f $C/rep$k/final_blackout.csv ] && grep -q "^rep$k done" $L 2>/dev/null; then echo "rep$k 는 이미 끝났다" >> $L; return 0; fi
  free=$(df --output=avail -m ~ | tail -1)
  if [ "$free" -lt 1800 ]; then echo "rep$k SKIPPED: 디스크 여유 ${free}MB (1.8GB 미만) $(date '+%m-%d %H:%M:%S')" >> $L; return 1; fi
  if bash $C/replicate.sh $k >> $L 2>&1; then return 0; fi
  echo "rep$k FAILED $(date '+%m-%d %H:%M:%S') (마지막 로그: $(ls -t $C/rep$k/*.log 2>/dev/null | head -1))" >> $L
  rm -f $C/rep$k/expert_data.pt $C/rep$k/dagger_1.pt $C/rep$k/dagger_2.pt   # 시드로 다시 만들 수 있는 시연 데이터. 디스크를 비워 둔다
  return 1
}
echo "replicate_all start: $* $(date '+%m-%d %H:%M:%S')" >> $L
again=""
for k in "$@"; do one $k || again="$again $k"; done
for k in $again; do echo "rep$k 다시 시도 $(date '+%m-%d %H:%M:%S')" >> $L; one $k; done
echo "all done $(date '+%m-%d %H:%M:%S')" >> $L
