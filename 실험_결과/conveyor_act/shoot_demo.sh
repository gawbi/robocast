#!/bin/bash
# 발표용 장면을 물류 센터 꾸밈(--dress logistics)으로 찍는다. 이동 받침 위의 로봇팔, 시드 0의 첫 에피소드(여러 번 찍어 고르지 않는다).
#   bash results/conveyor_act/shoot_demo.sh [all|stills|clips|hd]
#   환경 변수
#     D        보여 줄 지연(제어 스텝 수, 1스텝 = 0.02초). 꼭 준다. 고르는 규칙은 results/README.md 의 "추종 집기 정책 실험" 설계에 있다
#     POLICY   정책 파일 (기본 results/conveyor_act/act_policy.pt)
#     HH       동작 묶음 길이 (기본 32)
#     SEED     시드 (기본 0)
#     V        결과 폴더 (기본 results/conveyor_act/video)
#     NAME     주면 그 이름의 장면 하나만 찍는다(check_scenes.py 가 다른 시드로 다시 찍을 때 쓴다)
#   lc_stills, lc_cover       정지 화면(세 각도와 표지용 각도, 1920x1080)
#   lc_delay*, lc_blackout_*  나란히 붙일 영상 여섯 편(1280x720). 제어 스텝마다 한 장(--every 1)이라 초당 25장으로 묶으면 0.5배속이다
#   lc_hd_*                   종합 시연 영상에 크게 쓰는 장면 두 편(1920x1080)
#   자막을 넣어 나란히 붙이는 것은 make_demo_clips.py, 종합 시연 영상은 make_demo_film.py 가 한다(DEMO_SET=logistics).
#   공장 꾸밈 판은 results/conveyor/shoot_demo.sh 다.
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
: "${D:?보여 줄 지연 스텝 수를 D 로 준다}"
POLICY=${POLICY:-results/conveyor_act/act_policy.pt}
HH=${HH:-32}
SEED=${SEED:-0}
V=${V:-results/conveyor_act/video}
mkdir -p $V
C="--headless --policy $POLICY --chunk_H $HH --seed $SEED --dress logistics --fmt jpg"
run() { name=$1; shift; if [ -n "$NAME" ] && [ "$NAME" != "$name" ]; then return 0; fi; rm -rf $V/$name; timeout -k 10 1800 $PY -u render_conveyor.py $C "$@" --out $V/$name > $V/$name.log 2>&1; grep "RENDER\] \(delay\|blackout\)" $V/$name.log; }
only=${1:-all}
if [ $only = all ] || [ $only = stills ]; then
  run lc_stills --cam fwide fhero fback --delay $D --assume true --stills 20 40 60 70 90 130 --res 1920 1080 --fmt png
  # 표지에 맞춘 각도(로봇이 화면 오른쪽에 온다)
  run lc_cover --cam_def cover1=-1.80,2.56,0.72,0.585,0.053,0.16,30 cover2=-2.02,2.83,0.78,0.60,0.07,0.16,30 cover3=-1.65,2.75,0.45,0.60,0.05,0.25,28 \
      --cam cover1 cover2 cover3 --delay $D --assume true --stills 60 110 --res 1920 1080 --fmt png
fi
if [ $only = all ] || [ $only = clips ]; then
  run lc_delay_unknown --cam fhero --delay $D --assume 0 --every 1
  run lc_delay0 --cam fhero --delay 0 --assume 0 --every 1 --steps 200
  run lc_delay_known --cam fhero --delay $D --assume true --every 1 --steps 200
  for a in brake local:2:25 fore:2:25:50; do
    run lc_blackout_${a%%:*} --cam fhero --blackout 100 --onset 10 --arm $a --no_overlay --every 1
  done
fi
if [ $only = all ] || [ $only = hd ]; then
  run lc_hd_delay0 --cam fwide fhero --delay 0 --assume 0 --every 1 --steps 200 --res 1920 1080
  run lc_hd_delay_unknown --cam fhero --delay $D --assume 0 --every 1 --res 1920 1080
fi
echo done $(date +%H:%M:%S)
