#!/bin/bash
# 발표용 장면을 찍는다: 공장 꾸밈(--dress factory), 이동 받침 위의 로봇팔, 동작 묶음 정책, 시드 0의 첫 에피소드 (여러 번 찍어 고르지 않는다)
#   line_stills, line_cover   정지 화면(세 각도와 표지용 각도, 1920x1080)
#   line_delay*, line_blackout_*   나란히 붙일 영상 여섯 편(1280x720). 제어 스텝마다 한 장(--every 1)이라 초당 25장으로 묶으면 0.5배속이다
#   line_hd_*              종합 시연 영상에 크게 쓰는 장면 두 편(1920x1080)
#   자막을 넣어 나란히 붙이는 것은 make_demo_clips.py, 종합 시연 영상은 make_demo_film.py 가 한다.
#   2026-12-07 오후까지의 빈 창고 판(m_* 폴더, 지웠다)은 --dress 를 주지 않고 --cam mwide 로 찍은 것이다.
cd ~/Desktop/idea
export OMNI_KIT_ACCEPT_EULA=YES
PY=~/isaaclab_ws/venv/bin/python
V=results/conveyor/video
C="--headless --policy results/conveyor/chunk_policy.pt --chunk_H 16 --seed 0 --dress factory --fmt jpg"
run() { name=$1; shift; rm -rf $V/$name; timeout -k 10 1800 $PY -u render_conveyor.py $C "$@" --out $V/$name > $V/$name.log 2>&1; grep "RENDER\] \(delay\|blackout\)" $V/$name.log; }
only=${1:-all}
if [ $only = all ] || [ $only = stills ]; then
  run line_stills --cam fwide fhero fback --delay 2 --assume true --stills 16 20 24 28 46 60 --res 1920 1080 --fmt png
  # 표지에 맞춘 각도(로봇이 화면 오른쪽에 온다). 표지 그림은 frames_cover2/f0000.png 의 가로 262~1552 구간이다
  run line_cover --cam_def cover1=-1.80,2.56,0.72,0.585,0.053,0.16,30 cover2=-2.02,2.83,0.78,0.60,0.07,0.16,30 cover3=-1.65,2.75,0.45,0.60,0.05,0.25,28 \
      --cam cover1 cover2 cover3 --delay 2 --assume true --stills 24 46 --res 1920 1080 --fmt png
fi
if [ $only = all ] || [ $only = clips ]; then
  run line_delay40_unknown --cam fhero --delay 2 --assume 0 --every 1
  run line_delay0 --cam fhero --delay 0 --assume 0 --every 1 --steps 150
  run line_delay40_known --cam fhero --delay 2 --assume true --every 1 --steps 150
  for a in brake local:2:25 fore:2:25:50; do
    run line_blackout_${a%%:*} --cam fhero --blackout 100 --onset 10 --arm $a --no_overlay --every 1 --steps 200
  done
fi
if [ $only = all ] || [ $only = hd ]; then
  run line_hd_delay0 --cam fwide fhero --delay 0 --assume 0 --every 1 --steps 100 --res 1920 1080
  run line_hd_delay40_unknown --cam fhero --delay 2 --assume 0 --every 1 --res 1920 1080
fi
echo done $(date +%H:%M:%S)
