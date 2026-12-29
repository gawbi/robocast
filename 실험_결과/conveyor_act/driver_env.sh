# 12월 8일 06시 49분에 우분투 자동 업데이트가 NVIDIA 사용자 공간 라이브러리만 580.196.07 로 올렸다(커널 모듈은 재부팅 전까지 580.178.04).
# 그 상태에서는 GPU 를 새로 여는 프로세스가 모두 실패한다. 재부팅하기 전까지만, 커널 모듈과 같은 버전의 라이브러리를
# ~/isaaclab_ws/driver_overlay_<버전>/ 에서 먼저 찾게 한다(옛 패키지 ~/irc2026/build/driver_580/archives/*.deb 를 dpkg-deb -x 로 푼 것. 시스템 파일은 건드리지 않는다).
# 커널 모듈과 시스템 라이브러리의 버전이 같으면(재부팅한 뒤) 아무것도 하지 않는다.   사용: . results/conveyor_act/driver_env.sh
KV=$(grep -o '[0-9]\+\.[0-9]\+\.[0-9]\+' /proc/driver/nvidia/version 2>/dev/null | head -1)
SV=$(ls /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.*.* 2>/dev/null | sed 's/.*libnvidia-ml\.so\.//' | head -1)
OV=$HOME/isaaclab_ws/driver_overlay_$KV/root/usr/lib/x86_64-linux-gnu
if [ -n "$KV" ] && [ "$KV" != "$SV" ] && [ -d "$OV" ]; then
  export LD_LIBRARY_PATH=$OV${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  echo "driver overlay: 커널 모듈 $KV, 시스템 라이브러리 $SV -> $OV 를 쓴다"
fi
