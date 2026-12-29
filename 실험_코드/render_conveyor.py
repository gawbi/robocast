"""컨베이어 집기 실험 장면을 영상으로 찍는다 (본선 발표용).

실험 자체는 delay_sweep.py 와 같다(지연 주입, 청크 정책이 믿는 지연). 달라지는 것은 겉모습뿐이다.
  - 부품: 물리 형상은 과제 그대로 한 변 4.8cm 상자이고, 그 위에 NVIDIA 기어 모형(factory_gear_medium)을 같은 폭으로 줄여 겹쳐 보인다.
  - 받침대 아래에 롤러 컨베이어 모형(ConveyorBelt_A08)을 충돌 없이 놓는다. 원래의 탁자는 숨긴다(충돌은 그대로).
  - 로봇 아래에 이동 받침(Clearpath Ridgeback 모형)을, 배경에 창고를 놓는다. 작업 위치에 선 이동형 로봇팔의 모습이다.
    받침은 겉모습일 뿐이고 주행은 모사하지 않는다(팔의 뿌리는 과제 그대로 고정이다). 받침의 윗판(바닥에서 0.28m)에 팔이 바로
    얹히므로 보이는 바닥을 그만큼 올렸고, 컨베이어는 다리가 바닥에 묻혀 낮은 컨베이어로 보인다. --base stand 는 예전의 고정 기둥이다.
  - 겉모습으로 놓는 모형(컨베이어, 받침, 기둥, 창고)은 충돌, 강체, 관절을 모두 끈다(spawn_visual_only). 물리는 과제 그대로다.
  - --dress factory 는 빈 창고 대신 공장 현장처럼 꾸민다: 선반이 찬 창고(full_warehouse) 앞으로 라인을 길게 잇고, 과제의 받침대
    앞뒤로 같은 받침대가 줄지어 흐르고(상류에는 기어가 놓여 있고 하류는 빈 것), 로봇 짐칸의 부품 상자, 정차선, 팔레트, 제어반,
    옆 자리의 같은 로봇을 놓는다. 모두 겉모습이고 물리에는 없다. 같은 시드의 결과가 꾸밈 없는 것과 같아야 한다.
  - --dress logistics 는 같은 자리를 물류 센터의 피킹 구역으로 꾸민다(2026-12-07 밤, 공장 꾸밈이 "무슨 공장인지 모르겠다"는
    지적을 받아서 만들었다). 집는 물건은 기어가 아니라 작은 상품 상자다(물리 형상과 같은 한 변 4.8cm 상자에 택배 상자 무늬).
    상류의 받침대에는 여러 상품(과자 상자, 캔, 병, 택배 상자)이 하나씩 실려 오고, 짐칸의 상자에는 이미 담은 상품이 있다.
    굳은 채 서 있던 옆 자리의 로봇은 뺐다. 목표 지점(상품을 옮겨 놓을 자리)은 반지름 2cm 의 초록 공으로 보인다.
    result.json 에 목표 지점의 화면 좌표(goal_px)와 스텝별 궤적(trace)을 남겨, 합성할 때 표식과 그래프를 그릴 수 있게 한다.
환경 1개, 지정한 시드의 첫 에피소드를 그대로 찍는다(여러 번 찍어 고르지 않는다).

실행 예:
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u render_conveyor.py \
      --policy results/conveyor/policy.pt --headless --delay 0 --out results/conveyor/video/expert_d0

끊김 조건 (--blackout 을 주면 켜진다. 통신 모델과 로봇의 대응은 blackout_sweep.py 를 그대로 옮겼다)
  - 평소 왕복 지연은 1스텝이다. --onset 스텝에 보낸 요청까지 도착하고, 그 뒤 --blackout 스텝 동안 요청도 도착도 없다.
  - --arm 은 blackout_sweep.py 의 로봇과 같은 뜻이다.
      ride          받아 둔 동작 묶음을 끝까지 쓰고 마지막 동작을 유지한다 (대책 없음)
      brake         끊긴 것을 안 스텝의 관절 각도로 그 자리에 멈춘다. 연결이 돌아오면 재개
      local:D:W     내장 AI 로 넘긴다. 추론 한 번에 D스텝, 끊긴 뒤 깨우는 데 W스텝 (예보 없는 로봇)
      fore:D:W:T    예보를 끊김 T스텝 전에 받아 내장 AI 를 미리 깨운다. --miss 를 주면 예보가 놓친 끊김이 된다
    최종 실험의 값은 --blackout 100(2초), local:2:25, fore:2:25:50 이다.
  - --onset 은 고르는 값이다. 최종 실험(끊김 2초, 3,072회)에서 끊김이 시작된 스텝별 성공률은 이랬다.
      0~19스텝(집기 전):   그 자리에 멈춤 0%,  예보 없이 전환 14~56%, 예보 받고 전환 85~93%
      20~29스텝:           그 자리에 멈춤 69%, 예보 없이 전환 98%,   예보 받고 전환 99%
      30스텝부터(집은 뒤): 셋 다 98% 이상
    영상은 한 번의 예시일 뿐이다. 발표에 쓰는 숫자는 results/README.md 의 3,072회 결과에서 가져온다.
  - 화면 왼쪽 위에 통신 상태 딱지를 넣는다(--no_overlay 로 끈다). 주요 시점은 결과 폴더의 timeline.txt 에도 적는다.

끊김 실행 예 (같은 시드, 같은 --onset 으로 로봇만 바꿔 찍어 나란히 놓는다. 발표용 묶음은 results/conveyor/shoot_demo.sh):
  OMNI_KIT_ACCEPT_EULA=YES ~/isaaclab_ws/venv/bin/python -u render_conveyor.py --headless \
      --policy results/conveyor/chunk_policy.pt --chunk_H 16 --cam mwide --every 1 --steps 200 --no_overlay \
      --blackout 100 --onset 10 --arm brake --out results/conveyor/video/m_blackout_brake
  (예보 받은 로봇은 --arm fore:2:25:50 --out results/conveyor/video/m_blackout_fore)
"""
import argparse
import os
import shutil
import subprocess
from collections import deque

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="RoboCast-Conveyor-Pick-Franka-Play-v0")
p.add_argument("--policy", required=True)
p.add_argument("--delay", type=int, default=0, help="지연(제어 스텝 수, 1스텝=20ms)")
p.add_argument("--chunk_H", type=int, default=0, help="액션 청크 정책이면 청크 길이")
p.add_argument("--assume", default="true", help="청크 정책에서 로봇이 믿는 지연: true=실제와 같음, 0=모름, 정수=그 값")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--cam", nargs="+", default=["hero"], help="카메라 이름. 여럿 주면 같은 순간을 카메라마다 찍는다(둘째부터는 frames_이름/, video_이름.mp4)")
p.add_argument("--base", default="mobile", choices=["mobile", "stand"], help="로봇 아래의 겉모습: mobile=이동 받침, stand=고정 기둥")
p.add_argument("--res", type=int, nargs=2, default=[1280, 720])
p.add_argument("--every", type=int, default=2, help="몇 제어 스텝마다 한 장 찍을지 (2면 초당 25장)")
p.add_argument("--stills", type=int, nargs="*", default=[], help="주면 이 스텝들만 정지 화면으로 찍는다(영상 없음)")
p.add_argument("--fmt", default="png", choices=["png", "jpg"], help="장면을 저장하는 형식. jpg(품질 95)는 디스크를 5분의 1쯤만 쓴다")
p.add_argument("--settle", type=int, default=2, help="한 장 찍기 전에 렌더를 반복하는 횟수")
p.add_argument("--steps", type=int, default=0, help="주면 이 스텝까지만 찍는다(0 이면 에피소드 끝까지)")
p.add_argument("--hold", type=int, default=15, help="에피소드가 일찍 끝나면 마지막 장면을 몇 장 더 붙일지")
p.add_argument("--warehouse", default="Environments/Simple_Warehouse/warehouse_multiple_shelves.usd")
p.add_argument("--wh_xy", type=float, nargs=2, default=[-2.5, -4.0])
p.add_argument("--no_warehouse", action="store_true")
p.add_argument("--conveyor", default="Props/Conveyors/ConveyorBelt_A08.usd")
p.add_argument("--conv_x", type=float, default=0.74, help="컨베이어 중심선의 x")
p.add_argument("--dome", type=float, default=900.0)
p.add_argument("--plain", action="store_true", help="겉모습을 입히지 않고 과제 그대로 찍는다")
p.add_argument("--thresh", type=float, default=0.02)
p.add_argument("--blackout", type=int, default=0, help="끊김 길이(제어 스텝 수). 0 이면 끊김 없음, 100 이면 2초")
p.add_argument("--onset", type=int, default=10, help="끊김이 시작되는 스텝. 이 스텝에 보낸 요청까지는 도착한다")
p.add_argument("--arm", default="brake", help="끊김에 대한 대응: ride | brake | local:D:W | fore:D:W:T")
p.add_argument("--miss", action="store_true", help="fore 로봇의 예보가 이번 끊김을 놓친 경우를 찍는다")
p.add_argument("--no_overlay", action="store_true", help="끊김 영상에 통신 상태 딱지를 넣지 않는다")
p.add_argument("--dress", default="basic", choices=["basic", "factory", "logistics"],
               help="배경 꾸밈: basic=빈 창고에 컨베이어 한 대, factory=라인이 이어지고 기어가 줄지어 흘러오는 공장, "
                    "logistics=여러 상품이 줄지어 흘러오는 물류 센터의 피킹 구역(집는 것은 작은 상품 상자)")
p.add_argument("--pitch", type=float, default=0.6, help="공장 꾸밈에서 줄지어 흐르는 받침대 사이의 간격(m)")
p.add_argument("--cam_def", nargs="*", default=[], help="카메라를 명령줄에서 더한다: 이름=ex,ey,ez,tx,ty,tz[,초점거리]")
p.add_argument("--out", required=True, help="결과 폴더. frames/ 와 video.mp4 를 만든다")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_mul  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

ROLLER_TOP = 0.77  # 컨베이어 모형에서 롤러 윗면의 높이 (m)
CONV_Z = -(ROLLER_TOP + 0.003)  # 컨베이어 모형의 바닥 높이. 롤러 윗면이 받침대 아랫면(탁자 위 0.005m) 바로 아래에 오게 한다
STAND_H = 0.618  # 받침 기둥 모형의 높이
BASE_TOP = 0.28  # 이동 받침(Ridgeback) 모형에서 윗판의 높이
BASE_MOUNT_X = 0.30  # 이동 받침 모형에서 팔이 얹히는 자리(받침 중심에서 앞쪽으로)
BASE_ARM_PRIMS = ("panda_link", "panda_hand", "panda_leftfinger", "panda_rightfinger", "endeffector")  # 받침 모형에 딸린 팔(숨긴다)
GEAR_SCALE = (0.76, 0.76, 1.0)  # 지름 6.3cm 기어를 상자 폭 4.8cm 에 맞춘다
GEAR_CENTER = (0.0305, 0.0, 0.007)  # 기어 모형에서 축의 xy 와 바닥 높이
CUBE_HALF = 0.024

# 카메라 위치 (눈, 바라보는 점). 좌표는 로봇 받침대 기준이고 탁자 윗면이 z=0 이다.
CAMS = {
    "hero": ((1.55, -1.25, 0.62), (0.42, 0.05, 0.10)),
    "front": ((2.15, 0.05, 0.85), (0.30, 0.05, 0.20)),
    "front2": ((1.95, -0.45, 0.80), (0.30, 0.10, 0.20)),
    "down": ((1.30, -0.75, 1.05), (0.45, 0.05, 0.02)),
    "wide": ((2.60, -2.20, 1.10), (0.40, 0.10, 0.05)),
    "close": ((1.15, -0.70, 0.42), (0.48, 0.00, 0.10)),
    "mid": ((1.45, -0.55, 0.62), (0.38, 0.08, 0.16)),
    "macro": ((0.95, -0.62, 0.30), (0.50, -0.22, 0.04)),
    "near": ((1.28, -0.50, 0.52), (0.42, 0.06, 0.13)),
    "along": ((0.62, -1.70, 0.45), (0.50, 0.30, 0.05)),
    # 아래 셋은 로봇 쪽(컨베이어 하류)에서 본 각도다. 컨베이어 너머에서 보면 이동 받침이 컨베이어에 가려진다
    "mwide": ((-1.30, 2.20, 0.85), (0.15, -0.05, 0.12)),
    "mmid": ((-0.95, 1.65, 0.70), (0.22, -0.08, 0.14)),
    "mclose": ((-0.55, 1.20, 0.55), (0.38, -0.10, 0.12)),
    "mfront": ((-1.75, 0.95, 0.55), (0.20, -0.05, 0.10)),
    # 공장과 물류 꾸밈에 맞춘 각도. 셋째 값은 초점거리로 넣었지만 실제 화면에는 반영되지 않는다(project() 의 설명을 볼 것).
    # 지금의 구도는 기본 화각(가로 60도)에서 눈으로 보고 맞춘 것이므로 그대로 둔다
    "fwide": ((-2.30, 3.80, 0.95), (0.25, -0.25, 0.20), 35.0),   # 라인과 로봇 자리 전체
    "fhero": ((-1.25, 1.90, 0.60), (0.40, -0.10, 0.14), 30.0),   # 집는 손과 흘러오는 부품이 크게 보인다
    "fback": ((-3.20, 1.60, 0.60), (0.35, -0.02, 0.25), 50.0),   # 로봇 뒤에서, 선반과 지게차를 배경으로
}
for spec in args.cam_def:  # 셋째 값은 초점거리(기본 화면 카메라는 약 18, 값이 클수록 좁게 당겨 찍는다)
    cam_name, v = spec.split("=")
    v = [float(x) for x in v.split(",")]
    CAMS[cam_name] = (tuple(v[0:3]), tuple(v[3:6])) + ((v[6],) if len(v) > 6 else ())
LINE = args.dress in ("factory", "logistics")  # 라인을 길게 잇고 받침대가 줄지어 흐르는 꾸밈
LINE_MODULE = 2.719  # 컨베이어 모형(ConveyorBelt_A08) 한 대의 길이 (m)
WH_PROPS = "Environments/Simple_Warehouse/Props/"
YCB = "Props/YCB/Axis_Aligned/"
CARTON = (WH_PROPS + "SM_CardBoxB_01.usd", 2 * 0.024 / 0.5)  # 한 변 0.5m 택배 상자 모형을 물리 형상(4.8cm)에 맞춘다. 원점은 바닥 가운데
# 물류 꾸밈에서 상류의 받침대에 실려 오는 상품(겉모습): 모형, 배율, 받침대 윗면에서 모형 원점까지의 높이, 세우려고 x 축 둘레로 돌리는 각(도)
# (YCB 모형은 원점이 가운데이고 긴 쪽이 y 축이다. 캔은 세우고 상자와 병은 눕힌다)
STREAM_ITEMS = {
    "carton": (CARTON[0], CARTON[1], 0.0, 0.0),
    "cracker": (YCB + "003_cracker_box.usd", 1.0, 0.0359, 0.0),
    "soup": (YCB + "005_tomato_soup_can.usd", 1.0, 0.0509, 90.0),
    "parcel": (WH_PROPS + "SM_CardBoxD_01.usd", 0.40, 0.0, 0.0),
    "mustard": (YCB + "006_mustard_bottle.usd", 1.0, 0.0291, 0.0),
    "meat": (YCB + "010_potted_meat_can.usd", 1.0, 0.0418, 90.0),
    "sugar": (YCB + "004_sugar_box.usd", 1.0, 0.0226, 0.0),
}
STREAM_ORDER = ["cracker", "carton", "soup", "parcel", "carton", "mustard", "meat", "carton", "sugar"]  # 로봇에 가까운 것부터
STREAM_Y = (-7.85, 6.9)  # 공장 꾸밈에서 받침대가 보이는 구간(벽의 출구에서 라인 끝까지)

def spawn_visual_only(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """겉모습으로만 쓰는 모형을 불러온 뒤 그 안의 충돌과 강체 설정을 모두 끈다.

    2026-12-07 에 찾은 문제 때문에 둔다. 기어 모형을 표식(VisualizationMarkers)으로 올리면 강체 설정만 지워지고
    충돌 형상은 남는다. 그 충돌 형상이 부품(상자)과 겹쳐 에피소드 시작 직후 부품을 받침대 위에서 6cm 밀어냈고,
    시드에 따라 결과가 달라졌다(시드 1: 겉모습 없이는 40스텝에 성공, 기어를 입히면 실패).
    UsdFileCfg 의 collision_props 도 인스턴스로 묶인 하위 부품에는 닿지 않으므로, 인스턴스를 풀고 prim 마다 직접 끈다.
    확인: 같은 시드에서 겉모습을 입힌 결과와 --plain 결과가 같아야 한다.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    n_inst = n_col = n_body = n_joint = 0
    while True:  # 인스턴스 안에 인스턴스가 있을 수 있어 더 없을 때까지 푼다
        inst = [q for q in Usd.PrimRange(prim) if q.IsInstance()]
        if not inst:
            break
        for q in inst:
            q.SetInstanceable(False)
        n_inst += len(inst)
    for q in Usd.PrimRange(prim):
        if q.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr().Set(False)
            n_col += 1
        if q.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(q).CreateRigidBodyEnabledAttr().Set(False)
            n_body += 1
    for q in [q for q in Usd.PrimRange(prim) if q.IsA(UsdPhysics.Joint)]:  # 로봇 모형이면 관절과 다관절 뿌리가 있다
        q.SetActive(False)
        n_joint += 1
    for q in Usd.PrimRange(prim):
        if q.HasAPI(UsdPhysics.ArticulationRootAPI):
            q.RemoveAPI(UsdPhysics.ArticulationRootAPI)
            q.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
            assert not q.HasAPI(UsdPhysics.ArticulationRootAPI), q.GetPath()
            n_joint += 1
    print(f"[RENDER] 겉모습 전용 {prim_path}: 인스턴스 {n_inst}개를 풀고 충돌 {n_col}개, 강체 {n_body}개, 관절과 다관절 뿌리 {n_joint}개를 껐다",
          flush=True)
    return prim


def spawn_mobile_base(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """이동 받침 모형(받침과 팔이 한 몸인 Ridgeback Franka)에서 받침만 보이게 한다. 팔은 과제의 로봇이 대신한다."""
    from pxr import UsdGeom

    prim = spawn_visual_only(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    hidden = [c.GetName() for c in prim.GetChildren() if c.GetName().startswith(BASE_ARM_PRIMS)]
    for name in hidden:
        UsdGeom.Imageable(prim.GetChild(name)).MakeInvisible()
    print(f"[RENDER] 이동 받침: 딸린 팔 {len(hidden)}개 부품을 숨겼다", flush=True)
    return prim


# 창고 모형의 통로에 흩어져 있는 물건(쓰러진 통, 찢어진 상자, 미끄럼 주의 표지). 사고 현장처럼 보여서 숨긴다
WH_CLUTTER = ("S_TrafficCone", "S_WetFloorSign", "SM_BarelPlastic_C", "SM_BottlePlasticD", "SM_BucketPlastic_B", "SM_CardBoxA",
              "SM_CardBoxB", "SM_CardBoxD", "SM_CratePlasticNote_B", "SM_CratePlastic_D", "SM_CratePlastic_E", "SM_PushcartA", "SM_Paper")


def spawn_warehouse(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import UsdGeom

    prim = spawn_visual_only(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    hidden = [c for c in prim.GetChildren() if c.GetName().startswith(WH_CLUTTER)]
    for c in hidden:
        UsdGeom.Imageable(c).MakeInvisible()
    print(f"[RENDER] 창고: 통로에 흩어진 물건 {len(hidden)}개를 숨겼다", flush=True)
    return prim


def visual_usd(path, **kw):
    cfg = sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/{path}", **kw)
    cfg.func = spawn_visual_only
    return cfg


def prop(name, cfg, pos, yaw=0.0):
    """겉모습 전용 소품 하나를 장면에 더한다. yaw 는 z 축 둘레의 각도(도)."""
    hq = math.radians(yaw) / 2
    setattr(env_cfg.scene, "dress_" + name.lower(), AssetBaseCfg(
        prim_path=f"/World/Dress{name}", spawn=cfg,
        init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(pos), rot=(math.cos(hq), 0.0, 0.0, math.sin(hq)))))


def paint(color, rough=0.6, metal=0.0, glow=None):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=rough, metallic=metal, emissive_color=glow or (0.0, 0.0, 0.0))


def dress_factory(floor_z):
    """공장 꾸밈. 모두 겉모습이고 충돌과 강체가 없다(물리는 과제 그대로다).

    좌표는 로봇 뿌리가 원점, 부품은 +y 로 흐른다. 보이는 바닥은 floor_z 다.
      - 창고(full_warehouse): 선반 줄이 +x 로 뻗고 선반 머리가 x=3.0 에 온다. 라인은 선반 머리 앞을 지나간다.
        창고의 옆벽이 y=-8.06 에 오고, 라인은 그 벽의 출구에서 나온다.
      - 라인: 같은 컨베이어 모듈을 상류로 셋, 하류로 둘 잇는다.
      - 로봇 자리: 바닥의 노란 정차선, 짐칸의 부품 상자, 옆의 팔레트와 상자, 제어반과 신호등.
    """
    wh = "Environments/Simple_Warehouse/"
    wcfg = visual_usd(wh + "full_warehouse.usd")
    wcfg.func = spawn_warehouse
    prop("Warehouse", wcfg, (-5.7, -2.6, floor_z), yaw=-90)
    for i, k in enumerate((-3, -2, -1, 1, 2)):
        prop(f"Line{i}", visual_usd(args.conveyor), (args.conv_x, 1.55 + k * LINE_MODULE, CONV_Z), yaw=90)
    # 벽의 출구: 어두운 통로와 노란 틀
    dark, yellow = paint((0.02, 0.02, 0.02), rough=0.9), paint((0.93, 0.70, 0.04), rough=0.5)
    prop("PortalHole", sim_utils.CuboidCfg(size=(1.50, 0.40, 1.00), visual_material=dark), (args.conv_x, -7.93, floor_z + 0.50))
    prop("PortalTop", sim_utils.CuboidCfg(size=(1.74, 0.44, 0.12), visual_material=yellow), (args.conv_x, -7.93, floor_z + 1.06))
    for i, sx in enumerate((-0.81, 0.81)):
        prop(f"PortalSide{i}", sim_utils.CuboidCfg(size=(0.12, 0.44, 1.12), visual_material=yellow), (args.conv_x + sx, -7.93, floor_z + 0.56))

    def tape(name, x0, x1, y0, y1):
        prop(name, sim_utils.CuboidCfg(size=(x1 - x0, y1 - y0, 0.004), visual_material=yellow), ((x0 + x1) / 2, (y0 + y1) / 2, floor_z + 0.002))

    for i, y in enumerate((0.0, -3.3)):  # 로봇 정차 자리 둘(둘째는 상류의 다음 자리)
        tape(f"Dock{i}a", -1.02, 0.15, y - 0.66, y - 0.59)
        tape(f"Dock{i}b", -1.02, 0.15, y + 0.59, y + 0.66)
        tape(f"Dock{i}c", -1.02, -0.95, y - 0.66, y + 0.66)
    tape("Lane", -2.10, -2.02, -7.8, 7.0)  # 통로 경계선
    if args.dress == "factory":  # 상류의 다음 자리에 선 같은 로봇(멈춰 있다). 물류 꾸밈에서는 굳은 로봇이 어색해 뺐다(빈 자리로 둔다)
        prop("Robot2", visual_usd("Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"), (-BASE_MOUNT_X, -3.3, floor_z))
    # 짐칸의 부품 상자
    prop("DeckBin", visual_usd("Props/KLT_Bin/small_KLT_visual.usd", visual_material=paint((0.08, 0.24, 0.55), rough=0.45)), (-0.52, 0.0, 0.0735))
    # 팔레트와 상자
    prop("Pallet", visual_usd(wh + "Props/SM_PaletteA_01.usd"), (-1.20, -1.70, floor_z))
    for i, (cx, cy, cz) in enumerate(((-1.51, -1.95, 0.0), (-1.51, -1.45, 0.0), (-0.89, -1.95, 0.0), (-0.89, -1.45, 0.0),
                                      (-1.51, -1.95, 0.435), (-0.89, -1.95, 0.435))):
        prop(f"Crate{i}", visual_usd(wh + "Props/SM_CratePlastic_A_01.usd"), (cx, cy, floor_z + 0.211 + cz))
    # 제어반과 신호등(초록만 켜져 있다)
    prop("Cabinet", visual_usd(wh + "Props/SM_FuseBox_01.usd"), (0.14, -5.0, floor_z), yaw=180)
    top = floor_z + 1.711
    prop("LampPole", sim_utils.CylinderCfg(radius=0.012, height=0.12, visual_material=paint((0.6, 0.6, 0.62), rough=0.3, metal=0.8)), (-0.07, -5.0, top + 0.06))
    for i, (col, glow) in enumerate((((0.05, 0.75, 0.20), (0.02, 0.60, 0.12)), ((0.55, 0.38, 0.03), None), ((0.50, 0.05, 0.04), None))):
        prop(f"Lamp{i}", sim_utils.CylinderCfg(radius=0.03, height=0.055, visual_material=paint(col, rough=0.3, glow=glow)),
             (-0.07, -5.0, top + 0.12 + 0.0275 + i * 0.057))
    # 선반 앞 통로의 운반 로봇과 바닥 줄무늬
    prop("Amr", visual_usd("Robots/Idealworks/iwhub/iw_hub.usd"), (2.15, -2.4, floor_z + 0.081), yaw=90)
    for i, y in enumerate((-8.0, -4.0, 0.0, 4.0)):
        prop(f"Stripe{i}", visual_usd(wh + "Props/SM_FloorDecal_StripeFull_4m.usd"), (1.72, y, floor_z + 0.003), yaw=90)


env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
env_cfg.seed = args.seed
env_cfg.viewer.origin_type = "world"
env_cfg.viewer.eye, env_cfg.viewer.lookat = CAMS[args.cam[0]][:2]
env_cfg.viewer.resolution = tuple(args.res)
env_cfg.commands.object_pose.debug_vis = False
env_cfg.scene.light.spawn.intensity = args.dome
if not args.plain:
    env_cfg.scene.carrier.spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.30, 0.32, 0.35), metallic=0.35, roughness=0.5)
    h = math.radians(90.0) / 2
    env_cfg.scene.conveyor_vis = AssetBaseCfg(
        prim_path="/World/ConveyorVis",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(args.conv_x, 1.55, CONV_Z), rot=(math.cos(h), 0.0, 0.0, math.sin(h))),
        spawn=visual_usd(args.conveyor),
    )
    if args.base == "mobile":
        # 이동 받침의 윗판에 팔의 뿌리(원점)가 바로 얹힌다. 보이는 바닥은 받침의 바퀴 높이로 올리고, 컨베이어는 다리가 바닥 아래로
        # 묻혀 낮은 컨베이어로 보인다(롤러 윗면의 높이는 그대로다)
        floor_z = -BASE_TOP
        base_cfg = visual_usd("Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd")
        base_cfg.func = spawn_mobile_base
        env_cfg.scene.mobile_base_vis = AssetBaseCfg(
            prim_path="/World/MobileBaseVis",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(-BASE_MOUNT_X, 0.0, floor_z)),
            spawn=base_cfg,
        )
    else:
        floor_z = CONV_Z
        env_cfg.scene.stand_vis = AssetBaseCfg(  # 기둥 모형은 윗면이 원점이고 아래로 STAND_H 만큼 내려간다
            prim_path="/World/StandVis",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
            spawn=visual_usd("Props/Mounts/Stand/stand_instanceable.usd", scale=(1.0, 1.0, -floor_z / STAND_H)),
        )
    if LINE:
        dress_factory(floor_z)
    elif not args.no_warehouse:
        env_cfg.scene.warehouse = AssetBaseCfg(
            prim_path="/World/Warehouse",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(args.wh_xy[0], args.wh_xy[1], floor_z)),
            spawn=visual_usd(args.warehouse),
        )
env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
e = env.unwrapped
policy = torch.jit.load(args.policy, map_location=e.device).eval()
frames_dir = os.path.join(args.out, "frames")
os.makedirs(frames_dir, exist_ok=True)

import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

stage = omni.usd.get_context().get_stage()
view_cam = UsdGeom.Camera(stage.GetPrimAtPath(env_cfg.viewer.cam_prim_path))
base_focal = view_cam.GetFocalLengthAttr().Get()
gear_marker = None
if not args.plain:
    for path in ("/World/GroundPlane", "/World/envs/env_0/Table", "/World/envs/env_0/Object"):
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            UsdGeom.Imageable(prim).MakeInvisible()  # 겉모습만 숨긴다 (충돌은 그대로)
    if args.dress == "logistics":  # 작은 상품 상자. 물리 형상과 같은 크기의 상자에 택배 상자 무늬를 입힌 것이다
        gear_marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/GearPart", markers={"carton": visual_usd(CARTON[0], scale=(CARTON[1],) * 3)}))
        gear_off = torch.tensor([[0.0, 0.0, -CUBE_HALF]], device=e.device)
    else:
        gear_marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/GearPart",
            markers={"gear": visual_usd(
                "Props/Factory/gear_assets/factory_gear_medium/factory_gear_medium.usd", scale=GEAR_SCALE,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.86, 0.66, 0.26), metallic=0.55, roughness=0.38))}))
        gear_off = torch.tensor([[-GEAR_CENTER[0] * GEAR_SCALE[0], -GEAR_CENTER[1] * GEAR_SCALE[1],
                                  -CUBE_HALF - GEAR_CENTER[2] * GEAR_SCALE[2]]], device=e.device)


plate_marker = stream_marker = None
if not args.plain and LINE:
    # 줄지어 흐르는 받침대(겉모습). 과제의 받침대와 같은 크기와 색이다
    plate_marker = VisualizationMarkers(VisualizationMarkersCfg(
        prim_path="/Visuals/StreamPlates",
        markers={"plate": sim_utils.CuboidCfg(size=(0.20, 0.20, 0.02), visual_material=env_cfg.scene.carrier.spawn.visual_material)}))
    # 짐칸 상자 안에 놓인 기어(이미 집은 것처럼 보이는 겉모습): (축의 x, y, 바닥의 z, 돌린 각)
    BIN_GEARS = [(-0.560, -0.085, 0.012, 0.4), (-0.490, -0.030, 0.012, 2.1), (-0.555, 0.040, 0.012, 3.9), (-0.488, 0.095, 0.012, 5.2)]
    if args.dress == "logistics":
        stream_marker = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/StreamItems",
            markers={name: visual_usd(path, scale=(sc,) * 3) for name, (path, sc, _, _) in STREAM_ITEMS.items()}))
        STREAM_INDEX = {name: i for i, name in enumerate(STREAM_ITEMS)}


def yaw_quat(a):
    return torch.tensor([[math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]], device=e.device)


def place_gear():
    """기어 모형을 상자(물리 형상)의 자세에 맞춘다. 기어의 축이 상자 중심, 바닥이 상자 바닥에 오게 한다.

    공장 꾸밈에서는 과제의 받침대 앞뒤로 같은 간격의 받침대를 줄지어 보인다. 과제의 받침대와 같은 속도로 흐르고,
    상류의 것에는 기어가 놓여 있고 하류의 것은 비어 있다(이미 집어 간 자리). 모두 겉모습이고 물리에는 없다.
    """
    if gear_marker is None:
        return
    obj = e.scene["object"]
    pos, quat = obj.data.root_pos_w[:1], obj.data.root_quat_w[:1]
    tr, qs = [pos + quat_apply(quat, gear_off)], [quat]
    if plate_marker is not None:
        c = e.scene["carrier"].data.root_pos_w[:1]
        ks = [k for k in range(-60, 60) if k and STREAM_Y[0] <= float(c[0, 1]) + k * args.pitch <= STREAM_Y[1]]
        shift = torch.tensor([[0.0, k * args.pitch, 0.0] for k in ks], device=e.device)
        plate_marker.visualize(translations=c + shift)
        up = torch.tensor([[0.0, 0.0, 0.01 + CUBE_HALF]], device=e.device)  # 받침대 중심에서 그 위에 놓인 상자의 중심까지
        if stream_marker is not None:  # 물류 꾸밈: 상류의 받침대마다 다른 상품을 하나씩 싣는다
            s_tr, s_q, s_i = [], [], []
            for k, sh in zip(ks, shift):
                if k < 0:
                    name = STREAM_ORDER[(-k - 1) % len(STREAM_ORDER)]
                    _, _, z0, tilt = STREAM_ITEMS[name]
                    ht = math.radians(tilt) / 2
                    s_tr.append(c + sh + torch.tensor([[0.0, 0.0, 0.01 + z0]], device=e.device))
                    s_q.append(quat_mul(yaw_quat(0.45 * math.sin(k * 2.4)), torch.tensor([[math.cos(ht), math.sin(ht), 0.0, 0.0]], device=e.device)))
                    s_i.append(STREAM_INDEX[name])
            if s_tr:
                stream_marker.visualize(translations=torch.cat(s_tr), orientations=torch.cat(s_q),
                                        marker_indices=torch.tensor(s_i, device=e.device))
        for k, sh in zip(ks, shift):
            if k < 0 and stream_marker is None:
                qk = yaw_quat(k * 2.4)
                tr.append(c + sh + up + quat_apply(qk, gear_off))
                qs.append(qk)
        for ax, ay, zb, a in BIN_GEARS:
            qk = yaw_quat(a)
            tr.append(torch.tensor([[ax, ay, zb + CUBE_HALF]], device=e.device) + quat_apply(qk, gear_off))
            qs.append(qk)
    gear_marker.visualize(translations=torch.cat(tr), orientations=torch.cat(qs))


def set_cam(name):
    """카메라의 자리와 초점거리를 맞춘다."""
    e.sim.set_camera_view(eye=CAMS[name][0], target=CAMS[name][1])
    view_cam.GetFocalLengthAttr().Set(CAMS[name][2] if len(CAMS[name]) > 2 else base_focal)


def project(pt, name):
    """세계 좌표의 점이 카메라 name 의 화면에서 찍히는 자리(픽셀). 화면은 가로 구경에 맞춰진다고 본다."""
    eye, tgt = torch.tensor(CAMS[name][0]), torch.tensor(CAMS[name][1])
    f = (tgt - eye) / torch.norm(tgt - eye)
    r = torch.linalg.cross(f, torch.tensor([0.0, 0.0, 1.0]))
    r = r / torch.norm(r)
    u = torch.linalg.cross(r, f)
    d = torch.as_tensor(pt, dtype=torch.float32).cpu() - eye
    x, y, z = float(d @ r), float(d @ u), float(d @ f)
    # 실제로 그려지는 화각을 쓴다. 2026-12-07 밤에 확인한 것: CAMS 의 셋째 값(초점거리)을 속성에 넣어도 화면 카메라는
    # 세션 레이어의 값(약 18.1, 가로 화각 60도)으로 그려진다. 그래서 속성에 넣은 값이 아니라 읽어 온 값으로 계산한다.
    k = view_cam.GetFocalLengthAttr().Get() / (view_cam.GetHorizontalApertureAttr().Get() / 2)
    W, Hh = args.res
    return [round((k * x / z + 1) / 2 * W, 1), round((1 - k * (W / Hh) * y / z) / 2 * Hh, 1)]


def goal_pos_w():
    robot = e.scene["robot"]
    cmd = e.command_manager.get_command("object_pose")
    g, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
    return g


def parse_arm(s):
    parts = s.split(":")
    kind = parts[0]
    assert kind in ("ride", "brake", "local", "fore"), s
    D = int(parts[1]) if len(parts) > 1 else 0
    W = int(parts[2]) if len(parts) > 2 else 0
    T = int(parts[3]) if len(parts) > 3 else 0
    assert kind in ("ride", "brake") or 1 <= D < args.chunk_H, s
    assert (kind == "fore") == (len(parts) == 4), s
    return kind, D, W, T


n_saved = 0
font = None
if args.blackout and not args.no_overlay:
    try:  # 딱지 글꼴. 못 찾으면 딱지 없이 찍는다
        ff, fi = subprocess.run(["fc-match", "-f", "%{file}|%{index}", "Noto Sans CJK KR:bold"], capture_output=True, text=True,
                                check=True).stdout.split("|")
        font = ImageFont.truetype(ff, round(26 * args.res[1] / 720), index=int(fi))
    except Exception as err:  # noqa: BLE001
        print(f"[RENDER] 딱지 글꼴을 못 찾아 딱지 없이 찍는다: {err}", flush=True)
CHIP = {"white": ((255, 255, 255), (17, 17, 17)), "black": ((11, 11, 11), (255, 255, 255)), "blue": ((36, 88, 242), (255, 255, 255))}


def stamp(img, chips):
    """왼쪽 위에 딱지를 나란히 그린다. chips 는 (글, 색 이름)의 목록."""
    d = ImageDraw.Draw(img)
    k = args.res[1] / 720
    x, y, pad_x, pad_y = round(32 * k), round(28 * k), round(16 * k), round(9 * k)
    for text, style in chips:
        bg, fg = CHIP[style]
        l, t, r, b = d.textbbox((0, 0), text, font=font)
        w, h = r - l, font.size
        d.rectangle([x, y, x + w + 2 * pad_x, y + h + 2 * pad_y], fill=bg, outline=(17, 17, 17), width=max(1, round(2 * k)))
        d.text((x + pad_x - l, y + pad_y - round(0.28 * h)), text, font=font, fill=fg)
        x += w + 2 * pad_x + round(8 * k)
    return img


def cam_dir(i):
    return frames_dir if i == 0 else os.path.join(args.out, f"frames_{args.cam[i]}")


def shoot(chips=None):
    global n_saved
    place_gear()
    for i, name in enumerate(args.cam):
        if len(args.cam) > 1:  # 카메라를 옮긴 직후에는 잔상이 남으므로 더 여러 번 그린다
            set_cam(name)
        for _ in range(args.settle if len(args.cam) == 1 else max(args.settle, 8)):
            frame = e.render()
        img = Image.fromarray(frame)
        if chips and font is not None:
            img = stamp(img, chips)
        os.makedirs(cam_dir(i), exist_ok=True)
        img.save(os.path.join(cam_dir(i), f"f{n_saved:04d}.{args.fmt}"), **({"quality": 95} if args.fmt == "jpg" else {}))
    n_saved += 1


with torch.inference_mode():
    obs, _ = env.reset()
    set_cam(args.cam[0])
    goal = goal_pos_w().clone()
    obj = e.scene["object"]
    goal_marker = VisualizationMarkers(VisualizationMarkersCfg(
        prim_path="/Visuals/GoalSphere",
        markers={"goal": sim_utils.SphereCfg(radius=0.02 if args.dress == "logistics" else 0.012, visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.05, 0.85, 0.25), emissive_color=(0.02, 0.45, 0.12)))}))
    goal_marker.visualize(translations=goal)
    if args.dress == "factory":
        goal_marker.set_visibility(False)  # 공장 꾸밈에서는 공중의 목표 표식을 숨겼다(판정은 그대로다)
    goal_px = {name: project(goal[0], name) for name in args.cam}  # 물류 꾸밈에서는 표식(반지름 2cm = 성공 기준)을 보인다
    trace = {"obj": [], "ee": []}
    end_reason = []
    print(f"[RENDER] 목표 지점 {[round(float(v), 3) for v in goal[0]]} 화면 좌표 {goal_px} (그려지는 초점거리 "
          f"{view_cam.GetFocalLengthAttr().Get():.2f})", flush=True)
    place_gear()
    for _ in range(240):  # 렌더러 예열 (물리는 진행하지 않는다)
        e.render()
    act_dim = e.action_manager.total_action_dim
    H = args.chunk_H
    BL, onset = args.blackout, args.onset
    q = deque((torch.zeros(1, H, act_dim, device=e.device) if H else torch.zeros(1, act_dim, device=e.device)) for _ in range(args.delay))
    idx = None if not H else min(args.delay if args.assume == "true" else int(args.assume), H - 1)
    if BL:
        # 끊김 조건: blackout_sweep.py 의 run() 을 환경 1개로 옮긴 것이다 (--delay, --assume 은 쓰지 않는다)
        assert H, "끊김 조건은 동작 묶음 정책(--chunk_H)으로만 찍는다"
        kind, D, W, T = parse_arm(args.arm)
        told = kind == "fore" and not args.miss           # 예보가 이번 끊김을 알아챘는가
        w_ready = max(W - T, 0) if told else W             # 끊긴 뒤 내장 AI 가 첫 추론을 시작하기까지의 스텝
        robot = e.scene["robot"]
        arm = e.action_manager.get_term("arm_action")
        arm_ids, arm_dim = arm._joint_ids, arm.action_dim
        buf = torch.zeros(1, H, act_dim, device=e.device)  # 지금 쓰는 청크
        pending, loc_pending = buf.clone(), buf.clone()    # 엣지에 요청해 다음 스텝에 올 청크, 내장 AI 가 추론 중인 청크
        pend = has = frozen = on_local = False
        age, loc_eta = 0, -1
        hold_a = torch.zeros(1, act_dim, device=e.device)
        a_prev = torch.zeros(1, act_dim, device=e.device)
        marks = {}                                         # 주요 시점 (스텝)
    min_dist, ended, t_succ = float("inf"), None, -1
    for step in range(min(e.max_episode_length, args.steps) if args.steps else e.max_episode_length):
        chips = None
        if BL:
            # 1) 지난 스텝에 엣지로 보낸 요청의 청크가 도착한다
            if pend:
                buf, age, has, frozen = pending.clone(), 1, True, False
                if on_local:
                    marks.setdefault("엣지 AI 로 복귀", step)
                on_local = False
            # 2) 내장 추론이 끝난 청크. 지금 쓰는 것보다 새 관측으로 만든 것만 받는다
            if loc_eta == 0:
                if (not has) or age > D:
                    buf, age, has, frozen, on_local = loc_pending.clone(), D, True, False, True
                    marks.setdefault("내장 AI 의 첫 동작", step)
                loc_eta = -1
            # 3) 이번 스텝의 관측으로 만든 청크와 연결 상태
            chunk = policy(obs["policy"]).view(1, H, act_dim)
            is_down = onset < step <= onset + BL
            down_el = step - onset - 1                     # 끊긴 뒤 지난 스텝 (끊긴 첫 스텝이 0)
            if not is_down:
                pending = chunk.clone()
            pend = not is_down
            if kind in ("local", "fore") and is_down and down_el >= w_ready and loc_eta < 0:
                loc_pending, loc_eta = chunk.clone(), D
            # 4) 실행할 동작
            a = buf[:, min(age, H - 1)]
            if kind == "brake":
                if is_down and down_el == 0:               # 끊긴 것을 안 스텝의 관절 각도를 유지한다
                    qj = robot.data.joint_pos[:, arm_ids]
                    grav = robot.root_physx_view.get_gravity_compensation_forces()[:, arm_ids]
                    target = qj + grav / robot.data.joint_stiffness[:, arm_ids]
                    hold_a = a_prev.clone()
                    hold_a[:, :arm_dim] = (target - arm._offset) / arm._scale
                    frozen = True
                if frozen:
                    a = hold_a
            # 화면 딱지
            if is_down:
                marks.setdefault("끊김 시작", step)
                state = {"ride": "받아 둔 동작으로 버팀", "brake": "그 자리에 멈춤"}.get(kind) or ("내장 AI로 작업" if on_local else "내장 AI 깨우는 중")
                chips = [(f"통신 끊김 {(down_el + 1) * e.step_dt:.1f}초", "black"), (state, "white")]
            elif step > onset + BL:
                marks.setdefault("연결 복구", step)
                chips = [("통신 복구", "white")]
            elif told and step > onset - T:
                marks.setdefault("예보 수신", step)
                chips = [(f"예보 수신: {(onset + 1 - step) * e.step_dt:.1f}초 뒤 끊김", "blue")]
            else:
                chips = [("통신 연결", "white")]
        else:
            out = policy(obs["policy"]).clone()
            q.append(out.view(1, H, act_dim) if H else out)
            a = q.popleft()
            if H:
                a = a[:, idx]
        trace["obj"].append([round(float(v), 4) for v in obj.data.root_pos_w[0, :3]])
        trace["ee"].append([round(float(v), 4) for v in e.scene["ee_frame"].data.target_pos_w[0, 0]])
        dist = float(torch.norm(goal - obj.data.root_pos_w[:, :3], dim=1))
        min_dist = min(min_dist, dist)
        if t_succ < 0 and dist < args.thresh:
            t_succ = step
        if (step in args.stills) if args.stills else (step % args.every == 0):
            shoot(chips)
        obs, _, term, trunc, extras = env.step(a)
        if BL:
            age += 1
            loc_eta -= loc_eta > 0
            a_prev = a.clone()
        if bool(term | trunc):
            ended = (step + 1, bool(term))
            end_reason = [n for n in e.termination_manager.active_terms if bool(e.termination_manager.get_term(n)[0])]
            break
    n_real = n_saved
    if ended and not args.stills:
        for k in range(args.hold):  # 리셋된 뒤의 장면은 찍지 않고 마지막 장면을 잠깐 붙인다
            for i in range(len(args.cam)):
                shutil.copy(os.path.join(cam_dir(i), f"f{n_saved - 1 - k:04d}.{args.fmt}"), os.path.join(cam_dir(i), f"f{n_saved:04d}.{args.fmt}"))
            n_saved += 1

if BL:
    cond = f"blackout={BL * e.step_dt:.2f}s onset={onset} arm={args.arm}" + (" miss" if args.miss else "")
    lines = [f"조건: 끊김 {BL * e.step_dt:.2f}초, 시작 스텝 {onset}, 로봇 {args.arm}{' (예보가 놓침)' if args.miss else ''}, 시드 {args.seed}",
             f"결과: {'성공' if min_dist < args.thresh else '실패'} (목표까지 가장 가까웠던 거리 {min_dist:.3f}m"
             + (f", 처음 닿은 시각 {t_succ * e.step_dt:.2f}초)" if t_succ >= 0 else ")"),
             "주요 시점 (스텝, 초, 영상 프레임 번호):"]
    lines += [f"  {k}: {v}스텝, {v * e.step_dt:.2f}초, 프레임 {v // args.every}" for k, v in sorted(marks.items(), key=lambda kv: kv[1])]
    with open(os.path.join(args.out, "timeline.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[RENDER] " + " | ".join(lines), flush=True)
else:
    cond = f"delay={args.delay * e.step_dt * 1000:.0f}ms assume={args.assume}"
print(f"[RENDER] {cond} chunk_H={H} seed={args.seed} min_dist={min_dist:.3f}m success={min_dist < args.thresh} "
      f"t_succ={t_succ} ended={ended} frames={n_saved}", flush=True)
import json  # noqa: E402

with open(os.path.join(args.out, "result.json"), "w", encoding="utf-8") as f:  # 합성 스크립트(make_demo_clips.py)가 읽는다
    json.dump({"mode": "blackout" if BL else "delay", "delay_steps": args.delay, "assume": args.assume, "blackout_steps": BL,
               "onset": onset, "arm": args.arm if BL else None, "miss": args.miss, "seed": args.seed, "policy": args.policy,
               "success": min_dist < args.thresh, "min_dist": round(min_dist, 4), "t_succ": t_succ,
               "ended_step": ended[0] if ended else None, "terminated": ended[1] if ended else None,
               "every": args.every, "step_dt": e.step_dt, "frames": n_real, "frames_with_hold": n_saved, "stills": args.stills,
               "cams": args.cam, "base": args.base, "dress": args.dress, "fmt": args.fmt, "res": args.res, "marks": marks if BL else {},
               "end_reason": end_reason, "goal": [round(float(v), 4) for v in goal[0]], "goal_px": goal_px, "thresh": args.thresh,
               "trace": trace}, f, ensure_ascii=False)
if not args.stills and n_saved:
    fps = round(1.0 / (e.step_dt * args.every))
    for i, name in enumerate(args.cam):
        mp4 = os.path.join(args.out, "video.mp4" if i == 0 else f"video_{name}.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(cam_dir(i), "f%04d." + args.fmt),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", mp4], check=False)
        print(f"[RENDER] video {mp4} fps={fps}", flush=True)
env.close()
app.close()
