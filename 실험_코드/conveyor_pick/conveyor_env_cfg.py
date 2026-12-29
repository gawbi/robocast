"""컨베이어 집기 과제: 일정한 속도로 흘러가는 받침대 위의 부품을 집어 목표 위치로 옮긴다.

Isaac Lab 의 Franka 큐브 들기(Isaac-Lift-Cube-Franka-v0)를 그대로 두고 세 가지만 바꿨다.
  1. 큐브가 받침대(carrier) 위에 놓여 +y 방향으로 CARRIER_SPEED 로 흘러간다.
     받침대는 중력을 끈 무거운 강체이고, 물리 스텝마다 속도를 다시 넣어 등속으로 움직인다. 큐브는 마찰로 실려 간다.
     (운동학 물체의 목표 위치 지정은 GPU 물리에서 지원되지 않아 이렇게 했다.)
  2. 큐브가 들리지 않은 채 작업 구간의 끝(Y_END)을 지나면 실패로 끝난다(로봇 한 대가 맡는 구간을 벗어남).
  3. 큐브를 받침대에서 밀어 떨어뜨려도 실패로 끝난다(탁자에 떨어진 것을 천천히 집는 꼼수를 막는다).
  4. 들어 올림 판정 높이를 받침대 두께만큼 올렸다.
관측, 행동, 보상의 종류와 가중치, 목표 위치 명령, 제어 주기(20ms), 에피소드 길이(5초)는 같다.

숫자를 정한 근거(지연이나 끊김 실험을 돌리기 전에 정했다):
  - 작업 구간 y -0.35 ~ +0.35m: x 0.4~0.6m 에서 Franka 가 무리 없이 닿는 좌우 폭이다.
  - 속도 0.2 m/s: 컨베이어 추종 집기에 쓰이는 속도대의 낮은 쪽으로 잡았다. 구간을 지나는 데 2.75~3.5초가 걸린다.
"""
from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

CARRIER_SIZE = (0.20, 0.20, 0.02)  # 받침대 가로, 세로, 두께 (m)
CARRIER_GAP = 0.005  # 받침대 아랫면과 탁자 사이의 틈
CARRIER_TOP = CARRIER_SIZE[2] + CARRIER_GAP  # 받침대 윗면 높이 (탁자 윗면이 0)
CARRIER_MASS = 500.0  # kg, 부품이나 손가락에 밀리지 않게 무겁게
CARRIER_SPEED = 0.2  # m/s, +y 방향
X_RANGE = (0.4, 0.6)  # 부품이 놓이는 x (원래 과제와 같은 범위)
Y_START = (-0.35, -0.20)  # 부품이 구간에 들어오는 y
Y_END = 0.35  # 작업 구간의 끝
LIFT_HEIGHT = 0.04 + CARRIER_TOP  # 원래 과제의 들어 올림 판정(0.04m)을 받침대 높이만큼 올림
FELL_HEIGHT = CARRIER_TOP + 0.012  # 큐브 중심이 이보다 낮으면 받침대에서 떨어진 것 (받침대 위에서는 윗면 + 0.024)


class MovingCarrier(RigidObject):
    """일정한 속도로 움직이는 받침대. 물리 스텝마다 속도를 다시 넣고, 계획한 궤적에서 벗어난 만큼을 되돌린다."""

    cfg: "MovingCarrierCfg"

    def _initialize_impl(self):
        super()._initialize_impl()
        self._kin_target = self._data.root_link_pose_w.clone()  # (N, 7) 월드 좌표, 쿼터니언은 wxyz
        self._kin_vel = torch.tensor(self.cfg.velocity, device=self.device, dtype=torch.float32).repeat(self.num_instances, 1)
        self._phys_dt = sim_utils.SimulationContext.instance().get_physics_dt()

    def write_root_link_pose_to_sim(self, root_pose, env_ids=None):
        super().write_root_link_pose_to_sim(root_pose, env_ids)  # 리셋 때는 순간 이동
        self._kin_target[slice(None) if env_ids is None else env_ids] = root_pose

    def write_data_to_sim(self):
        super().write_data_to_sim()
        self._kin_target[:, :3] += self._kin_vel * self._phys_dt
        vel = torch.zeros(self.num_instances, 6, device=self.device)
        vel[:, :3] = self._kin_vel + 10.0 * (self._kin_target[:, :3] - self._data.root_link_pose_w[:, :3])
        self.write_root_velocity_to_sim(vel)


@configclass
class MovingCarrierCfg(RigidObjectCfg):
    class_type: type = MovingCarrier
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


def reset_carrier_and_part(
    env,
    env_ids: torch.Tensor,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    speed: float,
    carrier_cfg: SceneEntityCfg = SceneEntityCfg("carrier"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """받침대를 구간 입구의 무작위 위치에 놓고 부품을 그 위에 올린다. 부품은 받침대와 같은 속도로 시작한다."""
    carrier, obj = env.scene[carrier_cfg.name], env.scene[object_cfg.name]
    n = len(env_ids)
    x = math_utils.sample_uniform(x_range[0], x_range[1], (n,), env.device)
    y = math_utils.sample_uniform(y_range[0], y_range[1], (n,), env.device)
    org = env.scene.env_origins[env_ids]
    for asset in (carrier, obj):
        st = asset.data.default_root_state[env_ids].clone()
        st[:, 0] = org[:, 0] + x
        st[:, 1] = org[:, 1] + y
        st[:, 2] = org[:, 2] + st[:, 2]
        asset.write_root_pose_to_sim(st[:, :7], env_ids=env_ids)
    vel = torch.zeros(n, 6, device=env.device)
    vel[:, 1] = speed
    obj.write_root_velocity_to_sim(vel, env_ids=env_ids)


def part_left_work_zone(env, y_end: float, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """부품이 들리지 않은 채 작업 구간의 끝을 지났는가."""
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    return (p[:, 1] > y_end) & (p[:, 2] < minimal_height)


def part_fell_off_carrier(env, fell_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """부품이 받침대에서 떨어졌는가(중심 높이가 받침대 위에 놓인 높이보다 뚜렷이 낮다)."""
    p = env.scene[object_cfg.name].data.root_pos_w - env.scene.env_origins
    return p[:, 2] < fell_height


@configclass
class FrankaConveyorPickEnvCfg(FrankaCubeLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.carrier = MovingCarrierCfg(
            prim_path="{ENV_REGEX_NS}/Carrier",
            velocity=(0.0, CARRIER_SPEED, 0.0),
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, -0.3, CARRIER_TOP - CARRIER_SIZE[2] / 2]),
            spawn=sim_utils.CuboidCfg(
                size=CARRIER_SIZE,
                rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=False, disable_gravity=True),
                mass_props=sim_utils.MassPropertiesCfg(mass=CARRIER_MASS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.15, 0.22)),
            ),
        )
        self.scene.object.init_state.pos = [0.5, -0.3, CARRIER_TOP + 0.03]
        self.events.reset_object_position = EventTerm(
            func=reset_carrier_and_part,
            mode="reset",
            params={"x_range": X_RANGE, "y_range": Y_START, "speed": CARRIER_SPEED},
        )
        for term in (self.rewards.lifting_object, self.rewards.object_goal_tracking, self.rewards.object_goal_tracking_fine_grained):
            term.params["minimal_height"] = LIFT_HEIGHT
        self.terminations.part_left_zone = DoneTerm(
            func=part_left_work_zone, params={"y_end": Y_END, "minimal_height": LIFT_HEIGHT}
        )
        self.terminations.part_fell_off = DoneTerm(func=part_fell_off_carrier, params={"fell_height": FELL_HEIGHT})


@configclass
class FrankaConveyorPickEnvCfg_PLAY(FrankaConveyorPickEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
