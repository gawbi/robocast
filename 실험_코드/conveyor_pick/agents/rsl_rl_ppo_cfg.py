"""컨베이어 집기 과제의 PPO 설정. Isaac Lab 의 큐브 들기 설정을 그대로 쓰고 이름과 반복 횟수만 바꾼다."""
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg


@configclass
class ConveyorPickPPORunnerCfg(LiftCubePPORunnerCfg):
    max_iterations = 2000
    experiment_name = "franka_conveyor_pick"
