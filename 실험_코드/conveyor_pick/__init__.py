"""컨베이어 집기 과제 등록. 이 폴더는 Isaac Lab 의 isaaclab_tasks 아래에 심볼릭 링크로 걸어 쓴다
(~/isaaclab_ws/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/conveyor_pick)."""
import gymnasium as gym

from . import agents

_KW = {"rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ConveyorPickPPORunnerCfg"}

gym.register(
    id="RoboCast-Conveyor-Pick-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.conveyor_env_cfg:FrankaConveyorPickEnvCfg", **_KW},
    disable_env_checker=True,
)
gym.register(
    id="RoboCast-Conveyor-Pick-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": f"{__name__}.conveyor_env_cfg:FrankaConveyorPickEnvCfg_PLAY", **_KW},
    disable_env_checker=True,
)
