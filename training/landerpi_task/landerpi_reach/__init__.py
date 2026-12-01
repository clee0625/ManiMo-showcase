"""LanderPi task registration (Reach = L1, Lift = L2). Keep this module LIGHT: no isaaclab imports here."""
import gymnasium as gym

if "Isaac-Reach-LanderPi" not in gym.registry:
    gym.register(
        id="Isaac-Reach-LanderPi",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.cfg:LanderPiReachEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.cfg:LanderPiReachPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

if "Isaac-Lift-LanderPi" not in gym.registry:
    gym.register(
        id="Isaac-Lift-LanderPi",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.cfg_lift:LanderPiLiftEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.cfg_lift:LanderPiLiftPPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )


def register():
    """Optional hook for --external_callback landerpi_reach.register (registration already ran on import)."""
    return None
