"""home_reset.py v2 (CJ 2026-11-25) - start a share of the episodes with the arm at the robot's HOME (boot) pose.

Kept on the laptop as home_reset_v2.py. On SCC it is installed as landerpi_reach/home_reset.py in
users/<you>/camrl/task_r6h2 (v1 stays untouched in task_r6h). Off unless LP_HOME_P > 0, then cfg_lift.py adds the reset event.

  LP_HOME_P      share of the resets that start at home (0 = off = r6's task, 1 = every episode)
  LP_HOME_POSE   joint2,joint3,joint4 in rad relative to straight-up. Default 0.963,-1.550,-1.676 = servo pulses 730, 130, 100
                 ((pulse - 500) / 238.73), the pose the real LanderPi boots into and find_near_cube starts r6 from.
  LP_HOME_NOISE  +- rad on every arm joint at a home start (default 0.05 = 12 pulses; joint1 and joint5 are 0 +- noise)

"Zero" stays straight-up: the default joint pose, the joint_pos_rel observation and the action offset are NOT changed, so r6's
weights keep their meaning. The event runs after reset_robot_joints (all arm joints to straight-up +-0.3 rad) and overwrites the
arm joints of the chosen envs through Isaac Lab's own reset_joints_by_offset.

v2 vs v1 (v1 crashed the home eval of job 8927949):
  - env_ids that arrive as a slice (the first reset of a run in this Isaac Lab) become env indices. v1 skipped that reset.
  - the check print reads one env's joints with plain Python numbers. v1 added the joint-id objects of three joints together and
    indexed a GPU tensor with the result. One out-of-bounds index was reported right there. That line is the suspected cause
    (not proven); the reset itself is unchanged.
  - an error inside the reset prints its traceback and stops the run.
"""
import os
import traceback

import torch
from isaaclab.managers import SceneEntityCfg

HOME_P = float(os.environ.get("LP_HOME_P", "0"))
HOME_POSE = tuple(float(v) for v in os.environ.get("LP_HOME_POSE", "0.963,-1.550,-1.676").split(","))
HOME_NOISE = float(os.environ.get("LP_HOME_NOISE", "0.05"))
assert len(HOME_POSE) == 3 and 0.0 <= HOME_P <= 1.0 and 0.0 <= HOME_NOISE <= 0.3, (HOME_P, HOME_POSE, HOME_NOISE)
if HOME_P > 0.0:
    print(f"[HOME] v2 on: share {HOME_P} of the resets start at joint2,3,4 = {HOME_POSE} rad +- {HOME_NOISE} "
          f"(joint1, joint5 = 0 +- {HOME_NOISE})", flush=True)

_STAT = [0, 0, 0]  # calls, envs reset, envs started at home


def params():
    return {
        "cfg_j2": SceneEntityCfg("robot", joint_names=["joint2"]),
        "cfg_j3": SceneEntityCfg("robot", joint_names=["joint3"]),
        "cfg_j4": SceneEntityCfg("robot", joint_names=["joint4"]),
        "cfg_j15": SceneEntityCfg("robot", joint_names=["joint1", "joint5"]),
    }


def _env_index(env, env_ids):
    """env indices as a 1-D tensor on the env device (accepts None, a slice, a tensor or a list)."""
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    if torch.is_tensor(env_ids):
        return env_ids
    return torch.as_tensor(env_ids, device=env.device, dtype=torch.long)


def _joint_list(cfg):
    """joint ids of a resolved SceneEntityCfg as plain Python ints (they may be a list, a tensor or another array type)."""
    j = cfg.joint_ids
    if isinstance(j, slice):
        raise TypeError(f"joint ids of {cfg.joint_names} are a slice ({j}), expected single joints")
    if hasattr(j, "tolist"):
        j = j.tolist()
    elif hasattr(j, "numpy"):
        j = j.numpy().tolist()
    return [int(v) for v in j]


def reset_home_mix(env, env_ids, cfg_j2, cfg_j3, cfg_j4, cfg_j15):
    """reset event: a random share HOME_P of the envs being reset gets the home pose."""
    import isaaclab.envs.mdp as il_mdp

    if _STAT[0] == 0:
        print(f"[HOME] first call: env_ids is {type(env_ids).__name__}, joint ids are {type(cfg_j2.joint_ids).__name__} "
              f"{cfg_j2.joint_ids} {cfg_j3.joint_ids} {cfg_j4.joint_ids} {cfg_j15.joint_ids}", flush=True)
    try:
        ids = _env_index(env, env_ids)
        n = int(ids.shape[0])
        sel = ids[torch.rand(n, device=ids.device) < HOME_P]
        m = int(sel.shape[0])
        if m:
            for cfg, q in ((cfg_j2, HOME_POSE[0]), (cfg_j3, HOME_POSE[1]), (cfg_j4, HOME_POSE[2])):
                il_mdp.reset_joints_by_offset(env, sel, position_range=(q - HOME_NOISE, q + HOME_NOISE),
                                              velocity_range=(0.0, 0.0), asset_cfg=cfg)
            il_mdp.reset_joints_by_offset(env, sel, position_range=(-HOME_NOISE, HOME_NOISE),
                                          velocity_range=(0.0, 0.0), asset_cfg=cfg_j15)
    except Exception:
        print("[HOME] ERROR inside the home reset:", flush=True)
        traceback.print_exc()
        raise
    _STAT[0] += 1
    _STAT[1] += n
    _STAT[2] += m
    if _STAT[0] in (1, 2, 3, 10, 100, 1000, 10000, 100000):
        extra = ""
        if m:
            try:
                e0 = int(sel[0].item())
                row = env.scene["robot"].data.joint_pos.torch[e0].detach().cpu().tolist()
                j234 = _joint_list(cfg_j2) + _joint_list(cfg_j3) + _joint_list(cfg_j4)
                extra = f" | joint2,3,4 of env {e0} now {[round(float(row[i]), 3) for i in j234]}"
            except Exception as e:  # noqa: BLE001  (the print is only a check, it must not stop the run)
                extra = f" | (read-back failed: {type(e).__name__}: {e})"
        print(f"[HOME] reset call {_STAT[0]}: {_STAT[2]} of {_STAT[1]} resets so far started at home "
              f"({_STAT[2] / max(1, _STAT[1]):.3f}){extra}", flush=True)
