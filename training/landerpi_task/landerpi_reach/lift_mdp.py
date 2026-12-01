"""LanderPi L2 (lift) MDP terms. v1.8 adds grasp_center (cylinders/boxes: TCP at the body middle along the axis), held_action_rate (calm arm actions while the object is held raised) and regrasp_open (small penalty for opening the jaws next to the object without having lifted it: aim to grasp at the first attempt, re-grasping stays possible). v1.6 adds BOXES (kind 6: rectangular cuboid, long side along local X, reported through object_lying like a lying cylinder) and CONES (kind 8, flag observation object_cone). v1.3 adds LYING cylinders (kind 5: axis horizontal, length 80-120 mm; env.lp_len), the observation object_lying (3 numbers: length/0.12, cos 2a, sin 2a of the cylinder axis in the robot frame) and the reward jaw_axis_alignment. v1.2 adds held_still (penalty on TCP speed while the object is held raised: stop wandering after the grasp). v1.1 adds the base-zone gate (env var LP_MIN_BASE_DIST, default 0 = off: lift_progress, lift_success and carry_up pay nothing while the object is closer than that to the robot base centre) and object_in_zone; v1.0 adds held_slip and drop_event (smoothness / no-slip / no-drop shaping; all v0.8 terms unchanged). Plain torch functions; Isaac Lab 3.0 data access pattern: asset.data.<field>.torch.
Quaternions are (x, y, z, w) in Isaac Lab 3.0. Everything here is read-only on the sim state (except the v2.5 reset / startup events).
v2.5 (TASK_187, all switches default OFF): LP_HOME reset pose (reset_joints_home), LP_YAWOBS cube yaw in object_lying (period 90 deg) + cube
jaw alignment, eggs (capsules, env.lp_egg) via LP_SET in cfg_lift.py (egg_props, lift_to_rest), LP_FRAG per-env jaw force cap (frag_jaw_limits),
crush reward + jaw_force_est, [CAM0] visibility at reset."""
from __future__ import annotations

import math
import os

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse

JAW_TRAVEL = 0.019  # m, URDF limit of each jaw
MIN_BASE_DIST = float(os.environ.get("LP_MIN_BASE_DIST", "0"))   # v1.1: m, horizontal distance object-base below which lift rewards are not paid (0 = off)
FP = os.environ.get("LP_FP", "0") == "1"                          # v1.9: base zone = footprint box of the robot body (wheels) + FP_PAD instead of a circle
DRIFT = float(os.environ.get("LP_DRIFT", "0"))                       # v2.0: m, the lift rewards are paid only while the object is within this horizontal distance of its start place (0 = off): stops sideways swinging
FP_PAD = float(os.environ.get("LP_FP_PAD", "0.05"))               # m, margin around the wheel body origins (wheel radius ~0.04 + 1 cm)
CAM_FOV = os.environ.get("LP_CAM_FOV", "0") == "1"                # v1.9: wrist camera visibility (blind zone, field of view); out of view -> last estimate is kept
CAM_MIN = float(os.environ.get("LP_CAM_MIN", "0.15"))             # m, blind zone of the depth camera
CAM_HFOV = float(os.environ.get("LP_CAM_HFOV", "74.0"))           # deg
CAM_VFOV = float(os.environ.get("LP_CAM_VFOV", "51.0"))           # deg
CAM_BACK = float(os.environ.get("LP_CAM_BACK", "0.05"))           # m, camera sits this far behind the guide_rod origin (on the wrist)
_TCP_OFF = (float(os.environ.get("LP_TCP_X", "-0.003")), float(os.environ.get("LP_TCP_Y", "0.0")), float(os.environ.get("LP_TCP_Z", "0.020")))
YAWOBS = os.environ.get("LP_YAWOBS", "0") == "1"                  # v2.5: cube yaw (period 90 deg) in object_lying + cube jaw alignment


def _names(robot, attr):
    for obj in (robot, getattr(robot, "data", None)):
        try:
            v = list(getattr(obj, attr))
            if v:
                return v
        except Exception:
            pass
    return []


def _footprint(env):
    """(xmin, xmax, ymin, ymax) of the robot body in the robot root frame: bounding box of the four wheel body origins + FP_PAD (cached, printed once)."""
    fp = getattr(env, "_lp_fp", None)
    if fp is None:
        robot = env.scene["robot"]
        names = _names(robot, "body_names")
        ids = [i for i, n in enumerate(names) if n.startswith("wheel_")]
        pos = robot.data.body_pos_w.torch[0, ids] - robot.data.root_pos_w.torch[0]
        pos = quat_apply_inverse(robot.data.root_quat_w.torch[0].expand(len(ids), 4), pos)
        fp = (float(pos[:, 0].min()) - FP_PAD, float(pos[:, 0].max()) + FP_PAD, float(pos[:, 1].min()) - FP_PAD, float(pos[:, 1].max()) + FP_PAD)
        env._lp_fp = fp
        print(f"[FOOTPRINT] wheels {[names[i] for i in ids]} -> body box in root frame x {fp[0]:.3f}..{fp[1]:.3f}  y {fp[2]:.3f}..{fp[3]:.3f} (pad {FP_PAD})", flush=True)
    return fp


def _in_footprint(env, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    fp = _footprint(env)
    robot = env.scene["robot"]
    obj = env.scene[object_cfg.name]
    p = quat_apply_inverse(robot.data.root_quat_w.torch, obj.data.root_pos_w.torch - robot.data.root_pos_w.torch)
    return (p[:, 0] > fp[0]) & (p[:, 0] < fp[1]) & (p[:, 1] > fp[2]) & (p[:, 1] < fp[3])


def tcp_pos_w(env, ee_cfg: SceneEntityCfg, offset: tuple[float, float, float]) -> torch.Tensor:
    """Tool centre point in the world frame: ee body origin + offset expressed in the ee body frame."""
    robot = env.scene[ee_cfg.name]
    pos = robot.data.body_pos_w.torch[:, ee_cfg.body_ids][:, 0]
    quat = robot.data.body_quat_w.torch[:, ee_cfg.body_ids][:, 0]
    off = torch.tensor(offset, device=pos.device, dtype=pos.dtype).expand_as(pos)
    return pos + quat_apply(quat, off)


def tcp_object_distance(env, ee_cfg: SceneEntityCfg, offset, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    obj = env.scene[object_cfg.name]
    return torch.linalg.norm(obj.data.root_pos_w.torch - tcp_pos_w(env, ee_cfg, offset), dim=1)


def jaw_closure(env, jaw_cfg: SceneEntityCfg) -> torch.Tensor:
    """0 = fully open, 1 = fully closed (mean of |q| / travel over the two jaws; order independent)."""
    robot = env.scene[jaw_cfg.name]
    q = robot.data.joint_pos.torch[:, jaw_cfg.joint_ids].abs()
    return (q.mean(dim=1) / JAW_TRAVEL).clamp(0.0, 1.0)



# ---------------------------------------------------------------- L3b: per-env object size (set by assign_object_props, else the float params are used)
def _rest(env, rest_z):
    """Object rest height: per-env tensor env.lp_rest_z when L3b shapes are on, else the float parameter."""
    t = getattr(env, "lp_rest_z", None)
    return rest_z if t is None else t


def assign_object_props(env, env_ids, object_name: str = "object", table_h: float = 0.0, jaw_gap: float = 0.049):
    """Startup event: look up each env's object variant in the clone plan and store env.lp_width (smallest horizontal extent, m),
    env.lp_rest_z (centre height when resting, m), env.lp_sat (jaw closure when the jaws hold that width) and env.lp_kind
    (0 cuboid, 1 sphere, 2 cylinder, 3 capsule, 4 other). jaw_gap = jaw opening when fully open (0.049 m: closure 0.5 at the 30 mm cube)."""
    import numpy as np

    import isaaclab.cloner as cloner
    import isaaclab.sim as sim_utils

    n = int(env.num_envs)
    width = np.full(n, 0.03)
    height = np.full(n, 0.03)
    kind = np.full(n, 4, dtype=np.int64)
    length = np.zeros(n)                       # v1.3: cylinder length along its axis (lying cylinders only, else 0)
    # Which object variant has each world? Same lookup as Isaac Lab's Lift task (core/lift/mdp/events.py reset_to_grasp): the clone plan.
    plan = env.scene.clone_plan
    object_cfg = getattr(env.cfg.scene, object_name)
    prototypes = cloner.path.get_asset_prototypes(plan, object_cfg.prim_path)
    if len(prototypes) == 0:
        raise RuntimeError(f"assign_object_props: no clone-plan prototypes for '{object_name}'")
    assigned = np.zeros(n, dtype=bool)
    egg = np.zeros(n, dtype=bool)                # v2.5: capsule variants = eggs
    egg_ids = []
    for prototype_id in prototypes:
        spawn = plan.asset_cfgs[prototype_id].spawn
        if isinstance(spawn, sim_utils.MultiAssetSpawnerCfg):
            if len(spawn.assets_cfg) != 1:
                raise RuntimeError(f"assign_object_props: prototype {prototype_id} holds {len(spawn.assets_cfg)} assets, expected 1")
            shape = spawn.assets_cfg[0]
        else:
            shape = spawn
        ln = 0.0
        if isinstance(shape, (sim_utils.CuboidCfg, getattr(sim_utils, "MeshCuboidCfg", sim_utils.CuboidCfg))):
            k, w, h = 0, min(shape.size[0], shape.size[1]), shape.size[2]
            if max(shape.size[0], shape.size[1]) >= 1.3 * min(shape.size[0], shape.size[1]):
                k, ln = 6, max(shape.size[0], shape.size[1])   # v1.6: rectangular BOX, long side along the local X axis (width = short side the jaws close across)
        elif isinstance(shape, getattr(sim_utils, "ConeCfg", ())) and hasattr(sim_utils, "ConeCfg"):
            k, w, h = 8, 1.4 * shape.radius, shape.height   # v1.6: CONE (apex up): width = diameter at ~1/4 height (0.7 x base diameter) where the jaws grip
        elif isinstance(shape, (sim_utils.SphereCfg, getattr(sim_utils, "MeshSphereCfg", sim_utils.SphereCfg))):
            k, w, h = 1, 2.0 * shape.radius, 2.0 * shape.radius
        elif isinstance(shape, (sim_utils.CylinderCfg, getattr(sim_utils, "MeshCylinderCfg", sim_utils.CylinderCfg))):
            if str(getattr(shape, "axis", "Z")).upper() != "Z":
                k, w, h, ln = 5, 2.0 * shape.radius, 2.0 * shape.radius, shape.height   # v1.3: LYING cylinder (axis horizontal): rest height = radius
            else:
                k, w, h = 2, 2.0 * shape.radius, shape.height   # upright (axis Z) in our scene
        elif isinstance(shape, (sim_utils.CapsuleCfg, getattr(sim_utils, "MeshCapsuleCfg", sim_utils.CapsuleCfg))):
            if str(getattr(shape, "axis", "Z")).upper() != "Z":
                k, w, h, ln = 5, 2.0 * shape.radius, 2.0 * shape.radius, shape.height + 2.0 * shape.radius   # v2.5: LYING capsule (egg) = kind 5 machinery
            else:
                k, w, h = 3, 2.0 * shape.radius, shape.height + 2.0 * shape.radius
            egg_ids.append(int(prototype_id))
        else:
            raise RuntimeError(f"assign_object_props: unsupported shape {type(shape).__name__}")
        world_ids, _ = cloner.query.get_asset_prototype_unique_world_index(plan.topology, int(prototype_id))
        world_ids = np.asarray(world_ids)
        world_ids = world_ids[world_ids >= 0]
        width[world_ids], height[world_ids], kind[world_ids], length[world_ids] = w, h, k, ln
        assigned[world_ids] = True
        if egg_ids and egg_ids[-1] == int(prototype_id):
            egg[world_ids] = True
    bad = int((~assigned).sum())
    dev = env.device
    env.lp_width = torch.as_tensor(width, dtype=torch.float32, device=dev)
    env.lp_rest_z = torch.as_tensor(table_h + height / 2.0, dtype=torch.float32, device=dev)
    env.lp_sat = ((jaw_gap - env.lp_width) / (2.0 * JAW_TRAVEL)).clamp(0.1, 1.0)
    env.lp_kind = torch.as_tensor(kind, dtype=torch.int64, device=dev)
    env.lp_len = torch.as_tensor(length, dtype=torch.float32, device=dev)
    env.lp_egg = torch.as_tensor(egg, dtype=torch.bool, device=dev)
    if egg.any():
        print(f"[V25] eggs: {int(egg.sum())} envs ({int((egg & (kind == 5)).sum())} lying kind 5, {int((egg & (kind == 3)).sum())} standing kind 3), sat {float(env.lp_sat[env.lp_egg].min()):.3f}", flush=True)
    combos = {}
    for k, w, h in zip(kind, np.round(width * 1000).astype(int), np.round(height * 1000).astype(int)):
        combos[(int(k), int(w), int(h))] = combos.get((int(k), int(w), int(h)), 0) + 1
    print(f"[SHAPES] envs={n} missing prims={bad} width mm min {width.min() * 1000:.1f} max {width.max() * 1000:.1f} | height mm min {height.min() * 1000:.1f} max {height.max() * 1000:.1f}", flush=True)
    print("[SHAPES] (kind 0 cuboid 1 sphere 2 cylinder 3 capsule 4 other, width mm, height mm): count -> " + ", ".join(f"{k}:{v}" for k, v in sorted(combos.items())), flush=True)


def object_descriptor(env) -> torch.Tensor:
    """Observation (5): [width / 0.04, height / 0.04, one-hot cuboid, sphere, cylinder] of the object in this env (what a camera + simple perception
    would report: size and shape; mass and friction stay hidden). Needs assign_object_props (LP_SHAPES=1); zeros otherwise."""
    w = getattr(env, "lp_width", None)
    if w is None:
        return torch.zeros((env.num_envs, 5), device=env.device)
    h = 2.0 * env.lp_rest_z
    k = env.lp_kind
    onehot = torch.stack([(k == 0) | (k == 6), (k == 1), (k == 2) | (k == 5) | (k == 8)], dim=1).float()   # v1.3/v1.6: lying cylinder, cone = cylinder class; box = cuboid class
    egg = getattr(env, "lp_egg", None)
    if egg is not None and bool(egg.any()):   # v2.5: eggs (capsules, lying or standing) report the sphere flag
        onehot = torch.where(egg.unsqueeze(1), torch.tensor([0.0, 1.0, 0.0], device=onehot.device), onehot)
    return torch.cat([(w / 0.04).unsqueeze(1), (h / 0.04).unsqueeze(1), onehot], dim=1)

# ---------------------------------------------------------------- observations
def object_pos_b(env, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Object position in the robot root frame (3)."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    diff_w = obj.data.root_pos_w.torch - robot.data.root_pos_w.torch
    return quat_apply_inverse(robot.data.root_quat_w.torch, diff_w)


def tcp_to_object_b(env, ee_cfg: SceneEntityCfg, offset, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                    object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Vector TCP -> object in the robot root frame (3)."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    diff_w = obj.data.root_pos_w.torch - tcp_pos_w(env, ee_cfg, offset)
    return quat_apply_inverse(robot.data.root_quat_w.torch, diff_w)


# ---------------------------------------------------------------- v2.1: joint observations from the COMMANDED targets (LP_CMDOBS=1 in cfg_lift.py; unused otherwise)
# Isaac Lab step(): process_action(a_t) -> physics -> resets -> observations, so processed_actions at observation time = the command just sent
# (= what the real policy_node knows as "last command sent"). Reset envs (episode_length_buf == 0) still hold the old episode's command
# (ActionTerm.reset only zeroes raw_actions), so they report the MEASURED position instead, and velocity 0.
CMD_OFF = float(os.environ.get("LP_CMD_OFF", "0.0"))      # rad, per-episode per-joint offset U(0, OFF) subtracted from the 5 arm positions (0 = off)
CMD_VCLIP = float(os.environ.get("LP_ARM_VEL", "3.0"))    # rad/s, clip of the command-difference velocity (arm joints; real policy_node clips at 0.7)


def _cmd_full(env, robot):
    """(N, num_joints) joint positions: commanded targets of arm_action / gripper_action where available, measured elsewhere and on reset steps."""
    am = env.action_manager
    jn = _names(robot, "joint_names")
    ids = getattr(env, "_lp_cmd_ids", None)
    if ids is None:
        ids = {k: [jn.index(n) for n in list(am.get_term(k)._joint_names)] for k in ("arm_action", "gripper_action")}
        env._lp_cmd_ids = ids
    meas = robot.data.joint_pos.torch
    cmd = meas.clone()
    for k, cols in ids.items():
        cmd[:, cols] = am.get_term(k).processed_actions
    fresh = (env.episode_length_buf == 0).unsqueeze(1)
    full = torch.where(fresh, meas, cmd)
    if CMD_OFF > 0.0:
        off = getattr(env, "_lp_cmd_off", None)
        if off is None:
            off = torch.zeros_like(full)
            env._lp_cmd_off = off
        new = env.episode_length_buf == 0
        if new.any():
            off[new] = 0.0
            off[new.nonzero().flatten().unsqueeze(1), torch.tensor(ids["arm_action"], device=full.device).unsqueeze(0)] = \
                torch.rand((int(new.sum()), len(ids["arm_action"])), device=full.device) * CMD_OFF
        full = full - off
    return full


def cmd_joint_pos_rel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Like joint_pos_rel, but the commanded target (arm: default + 0.5 * action, jaws: binary open/close target) minus the default position."""
    robot = env.scene[asset_cfg.name]
    return _cmd_full(env, robot)[:, asset_cfg.joint_ids] - robot.data.default_joint_pos.torch[:, asset_cfg.joint_ids]


def cmd_joint_vel_rel(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """(command now - command at the previous policy step) / step_dt, arm columns clipped to +-CMD_VCLIP; 0 on reset steps. Safe if the
    observation manager runs more than once per step (the previous value advances once per common_step_counter)."""
    cur = cmd_joint_pos_rel(env, asset_cfg)
    st = getattr(env, "_lp_cmdv", None)
    key = int(env.common_step_counter)
    if st is None:
        robot = env.scene[asset_cfg.name]
        jn = _names(robot, "joint_names")
        sel = list(range(len(jn)))[asset_cfg.joint_ids] if isinstance(asset_cfg.joint_ids, slice) else [int(j) for j in asset_cfg.joint_ids]
        arm = set(getattr(env, "_lp_cmd_ids", {}).get("arm_action", []))
        st = {"key": key, "prev": cur.clone(), "cur": cur.clone(),
              "arm": torch.tensor([j in arm for j in sel], device=cur.device)}
        env._lp_cmdv = st
    if st["key"] != key:
        st["prev"] = st["cur"]
        st["key"] = key
    st["cur"] = cur.clone()
    vel = (cur - st["prev"]) / env.step_dt
    vel = torch.where(st["arm"].unsqueeze(0), vel.clamp(-CMD_VCLIP, CMD_VCLIP), vel)
    return torch.where((env.episode_length_buf == 0).unsqueeze(1), torch.zeros_like(vel), vel)


# ---------------------------------------------------------------- rewards
def reach_tanh(env, std: float, ee_cfg: SceneEntityCfg, offset, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """~1 when the TCP is at the object centre."""
    return 1.0 - torch.tanh(tcp_object_distance(env, ee_cfg, offset, object_cfg) / std)


def close_when_near(env, near: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
                    object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Jaw closure, paid only while the TCP is within `near` metres of the object centre."""
    d = tcp_object_distance(env, ee_cfg, offset, object_cfg)
    return (d < near).float() * jaw_closure(env, jaw_cfg)


def close_sat(env, near: float, sat: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
              object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Jaw closure / `sat` (capped at 1), paid only while the TCP is within `near` of the object. With sat = 0.5 a closure that stops on the
    30 mm cube (about 0.5) pays the full reward, so closing completely in the air is no longer better than holding the cube."""
    d = tcp_object_distance(env, ee_cfg, offset, object_cfg)
    sat_t = getattr(env, "lp_sat", None)
    sat_v = sat if sat_t is None else sat_t
    return (d < near).float() * (jaw_closure(env, jaw_cfg) / sat_v).clamp(0.0, 1.0)


def carry_up(env, rest_z: float, rise: float, near: float, c_lo: float, c_hi: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
             object_cfg: SceneEntityCfg = SceneEntityCfg("object"), max_rise: float = 1.0):
    """0..1: how far the TCP has risen above the cube rest height (/ `rise`), paid only while the cube is held: TCP within `near` of the cube
    and jaw closure between c_lo and c_hi. If the cube is not carried along the distance grows and the reward stops."""
    d = tcp_object_distance(env, ee_cfg, offset, object_cfg)
    c = jaw_closure(env, jaw_cfg)
    sat_t = getattr(env, "lp_sat", None)
    if sat_t is not None:   # L3b: the held band follows the object width (30 mm cube: sat 0.5 -> band 0.3..0.8 as before)
        c_lo, c_hi = sat_t - 0.2, sat_t + 0.3
    held = ((d < near) & (c > c_lo) & (c < c_hi)).float()
    rest_z = _rest(env, rest_z)
    tcp_z = tcp_pos_w(env, ee_cfg, offset)[:, 2] - env.scene.env_origins[:, 2]
    band = ((tcp_z - rest_z) <= max_rise).float()   # no reward for lifting higher than max_rise (f4: stops folding the arm back over the body)
    return held * band * ((tcp_z - rest_z) / rise).clamp(0.0, 1.0) * base_gate(env, object_cfg)


def base_gate(env, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """v1.1: 1.0 where the object is farther than MIN_BASE_DIST (horizontal) from the robot base centre, else 0.0 (all ones when MIN_BASE_DIST = 0).
    Stops the policy from "lifting" by dragging the object into the base footprint and folding the arm over the body."""
    n = env.num_envs
    obj = env.scene[object_cfg.name]
    if FP:
        g = (~_in_footprint(env, object_cfg)).float()
        if DRIFT > 0.0:
            robot = env.scene["robot"]
            ob = env.scene[object_cfg.name]
            pb = quat_apply_inverse(robot.data.root_quat_w.torch, ob.data.root_pos_w.torch - robot.data.root_pos_w.torch)[:, :2]
            st = getattr(env, "_lp_start_xy", None)
            if st is None:
                st = pb.clone()
                env._lp_start_xy = st
            new = env.episode_length_buf <= 2
            st[new] = pb[new]
            g = g * ((pb - st).norm(dim=1) < DRIFT).float()
        return g
    if MIN_BASE_DIST <= 0.0:
        return torch.ones(n, device=obj.data.root_pos_w.torch.device)
    d = torch.linalg.norm(obj.data.root_pos_w.torch[:, :2] - env.scene["robot"].data.root_pos_w.torch[:, :2], dim=1)
    return (d > MIN_BASE_DIST).float()


def object_in_zone(env, rest_z: float, up: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """v1.1: 1.0 while the object is raised above `up` metres AND closer than MIN_BASE_DIST to the base centre (use a NEGATIVE weight)."""
    if MIN_BASE_DIST <= 0.0 and not FP:
        return torch.zeros(env.num_envs, device=env.device)
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    return ((h > up) & (base_gate(env, object_cfg) < 0.5)).float()


def joint_limit_proximity(env, asset_cfg: SceneEntityCfg, limit: float, margin: float):
    """Sum over the chosen joints of how deep |q| is inside the last (1 - margin) fraction of the +-limit range, 0..1 each
    (use a NEGATIVE weight: keep the arm away from its joint limits)."""
    robot = env.scene[asset_cfg.name]
    q = robot.data.joint_pos.torch[:, asset_cfg.joint_ids].abs()
    return ((q - margin * limit) / ((1.0 - margin) * limit)).clamp(0.0, 1.0).sum(dim=1)


def close_when_far(env, far: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
                   object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Jaw closure while the TCP is farther than `far` metres from the object centre (use a NEGATIVE weight: no closing in the air)."""
    d = tcp_object_distance(env, ee_cfg, offset, object_cfg)
    return (d > far).float() * jaw_closure(env, jaw_cfg)


def object_speed(env, cap: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Object linear speed in m/s, capped at `cap` (use a NEGATIVE weight: do not push / knock the object around)."""
    obj = env.scene[object_cfg.name]
    return torch.linalg.norm(obj.data.root_lin_vel_w.torch, dim=1).clamp(max=cap)


def lift_progress(env, rest_z: float, target: float, gate: float, ee_cfg: SceneEntityCfg, offset,
                  object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """0..1: object height above its rest height / target, only while the TCP is within `gate` of the object."""
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    near = (tcp_object_distance(env, ee_cfg, offset, object_cfg) < gate).float()
    return near * (h / target).clamp(0.0, 1.0) * base_gate(env, object_cfg)


def lift_success(env, rest_z: float, target: float, gate: float, ee_cfg: SceneEntityCfg, offset,
                 object_cfg: SceneEntityCfg = SceneEntityCfg("object"), max_h: float = 1.0):
    """1.0 per step while the object is between `target` and `max_h` above rest and the TCP is within `gate` of it."""
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    near = tcp_object_distance(env, ee_cfg, offset, object_cfg) < gate
    return ((h >= target) & (h <= max_h) & near).float() * base_gate(env, object_cfg)


# ---------------------------------------------------------------- terminations
def object_lost(env, rest_z: float, max_range: float, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """True if the object fell below its rest height by 3 cm (off the table) or is further than max_range from the base."""
    obj = env.scene[object_cfg.name]
    z = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    pos_b = object_pos_b(env, robot_cfg, object_cfg)
    far = torch.linalg.norm(pos_b[:, :2], dim=1) > max_range
    return (z < _rest(env, rest_z) - 0.03) | far


# ---------------------------------------------------------------- v1.0: no slipping in the hand, no dropping
def _valid_step(env):
    """True for envs that are past their first step of an episode (previous-step buffers are meaningless right after a reset)."""
    return env.episode_length_buf > 1


def held_slip(env, near: float, cap: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
              object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Speed (m/s, capped at `cap`) of the object RELATIVE to the TCP while the object is held (TCP within `near`, jaw closure in the
    held band around the object width). Use a NEGATIVE weight: a held object must move with the hand, not slide in it.
    TCP velocity = finite difference of the TCP position between two policy steps (stored on env)."""
    obj = env.scene[object_cfg.name]
    tcp = tcp_pos_w(env, ee_cfg, offset)
    prev = getattr(env, "_lp_prev_tcp", None)
    env._lp_prev_tcp = tcp.clone()
    if prev is None:
        return torch.zeros(env.num_envs, device=tcp.device)
    v_tcp = (tcp - prev) / env.step_dt
    v_rel = torch.linalg.norm(obj.data.root_lin_vel_w.torch - v_tcp, dim=1).clamp(max=cap)
    d = torch.linalg.norm(obj.data.root_pos_w.torch - tcp, dim=1)
    c = jaw_closure(env, jaw_cfg)
    sat_t = getattr(env, "lp_sat", None)
    sat_v = 0.5 if sat_t is None else sat_t
    held = (d < near) & (c > sat_v - 0.2) & (c < sat_v + 0.3)
    return held.float() * v_rel * _valid_step(env).float()


def drop_event(env, rest_z: float, up: float, down: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """1.0 on the step an object that was lifted above `up` metres (over its rest height) falls back below `down` (use a NEGATIVE weight:
    once grasped, do not let go)."""
    obj = env.scene[object_cfg.name]
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    was_up = getattr(env, "_lp_was_up", None)
    env._lp_was_up = h > up
    if was_up is None:
        return torch.zeros(env.num_envs, device=h.device)
    return (was_up & (h < down) & _valid_step(env)).float()


# ---------------------------------------------------------------- v1.2: hold still once the object is up
def held_still(env, rest_z: float, up: float, cap: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
               object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """TCP speed (m/s, capped at `cap`) while the object is raised above `up` metres (over its rest height) AND held (TCP within 4 cm,
    jaw closure in the held band). Use a NEGATIVE weight: after the grasp and lift the hand should stay put, not wander side to side."""
    obj = env.scene[object_cfg.name]
    tcp = tcp_pos_w(env, ee_cfg, offset)
    prev = getattr(env, "_lp_prev_tcp_still", None)
    env._lp_prev_tcp_still = tcp.clone()
    if prev is None:
        return torch.zeros(env.num_envs, device=tcp.device)
    speed = (torch.linalg.norm(tcp - prev, dim=1) / env.step_dt).clamp(max=cap)
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    d = torch.linalg.norm(obj.data.root_pos_w.torch - tcp, dim=1)
    c = jaw_closure(env, jaw_cfg)
    sat_t = getattr(env, "lp_sat", None)
    sat_v = 0.5 if sat_t is None else sat_t
    held = (h > up) & (d < 0.04) & (c > sat_v - 0.2) & (c < sat_v + 0.3)
    return held.float() * speed * _valid_step(env).float()


# ---------------------------------------------------------------- v1.3: lying cylinders (axis horizontal)
def _axis_w(env, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """World-frame direction of the object's local X axis (the axis of a lying cylinder, spawned with axis X) (N, 3)."""
    obj = env.scene[object_cfg.name]
    q = obj.data.root_quat_w.torch
    ex = torch.zeros((q.shape[0], 3), device=q.device, dtype=q.dtype)
    ex[:, 0] = 1.0
    return quat_apply(q, ex)


def object_lying(env, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Observation (3): [length / 0.12, cos 2a, sin 2a] of a LYING cylinder's axis in the robot root frame (a = heading of the axis; 2a because the
    axis has no direction). Zeros for every other object (and for all envs when LP_LYING is off)."""
    k = getattr(env, "lp_kind", None)
    ln = getattr(env, "lp_len", None)
    if k is None or ln is None:
        return torch.zeros((env.num_envs, 3), device=env.device)
    robot = env.scene[robot_cfg.name]
    ax_b = quat_apply_inverse(robot.data.root_quat_w.torch, _axis_w(env, object_cfg))
    a = torch.atan2(ax_b[:, 1], ax_b[:, 0])
    lying = ((k == 5) | (k == 6)).float()   # v1.6: boxes report their long axis like lying cylinders
    out = torch.stack([lying * ln / 0.12, lying * torch.cos(2.0 * a), lying * torch.sin(2.0 * a)], dim=1)
    if YAWOBS:   # v2.5: cuboids (kind 0) report [0, cos 4a, sin 4a] (90 deg period of a cube face)
        cube = (k == 0).float()
        out = out + torch.stack([torch.zeros_like(a), cube * torch.cos(4.0 * a), cube * torch.sin(4.0 * a)], dim=1)
    return out


def jaw_axis_alignment(env, near: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
                       left_body: str = "left_jaw_link", right_body: str = "right_jaw_link",
                       object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """For LYING cylinders only: 1 - |cos| between the horizontal jaw closing line (left jaw body -> right jaw body) and the cylinder axis, while
    the TCP is within `near` of the object. 1.0 = the jaws close across the diameter (pinch the body), 0.0 = jaws along the axis. Positive weight."""
    k = getattr(env, "lp_kind", None)
    if k is None:
        return torch.zeros(env.num_envs, device=env.device)
    robot = env.scene[ee_cfg.name]
    names = list(robot.data.body_names) if hasattr(robot.data, "body_names") else list(robot.body_names)
    il, ir = names.index(left_body), names.index(right_body)
    pos = robot.data.body_pos_w.torch
    jaw = (pos[:, il] - pos[:, ir])[:, :2]
    jaw = jaw / jaw.norm(dim=1, keepdim=True).clamp(min=1e-6)
    ax = _axis_w(env, object_cfg)[:, :2]
    ax = ax / ax.norm(dim=1, keepdim=True).clamp(min=1e-6)
    align = 1.0 - (jaw * ax).sum(dim=1).abs()
    d = tcp_object_distance(env, ee_cfg, offset, object_cfg)
    if YAWOBS:   # v2.5: cuboids: 1 - |sin 2t| (t = angle jaw line <-> cube X axis): 1 = jaws close across a face, 0 = across the corners (45 deg)
        cosv = (jaw * ax).sum(dim=1).clamp(-1.0, 1.0)
        sinv = (jaw[:, 0] * ax[:, 1] - jaw[:, 1] * ax[:, 0])
        align_c = 1.0 - (2.0 * sinv * cosv).abs()
        return (((k == 5) | (k == 6)).float() * align + (k == 0).float() * align_c) * (d < near).float()
    return ((k == 5) | (k == 6)).float() * (d < near).float() * align


# ---------------------------------------------------------------- v1.4: camera-like perception noise (observations only; rewards/terminations keep the true state)
# What a camera + simple perception would give instead of simulator ground truth (all numbers are ASSUMPTIONS until the camera is measured):
#   object position: per-episode calibration bias + per-update noise, sample-and-hold at CAM_PERIOD policy steps (10 Hz camera = every 3rd step of 30 Hz),
#   latency 0..CAM_DELAY_MAX policy steps, dropouts (keep the last value), rare outliers; size, length and heading with a per-episode error;
#   shape class wrong with probability CAM_MISCLS per episode.  CAM_SCALE (0..1) scales all noise so training can start easier (curriculum).
CAM = os.environ.get("LP_CAM", "0") == "1"
CAM_SCALE = float(os.environ.get("LP_CAM_SCALE", "1.0"))
CAM_BIAS = float(os.environ.get("LP_CAM_BIAS", "0.003"))          # m, per-episode position bias (calibration), per axis
CAM_POS = float(os.environ.get("LP_CAM_POS", "0.003"))            # m, noise per camera update, per axis (z x1.5)
CAM_PERIOD = int(os.environ.get("LP_CAM_PERIOD", "3"))            # policy steps between camera updates (30 Hz / 3 = 10 Hz)
CAM_DELAY_MAX = int(os.environ.get("LP_CAM_DELAY_MAX", "2"))      # policy steps of latency, drawn per episode in 0..max
CAM_DROP = float(os.environ.get("LP_CAM_DROP", "0.03"))           # probability that a camera update is missing (last value is kept)
CAM_OUT_P = float(os.environ.get("LP_CAM_OUT_P", "0.01"))         # probability of an outlier at a camera update
CAM_OUT = float(os.environ.get("LP_CAM_OUT", "0.02"))             # m, outlier size (uniform +-)
CAM_SIZE = float(os.environ.get("LP_CAM_SIZE", "0.003"))          # m, per-episode error of the width / height / length estimate
CAM_HEAD = float(os.environ.get("LP_CAM_HEAD", "0.087"))          # rad (5 deg), per-episode error of a lying cylinder's heading
CAM_MISCLS = float(os.environ.get("LP_CAM_MISCLS", "0.02"))       # probability that the shape class is wrong for an episode
_CAM_HIST = 8


class _CamState:
    """Per-env perception state, created once on the env (env._lp_cam)."""

    def __init__(self, env):
        n, dev = env.num_envs, env.device
        self.key = -1
        self.hist = torch.zeros((n, _CAM_HIST, 3), device=dev)      # true object position (robot frame), newest first
        self.hold = torch.zeros((n, 3), device=dev)                 # last published estimate
        self.age = torch.zeros(n, dtype=torch.long, device=dev)
        self.bias = torch.zeros((n, 3), device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.size_err = torch.zeros((n, 3), device=dev)             # width, height, length error (m)
        self.head_err = torch.zeros(n, device=dev)
        self.cls = torch.zeros(n, dtype=torch.long, device=dev)     # class shown to the policy (0 cuboid, 1 sphere, 2 cylinder), -1 = true class
        self.wrong = torch.zeros(n, dtype=torch.bool, device=dev)
        self.ready = False


def _cam_state(env):
    st = getattr(env, "_lp_cam", None)
    if st is None:
        st = _CamState(env)
        env._lp_cam = st
    return st


def _cam_visible(env):
    """v1.9: True where the wrist depth camera can see the object: farther than CAM_MIN, inside the field of view (the camera looks along the gripper
    direction, 'up' = world up projected), or the object is held in the jaws (its position then follows from the arm kinematics)."""
    robot = env.scene["robot"]
    obj = env.scene["object"]
    ids = getattr(env, "_lp_cam_ids", None)
    if ids is None:
        bn = _names(robot, "body_names")
        jn = _names(robot, "joint_names")
        ids = (bn.index("guide_rod_link"), [jn.index("left_jaw_joint"), jn.index("right_jaw_joint")])
        env._lp_cam_ids = ids
    ee, jaw = ids
    pos = robot.data.body_pos_w.torch[:, ee]
    quat = robot.data.body_quat_w.torch[:, ee]
    off = torch.tensor(_TCP_OFF, device=pos.device, dtype=pos.dtype).expand_as(pos)
    dirv = quat_apply(quat, off)
    fwd = dirv / torch.linalg.norm(dirv, dim=1, keepdim=True).clamp(min=1e-6)
    cam = pos - CAM_BACK * fwd
    op = obj.data.root_pos_w.torch
    v = op - cam
    a = (v * fwd).sum(1)
    dist = torch.linalg.norm(v, dim=1)
    up = torch.zeros_like(fwd)
    up[:, 2] = 1.0
    right = torch.cross(fwd, up, dim=1)
    right = right / torch.linalg.norm(right, dim=1, keepdim=True).clamp(min=1e-6)
    up2 = torch.cross(right, fwd, dim=1)
    az = torch.atan2((v * right).sum(1), a.clamp(min=1e-6))
    el = torch.atan2((v * up2).sum(1), a.clamp(min=1e-6))
    vis = (a > 0) & (dist >= CAM_MIN) & (az.abs() <= math.radians(CAM_HFOV / 2)) & (el.abs() <= math.radians(CAM_VFOV / 2))
    clo = robot.data.joint_pos.torch[:, jaw].abs().sum(1) / (2 * JAW_TRAVEL)
    tcp = pos + dirv
    held = (clo > 0.25) & (torch.linalg.norm(op - tcp, dim=1) < 0.04)
    n_seen = int(vis.sum()) + 0
    env._lp_cam_stat = getattr(env, "_lp_cam_stat", [0, 0, 0])
    env._lp_cam_stat[0] += vis.numel()
    env._lp_cam_stat[1] += int(vis.sum())
    env._lp_cam_stat[2] += int((~vis & held).sum())
    rs = env.episode_length_buf == 0                                  # v2.5: [CAM0] visibility at the first policy step of an episode
    c0 = getattr(env, "_lp_cam0", None)
    if c0 is None:
        c0 = [0, 0]
        env._lp_cam0 = c0
    c0[0] += int(rs.sum())
    c0[1] += int((vis & rs).sum())
    if int(env.common_step_counter) % 3000 == 0:
        t = env._lp_cam_stat
        print(f"[CAM] step {int(env.common_step_counter)}: object visible {t[1] / max(1, t[0]):.3f} of env-steps; blind but held (position from kinematics) {t[2] / max(1, t[0]):.3f}", flush=True)
        print(f"[CAM0] visible at reset: {c0[1] / max(1, c0[0]):.3f} (n={c0[0]} episode starts)", flush=True)
        env._lp_cam_stat = [0, 0, 0]
        env._lp_cam0 = [0, 0]
    return vis | held


def _cam_update(env, true_b: torch.Tensor):
    """Advance the perception state once per policy step (shared by all camera terms of that step)."""
    st = _cam_state(env)
    key = int(env.common_step_counter)
    reset = env.episode_length_buf == 0
    if st.key == key:
        return st
    st.key = key
    s = CAM_SCALE
    n, dev = true_b.shape[0], true_b.device
    # newest-first history of the true position
    st.hist = torch.roll(st.hist, 1, dims=1)
    st.hist[:, 0] = true_b
    if (not st.ready) or reset.any():
        ids = torch.nonzero(reset).flatten() if st.ready else torch.arange(n, device=dev)
        m = ids.numel()
        if m:
            st.hist[ids] = true_b[ids].unsqueeze(1)
            st.bias[ids] = torch.randn((m, 3), device=dev) * CAM_BIAS * s
            st.delay[ids] = torch.randint(0, CAM_DELAY_MAX + 1, (m,), device=dev)
            st.size_err[ids] = torch.randn((m, 3), device=dev) * CAM_SIZE * s
            st.head_err[ids] = torch.randn(m, device=dev) * CAM_HEAD * s
            st.wrong[ids] = torch.rand(m, device=dev) < CAM_MISCLS * s
            st.cls[ids] = torch.randint(0, 3, (m,), device=dev)
            st.age[ids] = CAM_PERIOD                                   # publish immediately after a reset
            st.hold[ids] = true_b[ids] + st.bias[ids]
        st.ready = True
    st.age += 1
    due = st.age >= CAM_PERIOD
    drop = torch.rand(n, device=dev) < CAM_DROP * s
    if CAM_FOV:
        drop = drop | ~_cam_visible(env)
    upd = due & ~drop
    if upd.any():
        delayed = st.hist[torch.arange(n, device=dev), st.delay.clamp(max=_CAM_HIST - 1)]
        noise = torch.randn((n, 3), device=dev) * CAM_POS * s
        noise[:, 2] *= 1.5
        out = (torch.rand(n, device=dev) < CAM_OUT_P * s).unsqueeze(1) * (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * CAM_OUT
        est = delayed + st.bias + noise + out
        st.hold = torch.where(upd.unsqueeze(1), est, st.hold)
        st.age = torch.where(upd, torch.zeros_like(st.age), st.age)
    return st


def _true_obj_b(env, robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")):
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    return quat_apply_inverse(robot.data.root_quat_w.torch, obj.data.root_pos_w.torch - robot.data.root_pos_w.torch)


def object_pos_b_cam(env, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Object position in the robot frame as a camera would report it (3)."""
    return _cam_update(env, _true_obj_b(env, robot_cfg, object_cfg)).hold


def tcp_to_object_b_cam(env, ee_cfg: SceneEntityCfg, offset, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                        object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """TCP -> object vector with the camera's object estimate; the TCP comes from joint angles (exact) (3)."""
    robot = env.scene[robot_cfg.name]
    est = _cam_update(env, _true_obj_b(env, robot_cfg, object_cfg)).hold
    tcp_b = quat_apply_inverse(robot.data.root_quat_w.torch, tcp_pos_w(env, ee_cfg, offset) - robot.data.root_pos_w.torch)
    return est - tcp_b


def object_descriptor_cam(env) -> torch.Tensor:
    """object_descriptor with a per-episode size error and a (rare) wrong shape class (5)."""
    d = object_descriptor(env)
    st = _cam_state(env)
    if not st.ready:
        return d
    d = d.clone()
    d[:, 0] += st.size_err[:, 0] / 0.04
    d[:, 1] += st.size_err[:, 1] / 0.04
    wrong = st.wrong
    if wrong.any():
        oh = torch.nn.functional.one_hot(st.cls, 3).float()
        d[:, 2:5] = torch.where(wrong.unsqueeze(1), oh, d[:, 2:5])
    return d


def object_lying_cam(env, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """object_lying with a per-episode heading error and length error (3)."""
    o = object_lying(env, robot_cfg, object_cfg)
    st = _cam_state(env)
    if not st.ready:
        return o
    lying = (o[:, 0] > 0).float()
    ln = o[:, 0] + lying * st.size_err[:, 2] / 0.12
    c, s_ = o[:, 1], o[:, 2]
    a2 = torch.atan2(s_, c) + 2.0 * st.head_err
    out = torch.stack([ln, lying * torch.cos(a2), lying * torch.sin(a2)], dim=1)
    if YAWOBS:   # v2.5: cubes: same per-episode heading error, 4a period
        k = getattr(env, "lp_kind", None)
        if k is not None:
            cube = (k == 0).float()
            a4 = torch.atan2(s_, c) + 4.0 * st.head_err
            out = out + torch.stack([torch.zeros_like(a4), cube * torch.cos(a4), cube * torch.sin(a4)], dim=1)
    return out


# ---------------------------------------------------------------- v1.6: cone flag (1 observation, appended last)
def object_cone(env) -> torch.Tensor:
    """Observation (1): 1.0 if the object is a cone (apex up), else 0. Zeros when LP_SHAPES is off."""
    k = getattr(env, "lp_kind", None)
    if k is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (k == 8).float().unsqueeze(1)


def object_cone_cam(env) -> torch.Tensor:
    """object_cone with the camera's rare wrong-class error (flag flips)."""
    o = object_cone(env)
    st = _cam_state(env)
    if not st.ready:
        return o
    return torch.where(st.wrong.unsqueeze(1), 1.0 - o, o)


# ---------------------------------------------------------------- v1.8: grasp the BODY (middle), and keep the arm calm while holding
def _held_mask(env, rest_z, up, ee_cfg, offset, jaw_cfg, object_cfg):
    obj = env.scene[object_cfg.name]
    tcp = tcp_pos_w(env, ee_cfg, offset)
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    d = torch.linalg.norm(obj.data.root_pos_w.torch - tcp, dim=1)
    c = jaw_closure(env, jaw_cfg)
    sat_t = getattr(env, "lp_sat", None)
    sat_v = 0.5 if sat_t is None else sat_t
    return (h > up) & (d < 0.04) & (c > sat_v - 0.2) & (c < sat_v + 0.3)


def held_action_rate(env, rest_z: float, up: float, ee_cfg: SceneEntityCfg, offset, jaw_cfg: SceneEntityCfg,
                     object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Norm of the change of the 5 arm actions between two steps while the object is held raised above `up` metres. NEGATIVE weight: after the
    grasp the arm should not swing back and forth."""
    am = env.action_manager
    da = torch.linalg.norm(am.action[:, :5] - am.prev_action[:, :5], dim=1)
    held = _held_mask(env, rest_z, up, ee_cfg, offset, jaw_cfg, object_cfg)
    return held.float() * da * _valid_step(env).float()


def grasp_center(env, near: float, std: float, ee_cfg: SceneEntityCfg, offset, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Cylinders (upright 2, lying 5) and boxes (6): exp(-(offset / std)^2) of the TCP offset from the object centre ALONG the object axis
    (upright: the vertical; lying cylinder / box: the long axis), while the TCP is within `near` of the object. 1 = the jaws sit at the middle
    of the body (grasp it by its side), 0 = at an end / the top edge. Positive weight."""
    k = getattr(env, "lp_kind", None)
    if k is None:
        return torch.zeros(env.num_envs, device=env.device)
    obj = env.scene[object_cfg.name]
    tcp = tcp_pos_w(env, ee_cfg, offset)
    diff = tcp - obj.data.root_pos_w.torch
    ax = _axis_w(env, object_cfg)
    up = torch.zeros_like(ax)
    up[:, 2] = 1.0
    ax = torch.where((k == 2).unsqueeze(1), up, ax)
    off = (diff * ax).sum(dim=1)
    d = torch.linalg.norm(diff, dim=1)
    mask = ((k == 2) | (k == 5) | (k == 6)).float() * (d < near).float()
    return mask * torch.exp(-(off / std) ** 2)


def regrasp_open(env, near: float, up: float, rest_z: float, ee_cfg: SceneEntityCfg, offset,
                 object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """1.0 on the step where the jaw command switches from close (action < 0) to open while the TCP is within `near` of the object and the object has
    NOT been lifted above `up` metres: a failed grasp attempt. NEGATIVE weight (small): grasping at the first try is better, but retrying is allowed."""
    am = env.action_manager
    a, pa = am.action[:, 5], am.prev_action[:, 5]
    event = (pa < 0.0) & (a >= 0.0)
    obj = env.scene[object_cfg.name]
    d = torch.linalg.norm(obj.data.root_pos_w.torch - tcp_pos_w(env, ee_cfg, offset), dim=1)
    h = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] - _rest(env, rest_z)
    return (event & (d < near) & (h < up)).float() * _valid_step(env).float()


# ---------------------------------------------------------------- v2.5 (TASK_187): HOME reset pose, eggs, fragile jaw force
def reset_joints_home(env, env_ids, home, noise: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Reset event (LP_HOME): arm joints = home + U(-noise, +noise) per joint, clamped to the soft joint limits, velocity 0.
    Same write pattern as isaaclab.envs.mdp.events.reset_joints_by_offset (Isaac Lab 3.0: write_joint_position_to_sim_index /
    write_joint_velocity_to_sim_index). asset_cfg must list the joints in the order of `home` (preserve_order=True)."""
    asset = env.scene[asset_cfg.name]
    if not isinstance(env_ids, slice) and asset_cfg.joint_ids != slice(None):
        iter_env_ids = env_ids[:, None]
    else:
        iter_env_ids = env_ids
    jp0 = asset.data.default_joint_pos.torch[iter_env_ids, asset_cfg.joint_ids]
    h = torch.tensor(home, dtype=jp0.dtype, device=jp0.device).expand_as(jp0)
    joint_pos = h + (torch.rand_like(jp0) * 2.0 - 1.0) * noise
    lim = asset.data.soft_joint_pos_limits.torch[iter_env_ids, asset_cfg.joint_ids]
    joint_pos = joint_pos.clamp(lim[..., 0], lim[..., 1])
    joint_vel = torch.zeros_like(joint_pos)
    asset.write_joint_position_to_sim_index(position=joint_pos, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=joint_vel, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    if not getattr(env, "_lp_home_printed", False):
        env._lp_home_printed = True
        print(f"[V25] HOME reset: home {list(home)} noise {noise} -> first reset joint_pos mean {[round(float(x), 3) for x in joint_pos.reshape(-1, joint_pos.shape[-1]).mean(0)]}", flush=True)


def lift_to_rest(env, env_ids, clearance: float = 0.002, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Reset event (v2.5, LP_SET): after reset_object, raise objects whose spawn centre is below their rest height (tall upright cylinders,
    standing / lying eggs) to rest height + clearance, so they do not start inside the floor. Other objects are not moved."""
    rest = getattr(env, "lp_rest_z", None)
    if rest is None:
        return
    obj = env.scene[object_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if isinstance(env_ids, slice) else env_ids
    pos = obj.data.root_pos_w.torch[ids].clone()
    quat = obj.data.root_quat_w.torch[ids].clone()
    zmin = env.scene.env_origins[ids, 2] + rest[ids] + clearance
    pos[:, 2] = torch.maximum(pos[:, 2], zmin)
    obj.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros((ids.numel(), 6), device=pos.device, dtype=pos.dtype), env_ids=ids)


def egg_props(env, env_ids, mass_range, mu_range, object_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Startup event (v2.5): egg envs (env.lp_egg) get their own mass U(mass_range) and friction U(mu_range), overriding the global
    rand_mass / rand_mu events (this term must come after them). Uses the Isaac Lab randomization terms restricted to the egg env ids."""
    import isaaclab.envs.mdp as mdp
    from isaaclab.managers import EventTermCfg

    egg = getattr(env, "lp_egg", None)
    if egg is None or not bool(egg.any()):
        print("[V25] egg_props: no egg envs", flush=True)
        return
    ids = torch.nonzero(egg).flatten()
    pm = {"asset_cfg": object_cfg, "mass_distribution_params": tuple(mass_range), "operation": "abs", "distribution": "uniform",
          "recompute_inertia": True, "min_mass": 1e-3}
    tm = mdp.randomize_rigid_body_mass(EventTermCfg(func=mdp.randomize_rigid_body_mass, mode="startup", params=pm), env)
    tm(env, ids, **pm)
    pf = {"asset_cfg": object_cfg, "static_friction_range": tuple(mu_range), "dynamic_friction_range": tuple(mu_range),
          "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True}
    tf = mdp.randomize_rigid_body_material(EventTermCfg(func=mdp.randomize_rigid_body_material, mode="startup", params=pf), env)
    tf(env, ids, **pf)
    m = env.scene[object_cfg.name].data.body_mass.torch.reshape(env.num_envs, -1)[:, 0]
    print(f"[V25] egg_props: {ids.numel()} egg envs, mass kg min {float(m[ids].min()):.4f} max {float(m[ids].max()):.4f} | other envs min {float(m[~egg].min()) if bool((~egg).any()) else 0:.4f} max {float(m[~egg].max()) if bool((~egg).any()) else 0:.4f}", flush=True)
    try:
        mat = env.scene[object_cfg.name].root_view.get_material_properties()
        mat = mat.torch if hasattr(mat, "torch") else mat
        mat = torch.as_tensor(mat).reshape(env.num_envs, -1, 3)[:, 0, 0]
        e_c = egg.to(mat.device)
        print(f"[V25] egg_props: egg friction min {float(mat[e_c].min()):.3f} max {float(mat[e_c].max()):.3f}", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"[V25][WARN] egg friction not readable: {type(err).__name__}: {err}", flush=True)


def frag_jaw_limits(env, env_ids, f_lo: float, f_hi: float, base: float, jaw_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["left_jaw_joint", "right_jaw_joint"])):
    """Startup event (v2.5, LP_FRAG=1): per-env jaw effort limit. Egg envs U(f_lo, f_hi) N (same value for both jaws), others `base`.
    Written with write_joint_effort_limit_to_sim_index (the implicit actuator reads the articulation-owned limit). Stores env.lp_jaw_cap (N,)."""
    robot = env.scene[jaw_cfg.name]
    n = env.num_envs
    egg = getattr(env, "lp_egg", None)
    cap = torch.full((n,), float(base), device=env.device)
    if egg is not None and bool(egg.any()):
        e = torch.nonzero(egg).flatten()
        cap[e] = f_lo + torch.rand(e.numel(), device=env.device) * (f_hi - f_lo)
    lim = cap.unsqueeze(1).repeat(1, 2)
    robot.write_joint_effort_limit_to_sim_index(limits=lim, joint_ids=jaw_cfg.joint_ids, env_ids=torch.arange(n, device=env.device))
    env.lp_jaw_cap = cap
    try:
        rd = robot.data.joint_effort_limits.torch[:, jaw_cfg.joint_ids]
        rd = rd.reshape(n, -1).max(dim=1).values
        if egg is not None and bool(egg.any()):
            print(f"[V25] FRAG jaw effort limit (read back): egg envs min {float(rd[egg].min()):.3f} max {float(rd[egg].max()):.3f} N | other envs min {float(rd[~egg].min()) if bool((~egg).any()) else 0:.3f} max {float(rd[~egg].max()) if bool((~egg).any()) else 0:.3f} N", flush=True)
        else:
            print(f"[V25] FRAG: no egg envs; jaw effort limit min {float(rd.min()):.3f} max {float(rd.max()):.3f} N", flush=True)
    except Exception as err:  # noqa: BLE001
        print(f"[V25][WARN] FRAG effort limits not readable: {type(err).__name__}: {err}", flush=True)


def jaw_force_est(env, jaw_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=["left_jaw_joint", "right_jaw_joint"]),
                  stiffness: float = 2000.0, damping: float = 20.0):
    """Estimated jaw closing force (N), mean over the two jaws: clip(k * (target - q) * sign - d * qd * sign, 0, cap), sign +1 left (closes to +),
    -1 right (closes to -). cap = env.lp_jaw_cap (LP_FRAG) or the actuator limit."""
    robot = env.scene[jaw_cfg.name]
    ids = getattr(env, "_lp_jaw_ids", None)
    if ids is None:
        jn = _names(robot, "joint_names")
        ids = [jn.index("left_jaw_joint"), jn.index("right_jaw_joint")]
        env._lp_jaw_ids = ids
    q = robot.data.joint_pos.torch[:, ids]
    qd = robot.data.joint_vel.torch[:, ids]
    tgt = robot.data.joint_pos_target.torch[:, ids]
    sg = torch.tensor([1.0, -1.0], device=q.device, dtype=q.dtype)
    f = (stiffness * (tgt - q) - damping * qd) * sg
    cap = getattr(env, "lp_jaw_cap", None)
    if cap is None:
        cap_t = robot.data.joint_effort_limits.torch[:, ids]
    else:
        cap_t = cap.unsqueeze(1).expand_as(f)
    f = torch.minimum(f.clamp(min=0.0), cap_t)
    return f.mean(dim=1)


def crush(env, soft: float):
    """Penalty (NEGATIVE weight, LP_CRUSH_W): egg envs only, max(0, jaw_force_est - soft) in N."""
    egg = getattr(env, "lp_egg", None)
    if egg is None:
        return torch.zeros(env.num_envs, device=env.device)
    return egg.float() * (jaw_force_est(env) - soft).clamp(min=0.0)
