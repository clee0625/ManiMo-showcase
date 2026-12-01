"""LanderPi Lift (L2, Isaac Lab 3.0): reach a small cube, close the jaws, lift it. v2.5 (TASK_187, all default OFF: LP_HOME reset pose, LP_REAL_LIM, LP_YAWOBS, LP_SET cube/cube_egg/demo with eggs, LP_FRAG per-env jaw force + LP_CRUSH_W). v2.4 (LP_REV_W reversal penalty). v2.3 (LP_J1RULE=1 joint1 state machine + max 2 motors + no dithering via j1rule.py; LP_ONLYCUBE=1 3 cm cube variants only; LP_BLK_W). v1.8 (LP_CENTER_W grasp the body middle, LP_HELDAR_W calm arm while held, LP_MINW smallest width, LP_REGRASP_W penalty for opening the jaws next to the object without a lift). v1.7 (LP_EP_S episode length in s, LP_CONEOBS=1 keeps the cone-flag input when LP_CONES=0; arm speed cap = LP_ARM_VEL of cfg.py). v1.4 (LP_CAM=1: camera-like noise on the object observations, see lift_mdp.py) + v1.3 (LP_LYING=N adds N sets of 6 LYING cylinders, 80-120 mm long, axis horizontal, random heading: the observation grows by 3 numbers [length, cos 2a, sin 2a] (34 in total, pad the checkpoint with pad_ckpt.py N_NEW=3) and LP_ALIGN_W pays the jaws for closing across the diameter; unset = v1.2). v1.2 (LP_STILL_W adds a penalty on TCP speed while the object is held raised, so the hand stops wandering after the lift; unset = v1.1). v1.1 (LP_ZONE_W adds a penalty for holding the object raised inside the base zone; the zone size is LP_MIN_BASE_DIST, read by lift_mdp.py v1.1). v1.0 (LP_SLIP_W / LP_DROP_W add a held-object slip penalty and a drop penalty, LP_CF_W sets the close_far weight; all unset = v0.9). v0.9 (LP_SMALL_DUP=N adds N extra copies of the 15 mm cube and the 16 mm sphere to the LP_SHAPES variant list; unset = v0.8). v0.8 (L3b-2: LP_DESC=1 adds the 5-number object descriptor [width, height, shape one-hot] to the policy observation, appended LAST so a padded v0.7 checkpoint still loads). v0.7 (L3b: LP_SHAPES=1 spawns a different object per env (cubes 15-40 mm, spheres, upright cylinders) with per-env rest height and grasp closure; unset = identical to v0.6). v0.6 (L3a: LP_RAND_MASS / LP_RAND_MU randomize the cube mass and friction per env at startup; v0.5: f3 replay: cube held between the jaws and lifted, but the arm folds back onto the body and sits at the joint limits, fast motion: the lift band is now 4 cm .. LP_MAX_H, joint-limit proximity penalty LP_JL_W; v0.4: f2 replay: the policy reaches (88 % of steps within 2 cm) and closes to ~0.5 = the cube width but never lifts; grasp now saturates at closure 0.5 (close_sat) and a carry_up reward pays raising the TCP while holding; v0.3: adds reach_fine, close_when_far and object_speed penalties after the f1 replay: arm flailed, closed the jaws in the air and pushed the cube; v0.2: v0.1 smoke test ran but all rewards were 0: the reach kernel std 0.05 was far too narrow for the start distance; v0.2 adds a wide reach term).

Built on the validated Reach env (cfg.py): same robot / physics / PPO settings, plus a rigid cube, a binary jaw action and
object terms from lift_mdp.py. Env vars (defaults in brackets), so one qsub line can sweep them:
  LP_TABLE_H     m   height of a low platform in front of the robot [0.0 = cube lies on the floor]
  LP_JAW_FORCE   N   jaw drive force cap = grip force limit        [1.5]   (URDF jaw limit is 2.0)
  LP_OBJ_MASS    kg  cube mass [0.03]      LP_OBJ_SIZE  m  cube edge [0.03]      LP_OBJ_MU  friction [0.5]
  LP_LIFT_H      m   lift target height above the rest pose [0.04]
  LP_MAX_H       m   no lift / carry reward above this height [0.08]     LP_JL_W  weight of the joint-limit proximity penalty [-0.2]
  LP_RAND_MASS "lo,hi" kg  per-env cube mass, uniform, set once at startup [unset = off]     LP_RAND_MU "lo,hi"  per-env cube friction (static = dynamic) [unset = off]
  LP_SHAPES      1 = L3b mixed objects (14 variants, one per env, assigned by the cloner) [unset = single 30 mm cube]     LP_REPLICATE  0 = scene.replicate_physics False (try if LP_SHAPES fails to build) [unset = default]
  LP_DESC        1 = (with LP_SHAPES) add the object descriptor [width/0.04, height/0.04, cuboid, sphere, cylinder] to the policy observation [unset = observation as in v0.7]
  LP_REACH_STD  m   width of the wide reach term (1 - tanh(d / std)) [0.3]; the narrow term (std 0.05) is kept
  LP_TCP_X/Y/Z   m   tool centre point offset in the guide_rod_link frame [-0.003, 0.0, 0.020] (between the jaw pads; UNVERIFIED)
Plus all LP_* of cfg.py (LP_ARM_EFFORT, LP_ARM_VEL, LP_AR_W, LP_JV_W, LP_LR, LP_SCHED).
Quaternions are (x, y, z, w). Robot spawns at the env origin; base_link is 0.054 m above the floor (z = 0 is the floor).
"""
import os

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import RigidBodyMaterialCfg
from isaaclab.utils import configclass, replace

from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from . import lift_mdp
from .cfg import ARM_JOINTS, EE_BODY, LANDERPI_CFG, LanderPiReachEnvCfg, LanderPiReachPPORunnerCfg

TABLE_H = float(os.environ.get("LP_TABLE_H", "0.0"))
JAW_FORCE = float(os.environ.get("LP_JAW_FORCE", "1.5"))
OBJ_MASS = float(os.environ.get("LP_OBJ_MASS", "0.03"))
OBJ_SIZE = float(os.environ.get("LP_OBJ_SIZE", "0.03"))
OBJ_MU = float(os.environ.get("LP_OBJ_MU", "0.5"))
LIFT_H = float(os.environ.get("LP_LIFT_H", "0.04"))
MAX_H = float(os.environ.get("LP_MAX_H", "0.08"))     # m, no lift reward above this height
JL_W = float(os.environ.get("LP_JL_W", "-0.2"))       # weight of the joint-limit proximity penalty (0 = off)
def _rng(name):
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    lo, hi = (float(x) for x in v.split(","))
    return (lo, hi)


RAND_MASS = _rng("LP_RAND_MASS")
RAND_MU = _rng("LP_RAND_MU")
SHAPES = os.environ.get("LP_SHAPES", "0") == "1"
SMALL_DUP = int(os.environ.get("LP_SMALL_DUP", "0"))   # v0.9: extra copies of the 15 mm cube and the 16 mm sphere in the variant list (0 = identical to v0.8)
SLIP_W = float(os.environ.get("LP_SLIP_W", "0"))     # v1.0: weight of the held-object slip penalty (negative; 0 = term not created)
DROP_W = float(os.environ.get("LP_DROP_W", "0"))     # v1.0: weight of the drop penalty (negative; 0 = term not created)
CF_W = float(os.environ.get("LP_CF_W", "-0.5"))      # v1.0: weight of close_far (v0.9 value -0.5)
BOXES = int(os.environ.get("LP_BOXES", "0"))        # v1.6: number of sets of 5 rectangular boxes (long x short x tall, mm: 40x20x40, 60x25x25, 80x22x22, 50x30x20, 60x35x40)
CONES = int(os.environ.get("LP_CONES", "0"))        # v1.6: number of sets of 3 cones (apex up, base diameter 30/35/40 mm, 40 mm tall); adds 1 observation (cone flag)
LYING = int(os.environ.get("LP_LYING", "0"))        # v1.3: number of sets of 6 lying-cylinder variants (0 = off)
ALIGN_W = float(os.environ.get("LP_ALIGN_W", "0"))   # v1.3: weight of the jaw-axis alignment reward for lying cylinders (positive; 0 = term not created)
CENTER_W = float(os.environ.get("LP_CENTER_W", "0"))   # v1.8: weight of grasp_center (positive; 0 = off)
HELDUP = float(os.environ.get("LP_HELDUP", "0.05"))   # v1.8: object height (m over rest) above which the held_still / held_action_rate penalties apply (m1 learned to stay just below 0.05: use 0.03)
MINW = float(os.environ.get("LP_MINW", "0"))   # v1.8: smallest object width (m) in the variant list; cubes / spheres / lying cylinders narrower than this are left out (upright cylinders are kept)
WEAKDUP = int(os.environ.get("LP_WEAKDUP", "0"))   # v1.9: extra copies of the weak variants (upright cylinder 30 mm, box 50x30x20, lying cylinders 20x80, 20x120, 25x100)
SPAWNZ = float(os.environ.get("LP_SPAWNZ", "0"))   # v2.0: m, added to the object spawn height (0.025): -0.008 lets small objects (lying cylinders) drop only a few mm, so they do not roll away at the start
REGRASP_W = float(os.environ.get("LP_REGRASP_W", "0"))   # v1.8: weight of regrasp_open (negative; 0 = off)
HELDAR_W = float(os.environ.get("LP_HELDAR_W", "0"))   # v1.8: weight of held_action_rate (negative; 0 = off)
STILL_W = float(os.environ.get("LP_STILL_W", "0"))   # v1.2: weight of the hold-still penalty (negative; 0 = term not created)
ZONE_W = float(os.environ.get("LP_ZONE_W", "0"))     # v1.1: weight of the base-zone penalty (negative; 0 = term not created)
REPL = os.environ.get("LP_REPLICATE", "")
J1RULE = os.environ.get("LP_J1RULE", "0") == "1"      # v2.3: joint1 state machine + max-2-motors / no-dithering filter (j1rule.py); policy keeps 35 inputs / 6 outputs
ONLYCUBE = os.environ.get("LP_ONLYCUBE", "0") == "1"  # v2.3: with LP_SHAPES=1 the variant list is replaced by 3 cubes of LP_OBJ_SIZE (red, green, sky blue); keep LP_LYING=1 LP_DESC=1 LP_CONEOBS=1 so the observation stays 35
REV_W = float(os.environ.get("LP_REV_W", "0"))        # v2.4: weight of reversal_events (negative; 0 = off)
BLK_W = float(os.environ.get("LP_BLK_W", "0"))        # v2.3: weight of blocked_motion (negative; 0 = off)
DESC = os.environ.get("LP_DESC", "0") == "1"
# ---- v2.5 (TASK_187) switches, all default OFF
HOME = [float(x) for x in os.environ.get("LP_HOME", "").split(",")] if os.environ.get("LP_HOME", "").strip() else None   # rad j1..j5 reset pose
HOME_NOISE = float(os.environ.get("LP_HOME_NOISE", "0.1"))
LPSET = os.environ.get("LP_SET", "").strip()          # "" = old behaviour | cube | cube_egg | demo
EGG_MASS = _rng("LP_EGG_MASS") or (0.045, 0.065)
EGG_MU = _rng("LP_EGG_MU") or (0.25, 0.7)
FRAG = os.environ.get("LP_FRAG", "0") == "1"
FRAG_F_LO = float(os.environ.get("LP_FRAG_F_LO", "1.0"))
FRAG_F_HI = float(os.environ.get("LP_FRAG_F_HI", "1.6"))
FRAG_SOFT = float(os.environ.get("LP_FRAG_SOFT", "1.0"))
CRUSH_W = float(os.environ.get("LP_CRUSH_W", "0"))
REACH_STD = float(os.environ.get("LP_REACH_STD", "0.3"))
TCP = (float(os.environ.get("LP_TCP_X", "-0.003")), float(os.environ.get("LP_TCP_Y", "0.0")),
       float(os.environ.get("LP_TCP_Z", "0.020")))

JAWS = ["left_jaw_joint", "right_jaw_joint"]
REST_Z = TABLE_H + OBJ_SIZE / 2.0          # cube centre height above the floor when resting
OBJ_X, OBJ_Y = float(os.environ.get("LP_OBJX", "0.18")), float(os.environ.get("LP_OBJY", "0.0"))                   # nominal cube position in the env frame (robot root x forward)
RNG_X = float(os.environ.get("LP_RNGX", "0.04"))   # reset half range x (m); default = old hardcoded value
RNG_Y = float(os.environ.get("LP_RNGY", "0.06"))   # reset half range y (m); default = old hardcoded value



# NOTE: never share one SceneEntityCfg object between terms (with regex names the 2nd resolve raises ValueError) -> factories.
def _ee():
    return SceneEntityCfg("robot", body_names=[EE_BODY])


def _jaws():
    return SceneEntityCfg("robot", joint_names=list(JAWS))


def _arm5():
    return SceneEntityCfg("robot", joint_names=["joint1", "joint2", "joint3", "joint4", "joint5"])


def _arm_and_jaws():
    return SceneEntityCfg("robot", joint_names=[ARM_JOINTS, *JAWS])


@configclass
class LanderPiLiftEnvCfg(LanderPiReachEnvCfg):
    """LanderPi lift: reach, grasp and lift a 3 cm cube."""

    def __post_init__(self):
        super().__post_init__()   # Reach setup (robot, physics, arm action, smoothness curriculum)

        self.episode_length_s = float(os.environ.get("LP_EP_S", "10.0"))   # v1.7: longer episodes for a slower arm (LP_ARM_VEL caps the arm joint speed, read by cfg.py)

        # ---- robot: jaw drive force = grip force limit (copy the actuator dict, do not edit the shared cfg)
        robot = replace(LANDERPI_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        actuators = dict(robot.actuators)
        actuators["jaws"] = ImplicitActuatorCfg(
            joint_names_expr=JAWS, joint_effort_limit=JAW_FORCE, stiffness=2000.0, damping=20.0)
        robot.actuators = actuators
        self.scene.robot = robot

        # ---- scene: optional low platform + the cube
        if TABLE_H > 0.0:
            self.scene.table = AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/Table",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.24, 0.0, TABLE_H / 2.0)),
                spawn=sim_utils.CuboidCfg(
                    size=(0.20, 0.30, TABLE_H),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
                ),
            )
        else:
            self.scene.table = None
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            spawn=sim_utils.CuboidCfg(
                size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE),
                physics_material=RigidBodyMaterialCfg(static_friction=OBJ_MU, dynamic_friction=OBJ_MU),
                rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=0,
                                              disable_gravity=False),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=OBJ_MASS),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(OBJ_X, OBJ_Y, REST_Z)),
        )
        if SHAPES:
            # L3b: one object variant per env (Isaac Lab cloner assigns the variants). Spawn 25 mm above the floor, the object drops onto it
            # (all variants are <= 40 mm tall, so at most 20 mm of fall); rest height / width / grasp closure are measured by assign_object_props.
            def _phys():
                return dict(
                    physics_material=RigidBodyMaterialCfg(static_friction=OBJ_MU, dynamic_friction=OBJ_MU),
                    rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=0, disable_gravity=False),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                    mass_props=sim_utils.MassCfg(mass=OBJ_MASS),
                )

            variants = []
            for e in tuple(x for x in (0.015, 0.020, 0.025, 0.030, 0.035, 0.040) if x >= MINW - 1e-9):      # cubes: edge
                variants.append(sim_utils.CuboidCfg(size=(e, e, e), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)), **_phys()))
            for r in tuple(x for x in (0.008, 0.010, 0.0125, 0.015, 0.020) if 2.0 * x >= MINW - 1e-9):            # spheres: diameter 16..40 mm
                variants.append(sim_utils.SphereCfg(radius=r, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.1)), **_phys()))
            for r in (0.008, 0.010, 0.015):                           # upright cylinders, 40 mm tall: diameter 16, 20, 30 mm
                variants.append(sim_utils.CylinderCfg(radius=r, height=0.040, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
            for _ in range(SMALL_DUP):                                # v0.9: oversample the two smallest objects (cube 15 mm, sphere 16 mm)
                variants.append(sim_utils.CuboidCfg(size=(0.015, 0.015, 0.015), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)), **_phys()))
                variants.append(sim_utils.SphereCfg(radius=0.008, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.1)), **_phys()))
            for _ in range(LYING):                                    # v1.3: lying cylinders (axis X, rotated about Z by the reset yaw): diameter x length in mm
                for r, ln in tuple(x for x in ((0.008, 0.100), (0.010, 0.080), (0.010, 0.120), (0.0125, 0.100), (0.015, 0.080), (0.015, 0.120)) if 2.0 * x[0] >= MINW - 1e-9):
                    variants.append(sim_utils.CylinderCfg(radius=r, height=ln, axis="X", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
            for _ in range(BOXES):                                    # v1.6: boxes (long side along X, rotated about Z by the reset yaw)
                for sz in ((0.040, 0.020, 0.040), (0.060, 0.025, 0.025), (0.080, 0.022, 0.022), (0.050, 0.030, 0.020), (0.060, 0.035, 0.040)):
                    variants.append(sim_utils.CuboidCfg(size=sz, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)), **_phys()))
            for _ in range(WEAKDUP):                                  # v1.9: oversample the weak variants
                variants.append(sim_utils.CylinderCfg(radius=0.015, height=0.040, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
                variants.append(sim_utils.CuboidCfg(size=(0.050, 0.030, 0.020), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.4, 1.0)), **_phys()))
                for r, ln in ((0.010, 0.080), (0.010, 0.120), (0.0125, 0.100)):
                    variants.append(sim_utils.CylinderCfg(radius=r, height=ln, axis="X", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
            for _ in range(CONES):                                    # v1.6: cones, apex up
                for r in (0.015, 0.0175, 0.020):
                    variants.append(sim_utils.ConeCfg(radius=r, height=0.040, axis="Z", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.2, 0.7)), **_phys()))
            if ONLYCUBE:
                variants = [sim_utils.CuboidCfg(size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c), **_phys())
                            for c in ((0.9, 0.1, 0.1), (0.1, 0.7, 0.2), (0.4, 0.75, 0.95))]
                print(f"[ONLYCUBE] {len(variants)} cube variants of {OBJ_SIZE * 1000:.0f} mm (red, green, sky blue)", flush=True)
            if LPSET:
                if LPSET not in ("cube", "cube_egg", "demo"):
                    raise ValueError(f"LP_SET={LPSET!r}: use cube, cube_egg or demo")
                cols = ((0.9, 0.1, 0.1), (0.1, 0.7, 0.2), (0.4, 0.75, 0.95))
                cubes = [sim_utils.CuboidCfg(size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c), **_phys()) for c in cols]
                variants = list(cubes) if LPSET == "cube" else cubes + [sim_utils.CuboidCfg(size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c), **_phys()) for c in cols]
                if LPSET in ("cube_egg", "demo"):
                    egg_col = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.9, 0.75))
                    for ax in ("X", "X", "Z", "Z"):   # egg = capsule r 21.5 mm, cylindrical part 20 mm (63 x 43 mm): 2 lying + 2 standing
                        variants.append(sim_utils.CapsuleCfg(radius=0.0215, height=0.020, axis=ax, visual_material=egg_col, **_phys()))
                if LPSET == "demo":
                    for r in (0.0125, 0.015, 0.0175):   # upright cylinders 60 mm tall
                        variants.append(sim_utils.CylinderCfg(radius=r, height=0.060, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
                    for r, ln in ((0.0125, 0.080), (0.015, 0.100), (0.0175, 0.080)):   # lying cylinders (axis X)
                        variants.append(sim_utils.CylinderCfg(radius=r, height=ln, axis="X", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.8, 0.3)), **_phys()))
                print(f"[V25] LP_SET={LPSET}: {len(variants)} object variants", flush=True)
            self.scene.object = RigidObjectCfg(
                prim_path="{ENV_REGEX_NS}/Object",
                spawn=sim_utils.MultiAssetSpawnerCfg(assets_cfg=variants),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(OBJ_X, OBJ_Y, TABLE_H + 0.025)),
            )
            if REPL == "0":
                self.scene.replicate_physics = False

        # ---- the Reach pose command is not used any more (kept as an inert term so the managers still build)
        self.commands.ee_pose.debug_vis = False

        # ---- actions: 5 arm joints (from Reach) + one binary jaw command (action < 0 closes, as in Isaac Lab's BinaryJointAction)
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=JAWS,
            open_command_expr={"left_jaw_joint": 0.0, "right_jaw_joint": 0.0},
            close_command_expr={"left_jaw_joint": lift_mdp.JAW_TRAVEL, "right_jaw_joint": -lift_mdp.JAW_TRAVEL},
        )

        # ---- observations: arm + jaw joints, cube position, TCP->cube vector, last action
        pol = self.observations.policy
        pol.joint_pos.params["asset_cfg"] = _arm_and_jaws()
        pol.joint_vel.params["asset_cfg"] = _arm_and_jaws()
        if os.environ.get("LP_CMDOBS", "0") == "1":   # v2.2: joint inputs = COMMANDED targets (same 7 joints, same shape; noise cfg kept). unset/0 = measured joint_pos_rel / joint_vel_rel as before
            pol.joint_pos.func = lift_mdp.cmd_joint_pos_rel
            if os.environ.get("LP_CMD_VEL", "1") == "1":   # 1 = command difference / step_dt (clipped at LP_ARM_VEL); 0 = keep the physical joint_vel_rel
                pol.joint_vel.func = lift_mdp.cmd_joint_vel_rel
            print(f"[CMDOBS] joint_pos = commanded target, joint_vel = {'command difference' if os.environ.get('LP_CMD_VEL', '1') == '1' else 'physical (joint_vel_rel)'}, "
                  f"offset U(0,{lift_mdp.CMD_OFF}) rad, vel clip {lift_mdp.CMD_VCLIP} rad/s", flush=True)
        pol.pose_command = None
        # v1.4: LP_CAM=1 replaces the ground-truth object terms by camera-like estimates (noise, 10 Hz hold, latency, dropouts); same observation layout
        if lift_mdp.CAM:
            pol.object_pos_b = ObsTerm(func=lift_mdp.object_pos_b_cam)
            pol.tcp_to_object_b = ObsTerm(func=lift_mdp.tcp_to_object_b_cam, params={"ee_cfg": _ee(), "offset": TCP})
        else:
            pol.object_pos_b = ObsTerm(func=lift_mdp.object_pos_b)
            pol.tcp_to_object_b = ObsTerm(func=lift_mdp.tcp_to_object_b, params={"ee_cfg": _ee(), "offset": TCP})
        if SHAPES and DESC:
            pol.object_desc = ObsTerm(func=lift_mdp.object_descriptor_cam if lift_mdp.CAM else lift_mdp.object_descriptor)   # appended last: width, height, shape one-hot (5)
        if SHAPES and DESC and LYING > 0:
            pol.object_lying = ObsTerm(func=lift_mdp.object_lying_cam if lift_mdp.CAM else lift_mdp.object_lying)      # v1.3, appended after the descriptor: [length, cos 2a, sin 2a] (3)
        if SHAPES and DESC and (CONES > 0 or int(os.environ.get("LP_CONEOBS", "0")) > 0):   # v1.7: LP_CONEOBS=1 keeps the (always 0) cone flag input without cone variants
            pol.object_cone = ObsTerm(func=lift_mdp.object_cone_cam if lift_mdp.CAM else lift_mdp.object_cone)   # v1.6: appended LAST (1): cone flag
        if lift_mdp.CAM:
            print(f"[CAM] camera-like perception noise ON: scale {lift_mdp.CAM_SCALE} | pos bias {lift_mdp.CAM_BIAS*1000:.1f} mm, noise {lift_mdp.CAM_POS*1000:.1f} mm, period {lift_mdp.CAM_PERIOD} steps, "
                  f"delay 0-{lift_mdp.CAM_DELAY_MAX} steps, drop {lift_mdp.CAM_DROP}, outlier p {lift_mdp.CAM_OUT_P} x {lift_mdp.CAM_OUT*1000:.0f} mm, size {lift_mdp.CAM_SIZE*1000:.1f} mm, "
                  f"heading {lift_mdp.CAM_HEAD:.3f} rad, wrong class p {lift_mdp.CAM_MISCLS}", flush=True)

        # ---- events: arm joints reset around the default pose (as Reach), jaws open, cube placed at random
        self.events.reset_jaws = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0), "asset_cfg": _jaws()},
        )
        self.events.reset_object = EventTerm(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-RNG_X, RNG_X), "y": (-RNG_Y, RNG_Y), "z": (SPAWNZ, SPAWNZ), "yaw": (0.0, 3.1416 if LYING > 0 else 0.785)},
                "velocity_range": {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)},
                "asset_cfg": SceneEntityCfg("object"),
            },
        )

        if SHAPES:
            self.events.obj_props = EventTerm(func=lift_mdp.assign_object_props, mode="startup", params={"object_name": "object", "table_h": TABLE_H})
        if LPSET and not SHAPES:
            raise ValueError("LP_SET needs LP_SHAPES=1")
        if LPSET and LPSET != "cube":   # v2.5: tall objects / eggs start at rest height (spawn centre 17 mm would be inside the floor)
            self.events.lift_to_rest = EventTerm(func=lift_mdp.lift_to_rest, mode="reset", params={"clearance": 0.002})
            print("[V25] lift_to_rest reset event ON (objects whose rest height is above the spawn height are raised to rest + 2 mm)", flush=True)
        if HOME is not None:   # v2.5: arm reset around LP_HOME instead of the default (straight up); action offset stays 0
            if len(HOME) != 5:
                raise ValueError(f"LP_HOME needs 5 values, got {HOME}")
            self.events.reset_robot_joints = EventTerm(
                func=lift_mdp.reset_joints_home, mode="reset",
                params={"home": tuple(HOME), "noise": HOME_NOISE,
                        "asset_cfg": SceneEntityCfg("robot", joint_names=["joint1", "joint2", "joint3", "joint4", "joint5"], preserve_order=True)})
            print(f"[V25] HOME reset ON: {HOME} +- {HOME_NOISE} rad (init_state / action offset unchanged = 0)", flush=True)

        # ---- L3a randomization (startup, once per env; the Isaac Lab 3.0 terms are class terms, min_mass must be passed explicitly)
        if RAND_MASS is not None:
            self.events.rand_mass = EventTerm(
                func=mdp.randomize_rigid_body_mass,
                mode="startup",
                params={"asset_cfg": SceneEntityCfg("object"), "mass_distribution_params": RAND_MASS,
                        "operation": "abs", "distribution": "uniform", "recompute_inertia": True, "min_mass": 1e-3},
            )
        if RAND_MU is not None:
            self.events.rand_mu = EventTerm(
                func=mdp.randomize_rigid_body_material,
                mode="startup",
                params={"asset_cfg": SceneEntityCfg("object"), "static_friction_range": RAND_MU,
                        "dynamic_friction_range": RAND_MU, "restitution_range": (0.0, 0.0),
                        "num_buckets": 64, "make_consistent": True},
            )

        if LPSET in ("cube_egg", "demo"):   # v2.5: egg mass / friction (after rand_mass / rand_mu, overrides them for egg envs)
            self.events.egg_props = EventTerm(func=lift_mdp.egg_props, mode="startup", params={"mass_range": EGG_MASS, "mu_range": EGG_MU})
            print(f"[V25] egg_props ON: egg mass {EGG_MASS} kg, friction {EGG_MU}", flush=True)
        if FRAG:
            self.events.frag_jaw = EventTerm(func=lift_mdp.frag_jaw_limits, mode="startup",
                                             params={"f_lo": FRAG_F_LO, "f_hi": FRAG_F_HI, "base": JAW_FORCE,
                                                     "jaw_cfg": SceneEntityCfg("robot", joint_names=list(JAWS), preserve_order=True)})
            print(f"[V25] FRAG ON: egg jaw force cap U({FRAG_F_LO}, {FRAG_F_HI}) N, others {JAW_FORCE} N", flush=True)
        if lift_mdp.YAWOBS:
            print("[V25] YAWOBS ON: cubes report [0, cos 4a, sin 4a] in object_lying; jaw_align also pays cubes (1 - |sin 2t|)", flush=True)
        if os.environ.get("LP_REAL_LIM", "0") == "1":
            print("[V25] REAL_LIM ON (applied in j1rule.MotionRuleAction)", flush=True)

        # ---- rewards
        self.rewards.end_effector_position_tracking = None
        self.rewards.end_effector_orientation_tracking = None
        self.rewards.success = None
        self.terminations.success = None
        self.rewards.reach_far = RewTerm(func=lift_mdp.reach_tanh, weight=1.0,
                                         params={"std": REACH_STD, "ee_cfg": _ee(), "offset": TCP})
        self.rewards.reach = RewTerm(func=lift_mdp.reach_tanh, weight=1.0,
                                     params={"std": 0.05, "ee_cfg": _ee(), "offset": TCP})
        self.rewards.reach_fine = RewTerm(func=lift_mdp.reach_tanh, weight=2.0,
                                          params={"std": 0.02, "ee_cfg": _ee(), "offset": TCP})
        self.rewards.close_far = RewTerm(func=lift_mdp.close_when_far, weight=CF_W,
                                         params={"far": 0.05, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        self.rewards.object_push = RewTerm(func=lift_mdp.object_speed, weight=-2.0, params={"cap": 0.5})
        if JL_W != 0.0:
            self.rewards.joint_limit = RewTerm(func=lift_mdp.joint_limit_proximity, weight=JL_W,
                                               params={"asset_cfg": _arm5(), "limit": 2.09, "margin": 0.85})
        self.rewards.grasp = RewTerm(func=lift_mdp.close_sat, weight=1.0,
                                     params={"near": 0.02, "sat": 0.5, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        self.rewards.carry = RewTerm(func=lift_mdp.carry_up, weight=5.0,
                                     params={"rest_z": REST_Z, "rise": 0.04, "near": 0.025, "c_lo": 0.3, "c_hi": 0.8,
                                             "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws(), "max_rise": MAX_H})
        self.rewards.lift = RewTerm(func=lift_mdp.lift_progress, weight=5.0,
                                    params={"rest_z": REST_Z, "target": LIFT_H, "gate": 0.04, "ee_cfg": _ee(), "offset": TCP})
        self.rewards.lift_success = RewTerm(func=lift_mdp.lift_success, weight=10.0,
                                            params={"rest_z": REST_Z, "target": LIFT_H, "gate": 0.04, "ee_cfg": _ee(), "offset": TCP, "max_h": MAX_H})

        # ---- v1.0: no slipping while held, no dropping after the lift (both off unless LP_SLIP_W / LP_DROP_W are set)
        if SLIP_W != 0.0:
            self.rewards.held_slip = RewTerm(func=lift_mdp.held_slip, weight=SLIP_W,
                                             params={"near": 0.025, "cap": 0.3, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        if ZONE_W != 0.0:
            self.rewards.base_zone = RewTerm(func=lift_mdp.object_in_zone, weight=ZONE_W, params={"rest_z": REST_Z, "up": 0.02})
        if ALIGN_W != 0.0 and LYING > 0:
            self.rewards.jaw_align = RewTerm(func=lift_mdp.jaw_axis_alignment, weight=ALIGN_W,
                                             params={"near": 0.06, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        if STILL_W != 0.0:
            self.rewards.held_still = RewTerm(func=lift_mdp.held_still, weight=STILL_W,
                                              params={"rest_z": REST_Z, "up": HELDUP, "cap": 0.5, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        if CENTER_W != 0.0:
            self.rewards.grasp_center = RewTerm(func=lift_mdp.grasp_center, weight=CENTER_W,
                                                params={"near": 0.05, "std": 0.008, "ee_cfg": _ee(), "offset": TCP})
        if HELDAR_W != 0.0:
            self.rewards.held_action_rate = RewTerm(func=lift_mdp.held_action_rate, weight=HELDAR_W,
                                                    params={"rest_z": REST_Z, "up": HELDUP, "ee_cfg": _ee(), "offset": TCP, "jaw_cfg": _jaws()})
        if REGRASP_W != 0.0:
            self.rewards.regrasp = RewTerm(func=lift_mdp.regrasp_open, weight=REGRASP_W,
                                           params={"near": 0.04, "up": 0.02, "rest_z": REST_Z, "ee_cfg": _ee(), "offset": TCP})
        if DROP_W != 0.0:
            self.rewards.drop = RewTerm(func=lift_mdp.drop_event, weight=DROP_W, params={"rest_z": REST_Z, "up": 0.03, "down": 0.01})
        if CRUSH_W != 0.0:   # v2.5
            self.rewards.crush = RewTerm(func=lift_mdp.crush, weight=CRUSH_W, params={"soft": FRAG_SOFT})
            print(f"[V25] crush reward ON: weight {CRUSH_W}, soft {FRAG_SOFT} N", flush=True)

        # ---- terminations: time out (from Reach) + object lost
        self.terminations.object_lost = DoneTerm(func=lift_mdp.object_lost, params={"rest_z": REST_Z, "max_range": 0.45})

        # ---- v2.3: stability wrapper for the arm action (joint1 rule, max 2 motors, no dithering)
        if J1RULE:
            from . import j1rule
            self.actions.arm_action = j1rule.MotionRuleActionCfg(asset_name="robot", joint_names=[ARM_JOINTS], scale=0.5, use_default_offset=True)
            if BLK_W != 0.0:
                self.rewards.blocked = RewTerm(func=j1rule.blocked_motion, weight=BLK_W)
            if REV_W != 0.0:
                self.rewards.reversal = RewTerm(func=j1rule.reversal_events, weight=REV_W)


@configclass
class LanderPiLiftPPORunnerCfg(LanderPiReachPPORunnerCfg):
    experiment_name = "lift_landerpi"
