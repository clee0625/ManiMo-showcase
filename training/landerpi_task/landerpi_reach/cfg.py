"""LanderPi Reach (Isaac Lab 3.0): move the gripper centre to a random 3D point. v0.4 (v0.2 trained as run1/run2; v0.3 = env-var caps).

v0.3 changes (realism): base spawn z 0.05 -> 0.0 (base_link sat 5 cm above the floor); arm effort / velocity limits and
the smoothness-penalty weights are read from env vars (defaults below) so one qsub line can sweep them:
  LP_ARM_EFFORT  N*m   default 2.0   (v0.2: 10; real servo ~0.59)
  LP_ARM_VEL     rad/s default 3.0   (v0.2: URDF 10, i.e. no limit; a design choice, not a datasheet value)
  LP_AR_W        final action_rate weight  default -0.05  (v0.2: -0.005 via curriculum)
  LP_JV_W        final joint_vel weight    default -0.005 (v0.2: -0.001 via curriculum)
v0.4 (PPO stability): two more env vars, defaults = old behaviour, so earlier runs reproduce exactly. Added because two
runs diverged (value loss 2->10->1e25->nan at iter ~176 and ~317) while rewards looked normal:
  LP_LR          PPO learning rate         default 1.0e-3
  LP_SCHED       PPO lr schedule           default adaptive   (use 'fixed' with LP_LR=3e-4 to stop the lr from climbing)

Based on isaaclab_tasks/core/reach/config/{franka,ur_10}. Differences from the stock Franka Reach:
  * PhysX (team decision); the stock Reach defaults to Newton/MJWarp.
  * 5-DOF arm: position only (orientation reward removed, orientation success check disabled).
  * Observations use the 5 arm joints only.
  * No table, ground at z = 0, base fixed at spawn with fix_root_link=True.

FK facts (URDF, base_link frame, x forward / z up):
  joint1 = yaw, joint2/3/4 = pitch (POSITIVE bends the arm BACKWARD), joint5 = roll (no position change).
  shoulder pivot (link2) at (0.045, -0.018, 0.101); guide_rod_link is fixed to gripper_link, midway between
  the jaws, ~1.6 cm below the URDF end_effector_link (which is not a rigid body in the USD).
  Straight-arm length pivot -> tip ~0.27 m (Hiwonder spec says 410 mm: unresolved).
"""
import os

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils import configclass, replace

from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.core.reach.reach_env_cfg import ReachEnvCfg

USD = ("/path/to/project/robots/landerpi_usd/"
       "landerpi_mecanum.usd/landerpi_mecanum/landerpi_mecanum.usda")
EE_BODY = "guide_rod_link"
ARM_JOINTS = "joint[1-5]"

ARM_EFFORT = float(os.environ.get("LP_ARM_EFFORT", "2.0"))
ARM_VEL = float(os.environ.get("LP_ARM_VEL", "3.0"))
AR_W = float(os.environ.get("LP_AR_W", "-0.05"))
JV_W = float(os.environ.get("LP_JV_W", "-0.005"))
PPO_LR = float(os.environ.get("LP_LR", "1.0e-3"))
PPO_SCHED = os.environ.get("LP_SCHED", "adaptive")

LANDERPI_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=USD,
        fix_root_link=True,   # spawner-level flag; honoured because articulation_props below is a list
        rigid_props=[
            sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
            PhysxRigidBodyCfg(max_depenetration_velocity=1.0),
        ],
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
            ),
        ],
    ),
    # z = 0: the spawn prim sits at base_footprint; base_link is 0.054 m above it (v0.2 used 0.05 -> base_link at 0.104)
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), joint_pos={".*": 0.0}),
    # Same untuned starting values as test_landerpi.py (gravity sag on joint2-4 seen with 50 / 5).
    actuators={
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=["wheel_.*_joint"], joint_effort_limit=5.0, stiffness=0.0, damping=1.0),
        "arm": ImplicitActuatorCfg(
            joint_names_expr=[ARM_JOINTS], joint_effort_limit=ARM_EFFORT, joint_velocity_limit=ARM_VEL,
            stiffness=50.0, damping=5.0),
        "jaws": ImplicitActuatorCfg(
            joint_names_expr=["left_jaw_joint", "right_jaw_joint"], joint_effort_limit=20.0,
            stiffness=2000.0, damping=20.0),
        "linkage": ImplicitActuatorCfg(
            joint_names_expr=["gripper_base_joint", "gripper_left_join", "gripper_right_joint"],
            joint_effort_limit=5.0, stiffness=20.0, damping=1.0),
    },
)


@configclass
class LanderPiReachEnvCfg(ReachEnvCfg):
    """LanderPi reach: gripper centre to a random point (position only)."""

    def __post_init__(self):
        super().__post_init__()

        # physics: PhysX instead of the stock default (Newton / MJWarp)
        self.sim.physics = PhysxCfg(bounce_threshold_velocity=0.2)

        # scene: no table, ground at z = 0, our robot
        self.scene.table = None
        self.scene.ground.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.robot = replace(LANDERPI_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        # actions: the 5 arm joints (jaws / wheels are not commanded in Reach)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[ARM_JOINTS], scale=0.5, use_default_offset=True
        )

        # observations: arm joints only -> 5 + 5 + 7 (pose command) + 5 (last action) = 22
        self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        self.observations.policy.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])

        # reset: small random offsets around the default pose (arm straight up)
        self.events.reset_robot_joints = replace(
            self.events.reset_robot_joints,
            func=mdp.reset_joints_by_offset,
            params={
                "position_range": (-0.3, 0.3),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
            },
        )

        # command: target box in the robot ROOT frame (= base_link; the floor is at z = -0.054).
        # Conservative: every corner is <= ~0.23 m from the shoulder pivot. Widen if it is too easy.
        self.commands.ee_pose.body_name = EE_BODY
        self.commands.ee_pose.ranges.pos_x = (0.10, 0.22)
        self.commands.ee_pose.ranges.pos_y = (-0.08, 0.08)
        self.commands.ee_pose.ranges.pos_z = (0.02, 0.22)
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (0.0, 0.0)
        self.commands.ee_pose.ranges.yaw = (0.0, 0.0)
        self.commands.ee_pose.position_success_threshold = 0.03
        self.commands.ee_pose.orientation_success_threshold = 10.0  # > pi: orientation never blocks success

        # rewards: position only
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = [EE_BODY]
        self.rewards.end_effector_orientation_tracking = None
        self.terminations.success = None
        self.rewards.success = RewardTermCfg(func=mdp.pose_command_success, weight=10.0, params={"command_name": "ee_pose"})
        self.rewards.joint_vel.params["asset_cfg"].joint_names = [ARM_JOINTS]

        # smoothness: the stock curriculum only goes to -0.005 / -0.001, which is tiny next to the +10 success reward
        self.curriculum.action_rate.params["weight"] = AR_W
        self.curriculum.joint_vel.params["weight"] = JV_W


@configclass
class LanderPiReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "reach_landerpi"
    run_name = ""
    actor = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=float(os.environ.get("LP_ENT", "0.01")),
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=PPO_LR,
        schedule=PPO_SCHED,
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


# [RUN15 TASK_197] LP_RESET_LR (default 0 = unchanged). With LP_RESET_LR=1, after OnPolicyRunner.load (which restores the
# optimizer state incl. the checkpoint's lr) every optimizer param group gets lr = PPO_LR and alg.learning_rate = PPO_LR.
if os.environ.get("LP_RESET_LR", "0") == "1":
    try:
        from rsl_rl.runners import OnPolicyRunner as _LpRunner

        if not getattr(_LpRunner.load, "_lp_reset_lr", False):
            _lp_orig_load = _LpRunner.load

            def _lp_load(self, *args, **kwargs):
                out = _lp_orig_load(self, *args, **kwargs)
                for _g in self.alg.optimizer.param_groups:
                    _g["lr"] = PPO_LR
                self.alg.learning_rate = PPO_LR
                print(f"[LP] LP_RESET_LR: optimizer lr set to {PPO_LR}", flush=True)
                return out

            _lp_load._lp_reset_lr = True
            _LpRunner.load = _lp_load
    except Exception as _e:  # keep the task importable
        print(f"[LP] LP_RESET_LR patch NOT applied: {_e}", flush=True)


# [RUN15 TASK_200] LP_FRESH_OPT=1: after OnPolicyRunner.load (incl. the LP_RESET_LR step above) replace the optimizer by a
# new one of the same class over the same parameters with lr = PPO_LR (Adam moments reset).
# LP_WARMUP_ITERS=N: for the first N PPO.update() calls the actor parameters (incl. the action std) have requires_grad=False,
# so only the critic is trained. Both default OFF.
LP_FRESH_OPT = os.environ.get("LP_FRESH_OPT", "0") == "1"
LP_WARMUP_ITERS = int(os.environ.get("LP_WARMUP_ITERS", "0"))
if LP_FRESH_OPT:
    try:
        from rsl_rl.runners import OnPolicyRunner as _LpRunner2

        if not getattr(_LpRunner2.load, "_lp_fresh_opt", False):
            _lp_prev_load = _LpRunner2.load

            def _lp_load_fresh(self, *args, **kwargs):
                out = _lp_prev_load(self, *args, **kwargs)
                _old = self.alg.optimizer
                _params = [p for g in _old.param_groups for p in g["params"]]
                self.alg.optimizer = type(_old)(_params, **{**_old.defaults, "lr": PPO_LR})
                self.alg.learning_rate = PPO_LR
                print(f"[LP] LP_FRESH_OPT: new optimizer lr {PPO_LR}", flush=True)
                return out

            _lp_load_fresh._lp_fresh_opt = True
            _LpRunner2.load = _lp_load_fresh
    except Exception as _e:
        print(f"[LP] LP_FRESH_OPT patch NOT applied: {_e}", flush=True)
if LP_WARMUP_ITERS > 0:
    try:
        from rsl_rl.algorithms import PPO as _LpPPO

        if not getattr(_LpPPO.update, "_lp_warmup", False):
            _lp_orig_update = _LpPPO.update
            _lp_wu = {"n": 0}

            def _lp_update(self, *args, **kwargs):
                _inner = _lp_wu.get("inner") or _lp_orig_update   # [TASK_210] KL-anchor update if installed, else original
                if _lp_wu["n"] >= LP_WARMUP_ITERS:
                    return _inner(self, *args, **kwargs)
                if _lp_wu["n"] == 0:
                    print(f"[LP] LP_WARMUP_ITERS: actor frozen for first {LP_WARMUP_ITERS} updates", flush=True)
                _ap = list(self._raw_actor.parameters())
                for _p in _ap:
                    _p.requires_grad_(False)
                try:
                    out = _inner(self, *args, **kwargs)
                finally:
                    for _p in _ap:
                        _p.requires_grad_(True)
                _lp_wu["n"] += 1
                if _lp_wu["n"] == LP_WARMUP_ITERS:
                    print("[LP] warm-up finished", flush=True)
                return out

            _lp_update._lp_warmup = True
            _lp_update._lp_orig = _lp_orig_update
            _LpPPO.update = _lp_update
    except Exception as _e:
        print(f"[LP] LP_WARMUP_ITERS patch NOT applied: {_e}", flush=True)


# [RUN15 TASK_210] + LP_EVAL_BEST_MIN_IT=<k> (default 0): model_best.pt only from evals with it >= k; LP_WARMUP_ITERS now wraps the KL update.
# [RUN15 TASK_209] Both default OFF (variables unset = old code path, nothing patched).
# LP_KL_ANCHOR=<coef> (set, any value): PPO.update is replaced by the SAME source text (inspect.getsource of the installed
#   rsl_rl ppo.py) with one added statement after the line that adds the entropy term:
#     if coef != 0: loss = loss + coef * mean KL(frozen || current) over the minibatch
#   The frozen policy is a deepcopy of the actor taken at the first update() call, i.e. the loaded checkpoint (the actor is not
#   changed before the first update). With coef 0 the added statement is skipped (used for the reproduction check).
# LP_EVAL_EVERY=<N> (> 0): after update 0 (= start policy) and after every N-th update, a deterministic eval on the TRAINING
#   env: env.reset(), 900 steps (LP_EVAL_STEPS) with actor(obs) (mean action), G = share of envs 0..LP_EVAL_ENVS-1 (256) with
#   (j1rule phase DONE) AND lift_ok (cube height over rest >= 0.04 and |cube - TCP| < 0.04, same constants as eval_lp_lift_v7)
#   at some step. Then env.reset(), random episode_length_buf (as init_at_random_ep_len), common_step_counter restored, and the
#   next act() uses the fresh observation. Logs "[EVALG] it=<k> G=<value>"; saves model_best.pt (runner.save) for the highest G.
LP_KL_ANCHOR_SET = "LP_KL_ANCHOR" in os.environ
LP_KL_COEF = float(os.environ.get("LP_KL_ANCHOR", "0") or "0")
LP_EVAL_EVERY = int(os.environ.get("LP_EVAL_EVERY", "0") or "0")
if LP_KL_ANCHOR_SET or LP_EVAL_EVERY > 0:
    try:
        import copy as _lp_copy
        import inspect as _lp_inspect
        import textwrap as _lp_tw

        import torch as _lp_torch
        import rsl_rl.algorithms.ppo as _lp_ppo_mod
        from rsl_rl.algorithms import PPO as _LpPPO9
        from rsl_rl.runners import OnPolicyRunner as _LpRunner9

        _LPS = {"n": 0, "runner": None, "fresh_obs": None, "best": -1.0, "kl_sum": 0.0, "kl_n": 0}

        if LP_KL_ANCHOR_SET and not getattr(_LpPPO9.update, "_lp_kl", False):
            _src = _lp_tw.dedent(_lp_inspect.getsource(getattr(_LpPPO9.update, "_lp_orig", _LpPPO9.update)))
            _key = "loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()"
            _lines = _src.split("\n")
            _hits = [i for i, l in enumerate(_lines) if l.strip() == _key]
            if len(_hits) != 1:
                raise RuntimeError(f"entropy loss line found {len(_hits)} times in PPO.update")
            _ind = _lines[_hits[0]][: len(_lines[_hits[0]]) - len(_lines[_hits[0]].lstrip())]
            _lines.insert(_hits[0] + 1, _ind + "if _LP_KL_COEF != 0.0: loss = loss + _LP_KL_COEF * _lp_kl_term(self, batch, distribution_params)")
            _ns = dict(vars(_lp_ppo_mod))

            def _lp_kl_term(alg, batch, distribution_params):
                anchor = alg._lp_anchor
                with _lp_torch.no_grad():
                    anchor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
                    a_params = tuple(p[: distribution_params[0].shape[0]].detach() for p in anchor.output_distribution_params)
                kl = alg.actor.get_kl_divergence(a_params, distribution_params).mean()
                _LPS["kl_sum"] += float(kl.detach()); _LPS["kl_n"] += 1
                return kl

            _ns.update(_LP_KL_COEF=LP_KL_COEF, _lp_kl_term=_lp_kl_term)
            exec(compile("\n".join(_lines), _lp_ppo_mod.__file__ + " [LP_KL_ANCHOR]", "exec"), _ns)
            _lp_upd_src = _ns["update"]

            def _lp_update_kl(self, *args, **kwargs):
                if not hasattr(self, "_lp_anchor"):
                    self._lp_anchor = _lp_copy.deepcopy(self._raw_actor)
                    for _p in self._lp_anchor.parameters():
                        _p.requires_grad_(False)
                    print(f"[LP] LP_KL_ANCHOR: frozen copy of the actor taken, coef {LP_KL_COEF}", flush=True)
                _LPS["kl_sum"], _LPS["kl_n"] = 0.0, 0
                out = _lp_upd_src(self, *args, **kwargs)
                _LPS["kl_upd"] = _LPS.get("kl_upd", 0) + 1
                if _LPS["kl_n"]:
                    print(f"[KLA] update {_LPS['kl_upd']} mean KL(frozen||current) {_LPS['kl_sum'] / _LPS['kl_n']:.6f} coef {LP_KL_COEF}", flush=True)
                return out

            _lp_update_kl._lp_kl = True
            if getattr(_LpPPO9.update, "_lp_warmup", False):   # [TASK_210] warm-up wrapper stays outermost, calls the KL update
                _lp_wu["inner"] = _lp_update_kl
                print("[LP] LP_KL_ANCHOR: installed inside the LP_WARMUP_ITERS wrapper", flush=True)
            else:
                _LpPPO9.update = _lp_update_kl
            print(f"[LP] LP_KL_ANCHOR patch applied (coef {LP_KL_COEF})", flush=True)

        if LP_EVAL_EVERY > 0 and not getattr(_LpPPO9.act, "_lp_evalg", False):
            _EV_BEST_MIN = int(os.environ.get("LP_EVAL_BEST_MIN_IT", "0"))   # [TASK_210] evals with it < this are not candidates for model_best.pt
            _EV_STEPS = int(os.environ.get("LP_EVAL_STEPS", "900"))
            _EV_ENVS = int(os.environ.get("LP_EVAL_ENVS", "256"))
            _EV_REST = float(os.environ.get("REC_REST_Z", "0.015"))
            _EV_LIFT = float(os.environ.get("REC_LIFT_H", "0.04"))
            _EV_TCP = (float(os.environ.get("LP_TCP_X", "-0.003")), float(os.environ.get("LP_TCP_Y", "0.0")),
                       float(os.environ.get("LP_TCP_Z", "0.020")))

            def _lp_t(x):
                try:
                    import warp as _wp

                    if isinstance(x, _wp.array):
                        return _wp.to_torch(x)
                except Exception:
                    pass
                if hasattr(x, "torch") and not hasattr(x, "detach"):
                    return x.torch
                return x

            def _lp_eval(alg, k):
                import time as _time

                runner = _LPS["runner"]
                env = runner.env
                base = env.unwrapped
                robot, obj = base.scene["robot"], base.scene["object"]
                bnames = list(getattr(robot, "body_names", None) or getattr(robot.data, "body_names"))
                ee = bnames.index("guide_rod_link")
                term = base.action_manager.get_term("arm_action")
                t0 = _time.time()
                with _lp_torch.inference_mode():
                    csc = base.common_step_counter
                    obs, _ = env.reset()
                    obs = obs.to(alg.device)
                    n = base.num_envs
                    ok = _lp_torch.zeros(n, dtype=_lp_torch.bool, device=base.device)
                    rest_t = getattr(base, "lp_rest_z", None)
                    tcp_off = _lp_torch.tensor(_EV_TCP, device=base.device).expand(n, 3)
                    for _i in range(_EV_STEPS):
                        actions = alg.actor(obs)
                        obs, _r, _d, _e = env.step(actions.to(env.device))
                        obs = obs.to(alg.device)
                        opos = _lp_t(obj.data.root_pos_w)[:, :3]
                        eep = _lp_t(robot.data.body_pos_w)[:, ee, :3]
                        q = _lp_t(robot.data.body_quat_w)[:, ee, :4]
                        q = q / q.norm(dim=-1, keepdim=True)
                        xyz, w = q[:, :3], q[:, 3:4]
                        tt = 2.0 * _lp_torch.cross(xyz, tcp_off, dim=-1)
                        tcp = eep + tcp_off + w * tt + _lp_torch.cross(xyz, tt, dim=-1)
                        rest = _EV_REST if rest_t is None else _lp_t(rest_t).reshape(-1)
                        h = opos[:, 2] - rest
                        d = (opos - tcp).norm(dim=-1)
                        ok |= (_lp_t(term.phase).reshape(-1) == 3) & (h >= _EV_LIFT) & (d < 0.04)
                    g = float(ok[:_EV_ENVS].float().mean())
                    g_all = float(ok.float().mean())
                    obs, _ = env.reset()
                    base.episode_length_buf = _lp_torch.randint_like(base.episode_length_buf, high=int(base.max_episode_length))
                    base.common_step_counter = csc
                    _LPS["fresh_obs"] = obs.to(alg.device)
                print(f"[EVALG] it={k} G={g:.3f} (envs 0..{_EV_ENVS - 1}; all {n} envs {g_all:.3f}; {_EV_STEPS} steps, {_time.time() - t0:.0f} s)", flush=True)
                if k >= _EV_BEST_MIN and g > _LPS["best"]:
                    _LPS["best"] = g
                    path = os.path.join(runner.logger.log_dir, "model_best.pt")
                    runner.save(path)
                    print(f"[EVALG] new best G={g:.3f} at it={k} -> {path}", flush=True)

            _lp_prev_learn = _LpRunner9.learn

            def _lp_learn(self, *args, **kwargs):
                _LPS["runner"] = self
                return _lp_prev_learn(self, *args, **kwargs)

            _LpRunner9.learn = _lp_learn

            _lp_prev_upd9 = _LpPPO9.update

            def _lp_update_ev(self, *args, **kwargs):
                if _LPS["n"] == 0:
                    _lp_eval(self, 0)
                out = _lp_prev_upd9(self, *args, **kwargs)
                _LPS["n"] += 1
                if _LPS["n"] % LP_EVAL_EVERY == 0:
                    _lp_eval(self, _LPS["n"])
                return out

            _lp_update_ev._lp_kl = getattr(_lp_prev_upd9, "_lp_kl", False)
            _LpPPO9.update = _lp_update_ev

            _lp_prev_act = _LpPPO9.act

            def _lp_act(self, obs):
                if _LPS["fresh_obs"] is not None:
                    obs, _LPS["fresh_obs"] = _LPS["fresh_obs"], None
                return _lp_prev_act(self, obs)

            _lp_act._lp_evalg = True
            _LpPPO9.act = _lp_act
            print(f"[LP] LP_EVAL_EVERY patch applied (every {LP_EVAL_EVERY} updates, {_EV_STEPS} steps, G over {_EV_ENVS} envs)", flush=True)
    except Exception as _e:
        print(f"[LP] LP_KL_ANCHOR / LP_EVAL_EVERY patch NOT applied: {_e}", flush=True)
