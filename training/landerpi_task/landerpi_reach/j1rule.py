"""j1rule.py v1.0 (2026-11-24, planning chat) - stability wrapper for the LanderPi arm action (Isaac Lab 3.0). Env var LP_J1RULE=1 (see cfg_lift_v23.py).
Replaces the arm JointPositionAction (joint1-5, target = default + 0.5 * a) by MotionRuleAction. The POLICY keeps its 35 inputs and 6 outputs (5 arm + 1 jaw), so the ft5 checkpoint loads.
Rules (all deterministic, so the real-robot python can copy them 1:1, see j1rule_real.py):
  joint1 (the base motor of the arm) is driven by a state machine, the policy's joint1 output is IGNORED (and zeroed in the action history):
    ALIGN   (phase 0): joint1 slews at LP_J1_VEL (0.7 rad/s) to the bearing of the object seen from the joint1 axis (+ noise LP_J1_NOISE 0.02 rad); joints 2-5 hold still.
    LOCKED  (phase 1): joint1 command is CONSTANT (no motion at all) until the object is held (height >= LP_J1_HELD_H over rest AND TCP < 4 cm for LP_J1_HELD_N steps).
    RETURN  (phase 2): joint1 slews at LP_J1_RET_VEL (0.5 rad/s) to its default angle (0 = body forward = 12 o'clock); only 1 other joint may move meanwhile.
    DONE    (phase 3): joint1 stays at the default angle.
  joints 2-5: at most 2 motors move per step (joint1 counts as one while it moves); the 2 with the biggest wanted change win, a joint that already moves is preferred
    (LP_STICK 3x) so each motor goes to its angle in ONE go; a joint is not allowed to REVERSE its direction for a change smaller than LP_REV_THR (0.03 rad) unless it has been
    idle for LP_IDLE_RST steps (15); changes smaller than LP_DB (0.01 rad) are ignored; each motor slews at most LP_J_VEL (0.7 rad/s).
Reward helper: blocked_motion (sum of wanted-but-blocked angle changes, rad) -> RewTerm weight LP_BLK_W (negative).
v1.7 (TASK_187): LP_REAL_LIM=1 clamps the commanded targets to the real servo limits (joint2 +-1.3, joint3 +-1.8, joint4 +-1.65, joint5 +-LP_J5_RANGE, default 0.8);
      LP_HOME set: after a reset the action low-pass state starts at the MEASURED pose (a = (q - default) / scale), not at the first action.
v1.6: LP_J5_RANGE / LP_LIM_MARGIN command limits.
v1.5: LP_FREEZE_HELD (joints 2-5 frozen after the object is held: the r2-r5 policies hunted +-0.07 rad every 0.5 s while carrying).
v1.4: LP_START_THR start threshold for resting joints.
v1.3: LP_EMA action low-pass, LP_PERSIST persistence (both off by default).
v1.2: reversal_events reward helper (LP_REV_W in cfg_lift_v24.py).
v1.1: heading0 fixed (LP_J1_H0), align timeout 3 s, joint1 must be slow (< LP_J1_VEL_TOL) before LOCKED, lat_tcp stat.
STATUS: written without being able to run Isaac Lab; API names taken from isaaclab_src_joint_actions.txt (Isaac Lab 3.0). First run = smoke eval.
"""
import math
import os

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse


def _f(name, default):
    return float(os.environ.get(name, default))


J1_VEL = _f("LP_J1_VEL", "0.7")            # rad/s, ALIGN slew
J1_RET_VEL = _f("LP_J1_RET_VEL", "0.5")    # rad/s, RETURN slew
J1_TOL = _f("LP_J1_TOL", "0.01")           # rad, measured joint1 must be this close to the target before it is LOCKED
J1_NOISE = _f("LP_J1_NOISE", "0.02")       # rad, bearing error (camera) added to the target
J1_SIGN = _f("LP_J1_SIGN", "1.0")          # +1: positive joint1 turns the arm counter-clockwise seen from above (URDF axis +z)
ALIGN_MAX_S = _f("LP_J1_ALIGN_MAX_S", "3.0")
H0 = _f("LP_J1_H0", "0.0")                 # rad, direction (base frame) the arm points at joint1 = 0 (0 = straight forward). v1.1: FIXED, not measured from the TCP (the TCP bearing was wrong when the reset pose folds the arm back: h0 = 3.07 rad in the TCP-based estimate)
VEL_TOL = _f("LP_J1_VEL_TOL", "0.05")      # rad/s, joint1 must be slower than this before it is LOCKED
HELD_H = _f("LP_J1_HELD_H", "0.04")        # m above the rest height
HELD_N = int(_f("LP_J1_HELD_N", "15"))     # steps
J_VEL = _f("LP_J_VEL", "0.7")              # rad/s, joints 2-5 slew
REV_THR = _f("LP_REV_THR", "0.03")         # rad
IDLE_RST = int(_f("LP_IDLE_RST", "15"))    # steps
DB = _f("LP_DB", "0.01")                   # rad
STICK = _f("LP_STICK", "3.0")
MAX_MOVERS = int(_f("LP_MAX_MOVERS", "2"))
EMA = _f("LP_EMA", "1.0")                  # v1.3: low-pass on the policy action (a_f = EMA*a + (1-EMA)*a_f_prev); 1.0 = off
J5_RANGE = _f("LP_J5_RANGE", "0")           # v1.6: joint5 (wrist roll) may only be commanded within +-this many rad of its default (0 = off). r6 drove joint5 to its limit 2.09 rad in 40% of the steps
LIM_MARGIN = _f("LP_LIM_MARGIN", "0")      # v1.6: joints 2-4 keep this many rad away from their limits (0 = off)
REAL_LIM = os.environ.get("LP_REAL_LIM", "0") == "1"      # v1.7: real servo limits (r6_run.py LIM_RAD)
REAL_LIMITS = {"joint2": 1.3, "joint3": 1.8, "joint4": 1.65}
if REAL_LIM and J5_RANGE <= 0:
    J5_RANGE = float(os.environ.get("LP_J5_RANGE", "") or "0.8")
HOME = os.environ.get("LP_HOME", "").strip() != ""       # v1.7: reset pose != default -> start the filter from the measured pose
FREEZE_HELD = os.environ.get("LP_FREEZE_HELD", "0") == "1"   # v1.5: once the object is held (phase RETURN / DONE) joints 2-5 are FROZEN at their last command, only joint1 moves (back to 12 o'clock)
START_THR = _f("LP_START_THR", "0.0")      # v1.4: a RESTING joint starts moving only when the wanted change is bigger than this (rad); a moving joint continues until < LP_DB. 0 = same as LP_DB
PERSIST = int(_f("LP_PERSIST", "0"))       # v1.3: a joint at rest (or reversing) moves only after its wanted change stayed on the same side of the command, bigger than LP_DB, for this many steps; 0 = off
EE_BODY = os.environ.get("REC_EE_BODY", "guide_rod_link")
TCP = (_f("LP_TCP_X", "-0.003"), _f("LP_TCP_Y", "0.0"), _f("LP_TCP_Z", "0.020"))
DEFAULT_REST_Z = 0.015
DEBUG = os.environ.get("LP_J1_DEBUG", "0") == "1"   # prints a trace of envs 0-3 (first 150 steps, every 3rd) - for the smoke only


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


class MotionRuleAction(JointPositionAction):
    """Arm position action with the joint1 state machine and the 'max 2 motors, no dithering' filter (see module docstring)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = list(self._joint_names)
        if "joint1" not in names:
            raise RuntimeError(f"MotionRuleAction: joint1 not in {names}")
        self._j1 = names.index("joint1")
        self._oth = [i for i in range(len(names)) if i != self._j1]
        body_names = list(self._asset.body_names)
        for need in ("link1", EE_BODY):
            if need not in body_names:
                raise RuntimeError(f"MotionRuleAction: body {need} not in {body_names}")
        self._b_link1 = body_names.index("link1")
        self._b_ee = body_names.index(EE_BODY)
        E, dev = self.num_envs, self.device
        n = len(names)
        self._cmd = torch.zeros(E, n, device=dev)
        self._need_init = torch.ones(E, dtype=torch.bool, device=dev)
        self._phase = torch.zeros(E, dtype=torch.long, device=dev)
        self._t_phase = torch.zeros(E, device=dev)
        self._held = torch.zeros(E, dtype=torch.long, device=dev)
        self._tgt = torch.zeros(E, device=dev)
        self._heading0 = torch.zeros(E, device=dev)
        self._last_sign = torch.zeros(E, len(self._oth), device=dev)
        self._idle = torch.full((E, len(self._oth)), 999, dtype=torch.long, device=dev)
        self._moving = torch.zeros(E, len(self._oth), dtype=torch.bool, device=dev)
        self._af = torch.zeros(E, n, device=dev)
        self._pc = torch.zeros(E, len(self._oth), dtype=torch.long, device=dev)
        self._pdir = torch.zeros(E, len(self._oth), device=dev)
        self.n_moving = torch.zeros(E, device=dev)
        self._dbg = 0
        self.blocked = torch.zeros(E, device=dev)
        self.rev_count = torch.zeros(E, device=dev)
        self.rev_step = torch.zeros(E, device=dev)
        self.lat_err = torch.zeros(E, device=dev)
        self.lat_tcp = torch.zeros(E, device=dev)
        self._tcp_off = torch.tensor(TCP, device=dev).unsqueeze(0)
        try:
            lim = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]   # (E, n, 2)
            self._lo, self._hi = lim[..., 0].clone(), lim[..., 1].clone()
        except Exception as err:  # noqa: BLE001
            print(f"[J1RULE][WARN] no soft joint limits ({type(err).__name__}: {err}); using +-2.0 rad", flush=True)
            self._lo = torch.full((E, n), -2.0, device=dev)
            self._hi = torch.full((E, n), 2.0, device=dev)
        if J5_RANGE > 0 and "joint5" in names:
            i5 = names.index("joint5")
            d5 = self._offset[:, i5]
            self._lo[:, i5] = torch.max(self._lo[:, i5], d5 - J5_RANGE)
            self._hi[:, i5] = torch.min(self._hi[:, i5], d5 + J5_RANGE)
        if LIM_MARGIN > 0:
            for nm in ("joint2", "joint3", "joint4"):
                if nm in names:
                    i_ = names.index(nm)
                    self._lo[:, i_] += LIM_MARGIN
                    self._hi[:, i_] -= LIM_MARGIN
        if REAL_LIM:
            for nm, lim_ in REAL_LIMITS.items():
                if nm in names:
                    i_ = names.index(nm)
                    self._lo[:, i_] = torch.clamp(self._lo[:, i_], min=-lim_)
                    self._hi[:, i_] = torch.clamp(self._hi[:, i_], max=lim_)
            print(f"[V25] REAL_LIM ON: command limits per joint lo {[round(float(x), 3) for x in self._lo[0]]} hi {[round(float(x), 3) for x in self._hi[0]]}", flush=True)
        if HOME:
            print("[V25] HOME ON: after a reset the arm command and the action filter start at the measured joint positions", flush=True)
        print(f"[J1RULE] limits: joint5 range {J5_RANGE} margin {LIM_MARGIN}", flush=True)
        print(f"[J1RULE] ON: joints {names}, joint1 idx {self._j1}, bodies link1={self._b_link1} {EE_BODY}={self._b_ee} | J1_VEL {J1_VEL} RET {J1_RET_VEL} TOL {J1_TOL} NOISE {J1_NOISE} SIGN {J1_SIGN} "
              f"HELD {HELD_H} m x {HELD_N} | J_VEL {J_VEL} REV_THR {REV_THR} IDLE_RST {IDLE_RST} DB {DB} STICK {STICK} MAX_MOVERS {MAX_MOVERS}", flush=True)

    # ------------------------------------------------------------------ properties for stats
    @property
    def phase(self):
        return self._phase

    @property
    def q1_target(self):
        return self._tgt

    # ------------------------------------------------------------------ geometry helpers
    def _base_vec(self, pos_w):
        d = self._asset.data
        return quat_apply_inverse(d.root_quat_w.torch, pos_w - d.root_pos_w.torch)

    def _tcp_w(self):
        d = self._asset.data
        ee = d.body_pos_w.torch[:, self._b_ee]
        q = d.body_quat_w.torch[:, self._b_ee]
        return ee + quat_apply(q, self._tcp_off.expand(ee.shape[0], 3))

    def _rest_z(self):
        r = getattr(self._env, "lp_rest_z", None)
        if r is None:
            return torch.full((self.num_envs,), DEFAULT_REST_Z, device=self.device)
        return r

    def _init_envs(self, mask, jp):
        d = self._asset.data
        obj_w = self._env.scene["object"].data.root_pos_w.torch
        piv_b = self._base_vec(d.body_pos_w.torch[:, self._b_link1])
        obj_b = self._base_vec(obj_w)
        tcp_b = self._base_vec(self._tcp_w())
        psi_obj = torch.atan2(obj_b[:, 1] - piv_b[:, 1], obj_b[:, 0] - piv_b[:, 0])
        rv = tcp_b[:, :2] - piv_b[:, :2]
        r = rv.norm(dim=1)
        psi_tcp = torch.atan2(rv[:, 1], rv[:, 0])
        q1 = jp[:, self._j1]
        h0 = torch.full_like(q1, H0)
        noise = torch.randn_like(q1) * J1_NOISE
        tgt = (J1_SIGN * _wrap(psi_obj - h0) + noise).clamp(-1.9, 1.9)
        self._cmd[mask] = jp[mask]
        self._heading0[mask] = h0[mask]
        self._tgt[mask] = tgt[mask]
        self._phase[mask] = 0
        self._t_phase[mask] = 0.0
        self._held[mask] = 0
        self._last_sign[mask] = 0.0
        self._idle[mask] = 999
        self._moving[mask] = False
        self.rev_count[mask] = 0.0
        self._need_init[mask] = False

    # ------------------------------------------------------------------ action term API
    def process_actions(self, actions: torch.Tensor):
        E = self.num_envs
        dt = float(self._env.step_dt)
        self._raw_actions[:] = actions
        self._raw_actions[:, self._j1] = 0.0                       # the policy's joint1 output is ignored
        try:                                                       # keep the junk joint1 output out of the action history (action_rate rewards, last_action obs)
            am = self._env.action_manager
            am._action[:, self._j1] = 0.0
            am._prev_action[:, self._j1] = 0.0
        except Exception:  # noqa: BLE001
            pass
        d = self._asset.data
        jp = d.joint_pos.torch[:, self._joint_ids]
        if bool(self._need_init.any()):
            ini = self._need_init.clone()
            self._init_envs(ini, jp)
            if HOME:   # v1.7: filter state = the measured reset pose expressed as an action (target = offset + scale * a)
                self._af[ini] = ((jp - self._offset) / self._scale)[ini]
            else:
                self._af[ini] = actions[ini]
            self._pc[ini] = 0
            self._pdir[ini] = 0.0
        j1 = self._j1
        q1 = jp[:, j1]
        c1 = self._cmd[:, j1]
        ph = self._phase
        default1 = self._offset[:, j1]

        # ---- held detection (object lifted and in the hand)
        obj_w = self._env.scene["object"].data.root_pos_w.torch
        tcp_w = self._tcp_w()
        h = obj_w[:, 2] - self._rest_z()
        ok = (h >= HELD_H) & ((obj_w - tcp_w).norm(dim=1) < 0.04)
        self._held = torch.where(ok, self._held + 1, torch.zeros_like(self._held))

        # ---- phase transitions
        t_in = self._t_phase * dt
        qd1 = d.joint_vel.torch[:, self._joint_ids][:, j1]
        aligned = ((self._tgt - q1).abs() < J1_TOL) & ((self._tgt - c1).abs() < 1e-4) & (qd1.abs() < VEL_TOL)
        timeout = (ph == 0) & (t_in > ALIGN_MAX_S)
        to_lock = (ph == 0) & (aligned | timeout)
        self._tgt = torch.where(timeout, c1, self._tgt)            # timed out: lock where it is, no jump
        to_ret = (ph == 1) & (self._held >= HELD_N)
        ph_new = torch.where(to_lock, torch.ones_like(ph), torch.where(to_ret, torch.full_like(ph, 2), ph))

        # ---- joint1 command
        v = torch.where(ph_new == 0, torch.full_like(c1, J1_VEL * dt), torch.full_like(c1, J1_RET_VEL * dt))
        goal = torch.where(ph_new == 2, default1, self._tgt)
        slew = c1 + (goal - c1).clamp(-v, v)
        c1_new = torch.where((ph_new == 0) | (ph_new == 2), slew, torch.where(ph_new == 3, default1, c1))
        ph_new = torch.where((ph_new == 2) & ((c1_new - default1).abs() < 1e-5), torch.full_like(ph_new, 3), ph_new)
        self._t_phase = torch.where(ph_new != ph, torch.zeros_like(self._t_phase), self._t_phase + 1.0)
        self._phase = ph_new
        j1_moved = (c1_new - c1).abs() > 1e-6

        # ---- joints 2-5: top-2 movers, no dithering
        self._af = EMA * actions + (1.0 - EMA) * self._af
        des = (self._offset + self._scale * self._af)
        des = torch.max(torch.min(des, self._hi), self._lo)
        des_o = des[:, self._oth]
        cur_o = self._cmd[:, self._oth]
        delta = des_o - cur_o
        ad = delta.abs()
        sg = torch.sign(delta)
        rev = (sg * self._last_sign < 0) & (ad < REV_THR) & (self._idle < IDLE_RST)
        thr = torch.where(self._moving, torch.full_like(ad, DB), torch.full_like(ad, max(DB, START_THR)))
        big = ad > thr
        self._pc = torch.where(big & (sg == self._pdir), self._pc + 1, torch.where(big, torch.ones_like(self._pc), torch.zeros_like(self._pc)))
        self._pdir = torch.where(big, sg, torch.zeros_like(sg))
        cont = self._moving & (sg == self._last_sign)                  # a joint that is moving keeps going to its target
        okm = big & ~rev & ((self._pc >= PERSIST) | cont)
        score = ad * okm.float() * (1.0 + (STICK - 1.0) * self._moving.float())
        allow = torch.where(ph_new == 0, torch.zeros_like(ph_new), MAX_MOVERS - j1_moved.long())      # joint1 counts as one mover
        allow = allow.clamp(min=0)
        if FREEZE_HELD:
            allow = torch.where(ph_new >= 2, torch.zeros_like(allow), allow)
        k = min(MAX_MOVERS, len(self._oth))
        topv, topi = score.topk(k, dim=1)
        sel = torch.zeros_like(okm)
        rows = torch.arange(E, device=self.device)
        for r in range(k):
            valid = (topv[:, r] > 0) & (allow > r)
            sel[rows, topi[:, r]] |= valid
        stp = delta.clamp(-J_VEL * dt, J_VEL * dt) * sel.float()
        moved = stp.abs() > 1e-6
        rev_event = moved & (self._last_sign != 0) & (torch.sign(stp) != self._last_sign)
        self.rev_count += rev_event.float().sum(dim=1)
        self.rev_step = rev_event.float().sum(dim=1)
        self._idle = torch.where(moved, torch.zeros_like(self._idle), self._idle + 1)
        self._last_sign = torch.where(moved, torch.sign(stp), torch.where(self._idle >= IDLE_RST, torch.zeros_like(self._last_sign), self._last_sign))
        self._moving = moved
        self.blocked = (ad * okm.float() * (~sel).float()).sum(dim=1)
        self.n_moving = moved.float().sum(dim=1) + j1_moved.float()

        new_cmd = self._cmd.clone()
        new_cmd[:, self._oth] = cur_o + stp
        new_cmd[:, j1] = c1_new
        self._cmd = new_cmd
        self._processed_actions = self._cmd.clone()

        # ---- stats: lateral error of the object in the arm frame (m), measured q1
        piv_b = self._base_vec(d.body_pos_w.torch[:, self._b_link1])
        obj_b = self._base_vec(obj_w)
        hd = self._heading0 + J1_SIGN * q1
        dx, dy = obj_b[:, 0] - piv_b[:, 0], obj_b[:, 1] - piv_b[:, 1]
        self.lat_err = -torch.sin(hd) * dx + torch.cos(hd) * dy
        tcp_b = self._base_vec(tcp_w)
        vx, vy = obj_b[:, 0] - tcp_b[:, 0], obj_b[:, 1] - tcp_b[:, 1]
        self.lat_tcp = -torch.sin(hd) * vx + torch.cos(hd) * vy      # lateral offset of the object from the TCP in the arm frame (m); the jaws cannot fix this once joint1 is locked
        if DEBUG and self._dbg < 150:
            if self._dbg % 3 == 0:
                n = 4
                f = lambda t: [round(float(x), 3) for x in t[:n]]  # noqa: E731
                print(f"[J1DBG] call {self._dbg} phase {self._phase[:n].tolist()} t_in {f(self._t_phase)} tgt {f(self._tgt)} c1_new {f(c1_new)} q1_meas {f(q1)} "
                      f"h0 {f(self._heading0)} lat_mm {f(self.lat_err * 1000)} n_mov {f(self.n_moving)} q_all_env0 {[round(float(x), 3) for x in jp[0]]}", flush=True)
            self._dbg += 1

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None:
            self._need_init[:] = True
        else:
            self._need_init[env_ids] = True


@configclass
class MotionRuleActionCfg(JointPositionActionCfg):
    class_type: type = MotionRuleAction


def blocked_motion(env):
    """Reward helper (use a NEGATIVE weight): angle (rad) the policy wanted to move but the 'max 2 motors / no dithering' filter blocked this step, capped at 0.5."""
    return env.action_manager.get_term("arm_action").blocked.clamp(max=0.5)


def reversal_events(env):
    """Reward helper (use a NEGATIVE weight): number of joints (2-5) that reversed their direction this step (allowed reversals only: big change or idle > LP_IDLE_RST steps)."""
    return env.action_manager.get_term("arm_action").rev_step
