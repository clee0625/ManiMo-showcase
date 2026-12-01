"""j1rule_real.py v1.3 - the SAME stability rules as j1rule.py (training, Isaac Lab), for the real LanderPi python. Pure python, no numpy/torch.

Put it between the policy and the servos, every control step (training: dt = 1/30 s; use your real loop period, the speeds are in rad/s):

    guard = StabilityGuard(default=[0, d2, d3, d4, d5], limits=[(lo, hi)] * 5)   # default = the 5 arm servo angles of the policy's default pose (rad)
    guard.start(q_now, obj_xy_base, pivot_xy_base)                                 # ONCE before the pick: object (x forward, y left, m) and servo-1 axis position in the base frame
    each step:
        a    = policy(obs)[:5]                                 # 5 arm outputs; a[0] (joint1) is IGNORED
        want = [default[i] + 0.5 * a[i] for i in range(5)]     # as in training: target = default + 0.5 * action
        held = (object height over its rest height >= 0.04 m) and (TCP-object distance < 0.04 m)   # same test as training
        cmd  = guard.step(want, q_now, held, dt)               # 5 angles (rad) -> send to the servos
    The jaw command is NOT touched by the guard.

What it enforces (all tested in simulation, see MORNING_j1rule.md):
  * servo 1: turns ONCE to the object (0.7 rad/s), then its command is CONSTANT until 'held'; then it turns to default[0] (0 = body forward = 12 o'clock) at 0.5 rad/s and stays.
    While servo 1 turns for the first time, servos 2-5 do not move.
  * at most 2 servos move per step (servo 1 counts while it moves); the 2 with the biggest wanted change win, a moving one is preferred (x3).
  * policy action is low-pass filtered (ema), a resting servo moves only after the wanted change stayed on the same side, bigger than 0.01 rad, for 'persist' steps,
    a servo does not reverse for a change smaller than rev_thr unless it was idle idle_rst steps, each servo slews at most 0.7 rad/s.
Defaults = the settings of the final training run (set in the constructor; if you change them the policy was NOT trained for that).

CHECK BEFORE THE FIRST RUN (assumptions, NOT verified on the real arm): (1) servo-1 angle 0 points the arm straight ahead (12 o'clock);
(2) positive servo-1 angle turns the arm counter-clockwise seen from above (left); if not, pass sign=-1; (3) obj_xy / pivot_xy are in the base frame. 
Arm moves only with a human watching, gripper away from people; try first with the cube in the middle, 17 cm ahead.
"""
import math


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class StabilityGuard:
    ALIGN, LOCKED, RETURN, DONE = 0, 1, 2, 3

    def __init__(self, default, limits=None, sign=1.0, j1_vel=0.7, j1_ret_vel=0.5, j_vel=0.7, tol=0.01, vel_tol=0.05, align_max_s=3.0,
                 held_n=15, rev_thr=0.08, idle_rst=45, db=0.01, stick=3.0, max_movers=2, ema=0.2, persist=6, heading_at_zero=0.0, start_thr=0.04, freeze_after_held=True):
        self.default = list(default)
        self.limits = limits or [(-2.0, 2.0)] * 5
        self.sign, self.j1_vel, self.j1_ret_vel, self.j_vel = sign, j1_vel, j1_ret_vel, j_vel
        self.tol, self.vel_tol, self.align_max_s, self.held_n = tol, vel_tol, align_max_s, held_n
        self.rev_thr, self.idle_rst, self.db, self.stick, self.max_movers = rev_thr, idle_rst, db, stick, max_movers
        self.ema, self.persist, self.h0 = ema, persist, heading_at_zero
        self.freeze = freeze_after_held          # True: after the object is held (RETURN/DONE) servos 2-5 stay where they are, only servo 1 moves
        self.start_thr = max(db, start_thr)      # a RESTING servo starts only when the wanted change is bigger than this; a moving one continues until < db
        self._reset_state(list(default))

    def _reset_state(self, cmd):
        self.phase = self.ALIGN
        self.cmd = list(cmd)
        self.tgt1 = 0.0
        self.t_phase = 0.0
        self.held_cnt = 0
        self.af = None
        self.pc = [0] * 4
        self.pdir = [0.0] * 4
        self.last_sign = [0.0] * 4
        self.idle = [999] * 4
        self.moving = [False] * 4
        self.q1_prev = None

    def start(self, q_now, obj_xy, pivot_xy):
        """Call once before the pick. q_now: 5 measured servo angles (rad). obj_xy, pivot_xy: object and servo-1 axis in the base frame (m).
        Add ~0.02 rad of noise tolerance on purpose: the cube is 30 mm, the jaws open 49 mm (about 9 mm of lateral slack each side)."""
        self._reset_state(q_now)
        psi = math.atan2(obj_xy[1] - pivot_xy[1], obj_xy[0] - pivot_xy[0])
        self.tgt1 = _clamp(self.sign * _wrap(psi - self.h0), -1.9, 1.9)
        return self.tgt1

    def step(self, want, q_now, held, dt):
        if self.af is None:
            self.af = list(want)
        self.af = [self.ema * want[i] + (1.0 - self.ema) * self.af[i] for i in range(5)]
        c1 = self.cmd[0]
        qd1 = 0.0 if self.q1_prev is None else (q_now[0] - self.q1_prev) / dt
        self.q1_prev = q_now[0]
        self.held_cnt = self.held_cnt + 1 if held else 0
        ph = self.phase
        timeout = ph == self.ALIGN and self.t_phase > self.align_max_s
        aligned = abs(self.tgt1 - q_now[0]) < self.tol and abs(self.tgt1 - c1) < 1e-4 and abs(qd1) < self.vel_tol
        new = ph
        if ph == self.ALIGN and (aligned or timeout):
            new = self.LOCKED
            if timeout:
                self.tgt1 = c1                                     # lock where it is, no jump
        elif ph == self.LOCKED and self.held_cnt >= self.held_n:
            new = self.RETURN
        # ---- servo 1
        if new == self.ALIGN:
            c1n = c1 + _clamp(self.tgt1 - c1, -self.j1_vel * dt, self.j1_vel * dt)
        elif new == self.RETURN:
            c1n = c1 + _clamp(self.default[0] - c1, -self.j1_ret_vel * dt, self.j1_ret_vel * dt)
            if abs(c1n - self.default[0]) < 1e-5:
                new = self.DONE
        elif new == self.DONE:
            c1n = self.default[0]
        else:
            c1n = c1                                               # LOCKED: constant
        self.t_phase = 0.0 if new != ph else self.t_phase + dt
        self.phase = new
        j1_moved = abs(c1n - c1) > 1e-6
        # ---- servos 2-5
        allow = 0 if new == self.ALIGN else max(0, self.max_movers - (1 if j1_moved else 0))
        if self.freeze and new >= self.RETURN:
            allow = 0
        delta, score = [], []
        for k in range(4):
            i = k + 1
            w = _clamp(self.af[i], self.limits[i][0], self.limits[i][1])
            d = w - self.cmd[i]
            ad = abs(d)
            sg = 1.0 if d > 0 else -1.0 if d < 0 else 0.0
            big = ad > (self.db if self.moving[k] else self.start_thr)
            if big and sg == self.pdir[k]:
                self.pc[k] += 1
            elif big:
                self.pc[k] = 1
            else:
                self.pc[k] = 0
            self.pdir[k] = sg if big else 0.0
            rev = sg * self.last_sign[k] < 0 and ad < self.rev_thr and self.idle[k] < self.idle_rst
            cont = self.moving[k] and sg == self.last_sign[k]
            ok = big and not rev and (self.pc[k] >= self.persist or cont)
            delta.append(d)
            score.append(ad * (1.0 + (self.stick - 1.0) * (1.0 if self.moving[k] else 0.0)) if ok else 0.0)
        order = sorted(range(4), key=lambda k: -score[k])
        sel = [False] * 4
        for r in range(min(self.max_movers, 4)):
            k = order[r]
            if score[k] > 0 and allow > r:
                sel[k] = True
        out = list(self.cmd)
        out[0] = c1n
        for k in range(4):
            i = k + 1
            if sel[k]:
                stp = _clamp(delta[k], -self.j_vel * dt, self.j_vel * dt)
                out[i] = self.cmd[i] + stp
                self.last_sign[k] = 1.0 if stp > 0 else -1.0
                self.idle[k] = 0
                self.moving[k] = True
            else:
                self.idle[k] += 1
                if self.idle[k] >= self.idle_rst:
                    self.last_sign[k] = 0.0
                self.moving[k] = False
        self.cmd = out
        return list(out)
