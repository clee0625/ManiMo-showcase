#!/usr/bin/env python3
"""r6_sim.py (CJ 2026-12-01) - SY's r6_run.py (ManiMo root) in Isaac Sim, with the egg (or a cube) at a known spot,
or found first by a quick camera search (--search).
Taken from EC545 find_near_cube_v12.py (archive/, kept for reference, does not run here):
  1. Sim joint reads: the sim has no servo-read service, so servo_check.Reader is built in sim mode and read() takes the arm and gripper
     from /controller_manager/joint_states (sim physics, published by the sim bridge). Pulses: joints 1-5 = 500 + rad / RAD_PER_PULSE,
     gripper = 500 - rad / RAD_PER_PULSE (r_joint is flipped, as in the bridge). Temperatures None.
  2. --object egg (default): policy_node.object_features gets shape "cylinder_lying", width = height = D, length = L,
     heading_deg = --egg-yaw: how the egg model was trained (SCC job 8928448, patch_r6e.py: lying capsule = lying-cylinder class).
     --egg-size default 43.4 56 mm = the measured egg (egg_profile.csv). --object cube = r6_run's own 30 mm cube.
  3. HOME START (without --search): with --live, r6_run's set-up moves (its look pose, then straight-up) go to the home (boot) pose
     500 / 730 / 130 / 100 / 500 instead; the egg model (r6e3) was trained starting from home. The scenes start there too (make_egg_scene.py).
  4. --search (needs --live): SEARCH, then ONE CONTINUOUS MOTION. You type go once, before the search. The wrist (servo 4) tilts down
     (100 -> 50 pulses: camera axis 40 -> 52 deg below horizontal, URDF); servo 1 pans 0, +60, -60, +120, -120 pulses until the camera
     sees a green object 2-6 cm wide (r6_run's red_cube(), --color green --wmax 0.06). It must be in r6_run's grasp window (x 0.17-0.225,
     |y| <= 0.05 m; the wheels never move). Then the grasp starts AT ONCE FROM WHERE THE ARM IS: r6_run's set-up moves and their waits are
     skipped and its two prompts are answered automatically. (The model was trained from home / straight-up: this start pose is new to it.)
  5. EGG-SAFE GRIP (sim): the gripper command is capped at the pulse where the jaws are 1 mm narrower than the object (egg 43.4 mm ->
     42.4 mm), so the grip cannot squeeze harder than that, whatever the policy asks. Sim jaw geometry: jaws open 49.0 mm (URDF jaw meshes),
     each jaw moves 0.0115995 m/rad of gripper_base_joint, bridge map pulse 150 = open, 600 = closed (q -1.638): r6_run gets
     --open-pulse 150 --close-pulse 600, so the jaw position the policy sees is the true sim jaw travel. The real robot's 200-700 clamp and
     201 / 410 open / close are real-robot values and are not used here. The sim egg is rigid: it cannot show cracking.
  6. SIM-TIME PACING: Isaac Sim runs slower than real time here (measured 0.177 sim s per real s, 2026-12-01: one 1/30 s step at
     ~5.4 Hz). r6_run's loop is paced by the wall clock (~36 steps/s), so it asked for motion 5-6x faster than the sim played it and its
     lag check (8 steps > 25 pulses) stopped it. Here each read() waits for the next sim step (1/30 s = the policy's training rate) and a
     joint reading after it, and r6_run's clock (time.time: step dt, guard speeds, --episode-s, lag check) counts SIM seconds.
     A 20 s episode then takes ~2 min of real time.
     --max-gap 60 (r6_run: 25): paced, the sim arm follows but trails the guard's fastest move (0.7 rad/s) by ~45 pulses
     (log r6_search4.csv: servo 3 command 194, measured 151); a frozen arm still trips the check (the gap keeps growing).
  7. NO SMOOTHING: SY's StabilityGuard blends each new command at ema=0.2 (20 % new per step, ~0.15 s lag). With the slow sim arm
     this delay made the policy overshoot back and forth over the egg (log r6_search5.csv: fingertip +-40 mm, ~1.1 s period).
     Here ema=1.0 (no smoothing); its speed cap (0.7 rad/s) and the servo-1 rule stay.
  8. --raw (test): NO GUARD for joints 2-5, as in training: they follow the policy (0.5 x action) at most 0.7 rad/s (the training
     arm's speed), inside r6_run's joint limits; grip cap (5.) stays. The base (servo 1) keeps SY's rule: it turns toward the egg
     (atan2 about the servo-1 pivot) and stays there; the policy's base output is ignored. Raw base (log r6_raw1.csv): the policy
     drove servo 1 to its -2.0 rad limit with the egg dead ahead (base output -3..-5 in every run).
     SY's guard moves at most 2 joints at once, starts a resting joint only after 6 steps and locks servo 1 - none of that was
     in training; with smoothing off it still rocked (log r6_search6.csv: fingertip 17-49 mm above the egg, ~0.8 s period).
  9. English prompts: r6_run's Korean messages on this path are printed in English (r6_run.py itself is not changed).
Added to r6_run's options unless given: --obj 0.1975 0 (= add_test_object.py X_BASE, Y_BASE), --signs 1 1 1 1 1 (sim joint 5 is
not mirrored), --onnx = egg model models/egg_r6e3_round5/policy.onnx. Everything else is r6_run.py's
(--live, --episode-s, --j5, --out ...). Default = SHADOW: nothing is sent.
Run (WSL; Isaac Sim playing an egg scene from make_egg_scene.py; sim/ros2_bridge launch running):
  python3 -u r6_sim.py            # shadow
  python3 -u r6_sim.py --live     # moves the sim arm
  python3 -u r6_sim.py --live --search   # find the egg, then grasp from there
"""
import argparse, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(REPO, "robot")]   # ManiMo-showcase: r6_run, j1rule_real, policy_node, servo_check, estimate
import numpy as np                  # noqa: E402
import rclpy                        # noqa: E402
from sensor_msgs.msg import JointState   # noqa: E402
from rosgraph_msgs.msg import Clock      # noqa: E402
import r6_run as R6M                # noqa: E402  SY's file, imported, not changed

RAD_PER_PULSE = math.radians(240.0) / 1000.0     # Hiwonder: 1000 pulses = 240 deg (as the sim bridge)
FLOOR_BASE_Z = -0.054                            # floor in base_link (30 mm cube centre at -0.039)
HOME = [500.0, 730.0, 130.0, 100.0, 500.0]        # real LanderPi boot pose, servos 1-5 (jog.py HOME)
LOOK = [500.0, 730.0, 130.0, 50.0, 500.0]        # home with the wrist tilted 12 deg down (lower servo-4 pulse = camera down)
PAN = [0.0, 60.0, -60.0, 120.0, -120.0]          # search: servo-1 offsets (pulses), straight ahead first
SIM_OPEN, SIM_CLOSED, Q_CLOSED = 150.0, 600.0, 1.638   # sim bridge gripper map (landerpi_sim_bridge.py, INTERIM)
SIM_STEP = 1.0 / 30.0                            # policy step in sim seconds (training rate)
JAW_M_PER_RAD, JAW_OPEN_GAP, SQUEEZE = 0.0115995, 0.049, 0.001   # URDF mimic; jaw gap when open (URDF jaw meshes); 1 mm squeeze
EGG_ONNX = os.path.join(REPO, "models", "egg_r6e3_round5", "policy.onnx")

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--object", choices=["egg", "cube"], default="egg")
ap.add_argument("--egg-size", type=float, nargs=2, default=[43.4, 56.0], metavar=("D_MM", "L_MM"))   # measured egg (egg_profile.csv)
ap.add_argument("--raw", action="store_true", help="test: no guard, all joints follow the policy (see 8.)")
ap.add_argument("--search", action="store_true", help="find the egg with the camera first (no fixed --obj)")
ap.add_argument("--egg-yaw", type=float, default=90.0, help="egg long axis vs the robot's forward x, deg (= add_test_object.py EGG_YAW_DEG)")
a, rest = ap.parse_known_args()
if not (38.0 <= a.egg_size[0] <= 48.0 and a.egg_size[0] < a.egg_size[1] <= 66.0):   # near the trained 40x54..45x60, fits the jaws
    sys.exit("--egg-size: diameter 38-48 mm, length above the diameter and at most 66 mm")
if a.search and "--live" not in rest:
    sys.exit("--search moves the arm: add --live")
defaults = (("--color", ["green"]), ("--wmax", ["0.06"])) if a.search else (("--obj", ["0.1975", "0"]),)
for opt, val in defaults + (("--signs", ["1"] * 5), ("--onnx", [EGG_ONNX]), ("--open-pulse", [str(SIM_OPEN)]), ("--close-pulse", [str(SIM_CLOSED)]), ("--max-gap", ["60"])):
    if opt not in rest:
        rest += [opt] + val

width = a.egg_size[0] / 1000.0 if a.object == "egg" else 0.030
travel = (JAW_OPEN_GAP - (width - SQUEEZE)) / 2.0                  # per jaw, m
GRIP_CAP = SIM_OPEN + travel / JAW_M_PER_RAD / Q_CLOSED * (SIM_CLOSED - SIM_OPEN)
print(f"grip cap: {GRIP_CAP:.0f} pulses = jaws {1000 * (width - SQUEEZE):.1f} mm apart ({a.object} {1000 * width:.1f} mm, jaws open {1000 * JAW_OPEN_GAP:.1f} mm)")

of = R6M.object_features
def egg_features(o):
    dm, ln = a.egg_size[0] / 1000.0, a.egg_size[1] / 1000.0
    pos, desc, lying = of(dict(pos=[o["pos"][0], o["pos"][1], FLOOR_BASE_Z + dm / 2.0], shape="cylinder_lying",
                               width=dm, height=dm, length=ln, heading_ok=False, heading_deg=a.egg_yaw))
    if not np.any(lying):
        raise SystemExit("object_features did not mark the egg as lying: stop")
    print(f"egg {a.egg_size[0]:.0f} x {a.egg_size[1]:.0f} mm lying, yaw {a.egg_yaw:.0f} deg | descriptor {np.round(desc, 3).tolist()} | lying {np.round(lying, 3).tolist()}")
    return pos, desc, lying
if a.object == "egg":
    R6M.object_features = egg_features

KO_EN = (("LIVE: ", "LIVE: the arm moves, the wheels do not. Keep the area around the arm clear."),
         ("카메라를", "Enter = continue (q = quit): "),
         ("시작하려면 go", "{} - type go to start (anything else quits): "))
def english(text):
    text = str(text)
    if not any("\uac00" <= ch <= "\ud7a3" for ch in text):
        return text
    for key, en in KO_EN:
        if key in text:
            return en.format(text.split()[0])
    return "(r6_run message in Korean, not translated)"
R6M.print = lambda *x, **k: print(*(english(v) for v in x), **k)
def r6_input(prompt=""):
    text = english(prompt)
    if a.search:                                        # continuous: you typed go before the search
        ans = "go" if "type go" in text else ""
        print(text + ans + "   (auto: --search)")
        return ans
    return input(text)
R6M.input = r6_input

class RawGuard:
    """--raw (see 8.): same calls as j1rule_real.StabilityGuard (start / step / phase / DONE), but no guard rules."""
    DONE, VEL = "done", 0.7                              # rad/s: the training arm's speed limit (ARM_VEL)

    def __init__(self, default, limits=None, sign=1.0, **k):
        self.limits, self.cmd, self.phase = limits or [(-2.0, 2.0)] * 5, None, "raw"

    def start(self, q_now, obj_xy, pivot_xy):
        self.cmd = list(q_now)
        self.j1 = min(self.limits[0][1], max(self.limits[0][0], math.atan2(obj_xy[1] - pivot_xy[1], obj_xy[0] - pivot_xy[0])))
        print("raw: joints 2-5 follow the policy (no guard); servo 1 turns toward the egg and stays (policy's base output ignored)")
        return self.j1

    def step(self, want, q_now, held, dt):
        want = [self.j1] + list(want[1:])
        for i in range(5):
            w = min(self.limits[i][1], max(self.limits[i][0], want[i]))
            self.cmd[i] += max(-self.VEL * dt, min(self.VEL * dt, w - self.cmd[i]))
        return list(self.cmd)


_Guard = R6M.StabilityGuard
if a.raw:
    R6M.StabilityGuard = RawGuard
else:
    R6M.StabilityGuard = lambda *x, **k: _Guard(*x, **dict(k, ema=1.0))   # no smoothing (see 7.)

reader = R6M.Reader
R6M.Reader = lambda node, sim: reader(node, True)   # sim mode: no wait for the servo-read service


class SimTime:
    """r6_run's `time` module, but time() = sim seconds from /clock (see 6.); everything else (sleep, strftime) is the real module."""
    def __init__(self, node):
        self.node = node

    def time(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)          # refresh /clock even inside r6_run loops that spin another node
        while self.node.sim_t is None:
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return self.node.sim_t

    def __getattr__(self, k):
        return getattr(time, k)


class R6Sim(R6M.R6):
    def __init__(self, ra):
        super().__init__(ra)
        self._js, self._js_t = None, 0.0
        self.sim_t, self._clk_wall, self._read_sim = None, 0.0, None
        self.create_subscription(JointState, "/controller_manager/joint_states", self._on_js, 10)
        self.create_subscription(Clock, "/clock", self._on_clock, 10)
        R6M.time = SimTime(self)                              # r6_run's clock counts sim seconds

    def _on_js(self, m):
        self._js, self._js_t = dict(zip(m.name, m.position)), time.time()

    def _on_clock(self, m):
        self.sim_t, self._clk_wall = m.clock.sec + m.clock.nanosec * 1e-9, time.time()

    def read(self, temp=False):
        t0 = time.time()                                      # wait for the next sim step and a joint reading after it (max 2 s)
        while time.time() - t0 < 2.0:
            rclpy.spin_once(self, timeout_sec=0.01)
            if (self.sim_t is not None and (self._read_sim is None or self.sim_t >= self._read_sim + SIM_STEP - 1e-4)
                    and self._js_t > self._clk_wall):
                break
        self._read_sim = self.sim_t
        js = self._js
        if js is None or time.time() - self._js_t > 0.5:
            return [None] * 6, [None] * 6
        pos = [500.0 + js[j] / RAD_PER_PULSE if j in js else None for j in ("joint1", "joint2", "joint3", "joint4", "joint5")]
        pos.append(500.0 - js["r_joint"] / RAD_PER_PULSE if "r_joint" in js else None)
        return pos, [None] * 6

    skip_wait = False

    def send(self, pulses=None, grip=None, dur=0.1):
        if self.pub is None:                                # shadow: nothing is sent
            return
        look0 = [500.0] + [float(v) for v in R6M.NEAR[0]] + [500.0]
        if pulses is not None and dur >= 1.5 and list(pulses) in ([500.0] * 5, look0):   # r6_run's set-up moves
            if a.search:                                    # continuous: stay where the search found the egg, no wait
                print(f"set-up move {[round(p) for p in pulses]} skipped: the grasp starts from here")
                self.skip_wait = True
                return
            print(f"start pose: {[round(p) for p in pulses]} -> home {[round(p) for p in HOME]}")
            pulses = HOME
        m = self.SPS(); m.duration, m.position_unit = float(dur), "pulse"
        m.position = [] if pulses is None else [self.SP(id=i + 1, position=float(p)) for i, p in enumerate(pulses)]
        if grip is not None:                                # egg-safe: never past GRIP_CAP (sim pulse scale, see 5.)
            m.position.append(self.SP(id=10, position=float(min(GRIP_CAP, max(SIM_OPEN, grip)))))
        self.pub.publish(m)

    def wait(self, s):
        if self.skip_wait:                                  # the set-up move was skipped: no wait either
            self.skip_wait = False
            return
        super().wait(s)

    def go_to(self, pose, dur):                            # move and wait until the joints are within 8 pulses (max 20 s)
        self.send(pose, SIM_OPEN, dur)
        t0 = time.time()
        while time.time() - t0 < 20.0:
            p, _ = self.read_retry()
            if p is not None and max(abs(p[i] - pose[i]) for i in range(5)) <= 8:
                return
        raise SystemExit(f"arm did not reach {[round(v) for v in pose]} in 20 s: stopped")

    def search(self):                                      # wrist down, pan servo 1; first green object 2-6 cm wide in the window
        ra = self.a
        for dp in PAN:
            pose = [LOOK[0] + dp] + LOOK[1:]
            print(f"search: look {[round(v) for v in pose]}")
            self.go_to(pose, 1.5)
            o = self.red_cube()
            if o is None:
                continue
            x, y = float(o["pos"][0]), float(o["pos"][1])
            print(f"search: FOUND green object at base_link x={x:.3f} y={y:+.3f}")
            if not (ra.xmin <= x <= ra.xmax and abs(y) <= ra.ymax):
                raise SystemExit(f"egg outside the grasp window (x {ra.xmin}-{ra.xmax}, |y| <= {ra.ymax} m): move it - the wheels are not used")
            return o
        raise SystemExit("search: no green object 2-6 cm wide in the sweep: stopped (arm stays here)")

    def run(self):
        if a.search:
            if input("LIVE sim: the arm searches, then grasps without stopping. Type go (anything else quits): ").strip().lower() != "go":
                return
            o = self.search()
            self.a.obj = [float(o["pos"][0]), float(o["pos"][1])]
        super().run()

    def read_retry(self, temp=False, tries=4):
        t0 = time.time()
        while time.time() - t0 < 2.0:
            p, t = self.read(temp)
            if all(v is not None for v in p):
                return p, t
        return None, None


R6M.R6 = R6Sim
print(f"r6_sim: object {a.object} | r6_run options {' '.join(rest)}", flush=True)
sys.argv = [sys.argv[0]] + rest
R6M.main()
