#!/usr/bin/env python3
"""r6_run.py - run the r6 lift policy on the real LanderPi: stage the cube with the camera, ask the human to adjust, then GO.
DEFAULT = SHADOW: reads the MEASURED servos, computes policy + guard, logs, sends NOTHING. Add --live to move the arm (arm only, never wheels).

Flow:  [live: look pose] -> camera estimates the cube (base_link x,y) -> inside window? no: tells you how far to move the cube, Enter to re-check
       -> yes: READY -> you type `go` -> [live: arm to straight-up, gripper open] -> loop (measured joints -> obs35 -> r6 actor -> StabilityGuard -> pulses)
       Ctrl+C at any time: arm is told to hold its last measured pose, gripper is left as it is.
Sources: CJ servo guide (signs, limits, gripper 201/410, wrist roll sign -1, measured joints needed), MORNING_j1rule.md (guard, r6 hazards),
         policy_node.py (obs layout, TCP, object features). UNVERIFIED items are marked [U].
"""
import argparse, csv, math, os, sys, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for p in ("~/perception", "~/ec545/real_demo/robot_home/perception"):
    sys.path.append(os.path.expanduser(p))
from policy_node import build_obs, object_features, quat_to_R, TCP_OFF, PULSE_PER_RAD, LIMITS, JAW_TRAVEL  # noqa: E402
from j1rule_real import StabilityGuard  # noqa: E402
from servo_check import Reader  # noqa: E402

IDS = [1, 2, 3, 4, 5, 10]
PIVOT_XY = (0.0446, 0.0)                  # servo-1 axis is 0.0446 m ahead of base_link (CJ guide section 6)
LOOK = [500, 500, 300, 275, 500]          # camera forward, ~15 deg down (CJ guide section 3)
# near-look poses [servo2, servo3, servo4]: camera tilted down as far as joint 4 allows (50 pulses, limit 42), arm leaning BACK, gripper tip x <= 0.12 m, z ~ 0.11 m.
# From gaze.py's camera model (calibrated, 1-2 mm) for a cube 3 cm at base_link x = 0.165 / 0.19 / 0.22 / 0.14. [U: real camera min depth range; model says 0.135-0.19 m to the cube]
NEAR = [[815, 120, 50], [805, 160, 50], [805, 200, 50], [785, 150, 50], [695, 180, 50], [755, 150, 50], [730, 130, 100]]   # camera tilted down as far as joint 4 allows, arm leaning back (tip x <= ~0.12), ordered far->near; last = boot pose (wide look). gaze.py camera model; [U] real min depth range
# CJ's hand-taught poses (poses_2026-11-16.json, servo guide section 3): 4 cm above the grasp point / the grasp pose. Cube centre there = real taught spot ~16.4 cm ahead of base_link.
ABOVE, GRASP = [499, 288, 294, 248, 498], [499, 238, 294, 248, 498]
LIM_RAD = [(-2.0, 2.0), (-1.3, 1.3), (-1.8, 1.8), (-1.65, 1.65), (-0.8, 0.8)]   # servo limits minus margin; joint5 +-0.8 (MORNING_j1rule hazard) [U: not used in training]


class R6(Node):
    def __init__(self, a):
        super().__init__("r6_run")
        self.a = a
        self.R = Reader(self, False)
        self.tf = Buffer(); self.tfl = TransformListener(self.tf, self)
        self.pub = None
        if a.live:
            from servo_controller_msgs.msg import ServoPosition, ServosPosition
            self.SP, self.SPS = ServoPosition, ServosPosition
            self.pub = self.create_publisher(ServosPosition, "/servo_controller", 1)
        import onnxruntime as ort
        self.sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.sign = np.array(a.signs, float)
        self.last_p = None

    # ---------- servos
    def read(self, temp=False):
        """one request for all 6 servos, position (+temperature) only. -> list of pulses (None where a servo gave nothing)"""
        cmds = []
        for i in IDS:
            c = self.R.cmd_cls(); c.id, c.get_position, c.get_temperature = int(i), 1, 1 if temp else 0
            cmds.append(c)
        req = self.R.srv.Request(); req.cmd = cmds
        f = self.R.cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=0.5)
        r = f.result() if f.done() else None
        if r is None or not getattr(r, "state", None):
            return [None] * 6, [None] * 6
        pos, tmp = [None] * 6, [None] * 6
        for k, st in enumerate(r.state[:6]):
            try:
                pos[k] = float(st.position[0]) if len(st.position) else None
                tmp[k] = float(st.temperature[0]) if temp and len(st.temperature) else None
            except TypeError:
                pass
        return pos, tmp

    def read_retry(self, temp=False, tries=4):
        for _ in range(tries):
            p, t = self.read(temp)
            if all(v is not None for v in p):
                return p, t
            time.sleep(0.05)
        return None, None

    def send(self, pulses=None, grip=None, dur=0.1):
        if self.pub is None:
            return
        m = self.SPS(); m.duration, m.position_unit = float(dur), "pulse"
        m.position = []
        if pulses is not None:
            m.position += [self.SP(id=i + 1, position=float(p)) for i, p in enumerate(pulses)]
        if grip is not None:
            m.position.append(self.SP(id=10, position=float(min(700, max(200, grip)))))
        self.pub.publish(m)

    def wait(self, s):
        t0 = time.time()
        while time.time() - t0 < s:
            rclpy.spin_once(self, timeout_sec=0.05)

    # ---------- camera
    def camera_objs(self):
        from estimate_once import Grab, img_to_np, quat_to_T, to_optical
        from estimate import estimate
        g = Grab(False)
        t0 = time.time()
        try:
            while time.time() - t0 < 10.0:
                rclpy.spin_once(g, timeout_sec=0.1)
                if g.rgb is None or g.depth is None or g.info is None:
                    continue
                try:
                    tr = g.tf.lookup_transform("base_footprint", g.depth.header.frame_id, Time())
                    to = g.tf.lookup_transform("base_link", "base_footprint", Time())
                except Exception:  # noqa: BLE001
                    continue
                T, _ = to_optical(quat_to_T(tr.transform.translation, tr.transform.rotation), "auto")
                objs = estimate(img_to_np(g.rgb), img_to_np(g.depth), np.array(g.info.k, float).reshape(3, 3), T, g.depth.encoding,
                                T_out_base=quat_to_T(to.transform.translation, to.transform.rotation), out_frame="base_link")
                return list(objs or [])
        finally:
            g.destroy_node()
        return []

    def red_cube(self):
        a = self.a
        objs = self.camera_objs()
        print("camera sees:", [(e.get("color"), round(float(e.get("width", 0)), 3)) for e in objs] or "nothing")
        ok = [e for e in objs if e.get("color") == a.color and a.wmin <= float(e.get("width", 0)) <= a.wmax]
        return min(ok, key=lambda e: math.hypot(e["pos"][0], e["pos"][1])) if ok else None

    def survey(self):
        """arm-only sweep: servo 1 pans the camera left/right in steps; stops at the first %s cube of the right size (wheels never move)"""
        for pose in NEAR:
            for dp in self.a.pan:
                print(f"survey: servo1 {500 + dp:.0f}, near-look pose servo2-4 {pose}")
                self.send([500 + dp] + pose + [500], self.a.open_pulse, 1.5); self.wait(2.0)
                o = self.red_cube()
                if o is not None:
                    print(f"FOUND {self.a.color} cube at base_link x={o['pos'][0]:.3f} y={o['pos'][1]:.3f} (pose {pose}, pan {dp:+.0f})")
                    return o
        print(f"survey done: no {self.a.color} cube of width {self.a.wmin}-{self.a.wmax} m in the sweep")
        return None

    def tcp(self):
        tr = self.tf.lookup_transform("base_link", "guide_rod_link", Time())
        t = tr.transform.translation
        return np.array([t.x, t.y, t.z]) + quat_to_R(tr.transform.rotation) @ TCP_OFF   # built from COMMANDED joints [U: ~10 pulse gap]

    # ---------- staging
    def stage(self):
        """Camera-only staging (no ruler). The wrist camera cannot see closer than ~0.19 m (CJ: blind zone ~0.22 m), so the window is where the camera
        CAN verify the cube: x in [xmin, xmax] (default 0.17-0.225; policy trained around 0.165, ft5 was tested at 0.20 in sim [U for r6]).
        The measured estimate is then frozen and given to the policy, like the real policy_node."""
        a = self.a
        xc = 0.5 * (a.xmin + a.xmax)
        while True:
            o = self.red_cube()
            if o is None:
                if input(f"{a.color} 큐브가 안 보여. (너무 가까우면 사각지대야: 로봇에서 3~5 cm 더 앞으로 빼줘) Enter={'다시 survey' if a.live else '다시 확인'} (q=종료): ").strip().lower() == "q":
                    raise SystemExit("quit")
                if a.live:
                    o = self.survey()
                if o is None:
                    continue
            x, y = float(o["pos"][0]), float(o["pos"][1])
            msg = []
            if x < a.xmin or x > a.xmax:
                d = (xc - x) * 100
                msg.append(f"앞뒤: 큐브를 {abs(d):.0f} cm {'앞으로(로봇에서 멀리)' if d > 0 else '뒤로(로봇 쪽으로)'}")
            if abs(y) > a.ymax:
                msg.append(f"좌우: 큐브를 {abs(y) * 100:.0f} cm {'오른쪽' if y > 0 else '왼쪽'}으로 (로봇 뒤에서 앞을 볼 때)")
            print(f"큐브 {o.get('color')} {o.get('shape')} x={x:.3f} y={y:.3f} (창: x {a.xmin}~{a.xmax}, |y|<={a.ymax})")
            if not msg:
                print("READY. 카메라로 확인된 위치를 그대로 정책에 넣어.")
                return o
            print("조정 필요 -> " + " / ".join(msg))
            if input("옮긴 뒤 Enter로 다시 확인 (q=종료): ").strip().lower() == "q":
                raise SystemExit("quit")

    # ---------- run
    def run(self):
        a = self.a
        if a.jig:
            if not a.live:
                raise SystemExit("--jig needs --live")
            print("JIG: 팔이 CJ가 가르친 grasp 자세(그리퍼 연 채, 테이블 쪽으로 내려감)로 가. 바퀴는 안 움직여. 팔 주변 비우고 전원 스위치 옆에 손.")
            if input("Enter로 시작 (q=종료): ").strip().lower() == "q":
                return
            self.send(ABOVE, a.open_pulse, 3.0); self.wait(3.5)
            self.send(GRASP, a.open_pulse, 1.5); self.wait(2.0)
            input("열린 손가락 '사이'에 큐브를 놓고(큐브 중심이 손가락 사이 한가운데), 손을 치운 뒤 Enter: ")
            self.send(ABOVE, a.open_pulse, 1.5); self.wait(2.0)
            input("팔이 올라갔어. 큐브가 밀렸으면 원래 자리로 다시 놓고 Enter: ")
            a.obj = [0.165, 0.0]                               # taught spot: cube centre 0.165 m ahead of base_link, on the centre line
        if a.live and not a.jig:
            print("LIVE: 팔이 움직여. 바퀴는 안 움직여. 전원 스위치 옆에 사람, 팔 주변 비어 있어야 해.")
            if input("카메라를 아래로 숙인 자세들로 로봇 주변(앞쪽 좌우)을 훑어서 큐브를 찾을게. 팔은 뒤로 접힌 채 앞으로 안 뻗어. Enter (q=종료): ").strip().lower() == "q":
                return
            self.send([500] + NEAR[0] + [500], a.open_pulse, 2.0); self.wait(2.5)
        if a.live and a.obj is None and not a.jig:
            self.survey()
        o = self.stage() if a.obj is None else dict(pos=[a.obj[0], a.obj[1], -0.039], shape="cuboid", width=0.03, height=0.03, length=0.03, heading_ok=False)
        obj_pos, desc, lying = object_features(o)
        print(f"object (frozen): {np.round(obj_pos, 3).tolist()}")
        if input(f"{'LIVE' if a.live else 'SHADOW'} 시작하려면 go 입력 (그 외=종료): ").strip().lower() != "go":
            return
        p0, t0_ = self.read_retry(temp=True)
        if p0 is None:
            raise SystemExit("servo read failed")
        print("temps:", t0_)
        if any(t is not None and t > a.temp_max for t in t0_):
            raise SystemExit(f"HOT servo (> {a.temp_max} C): stop")
        if a.live:
            print("straight-up (500 x5), gripper open, 4 s")
            self.send([500] * 5, a.open_pulse, 4.0); self.wait(4.5)
        p, _ = self.read_retry()
        if p is None:
            raise SystemExit("servo read failed")
        q = np.array([self.sign[i] * (p[i] - 500.0) / PULSE_PER_RAD for i in range(5)])
        guard = StabilityGuard(default=[0.0] * 5, limits=LIM_RAD[:4] + [(-a.j5, a.j5)], sign=1.0)
        print(f"joint5 (wrist roll) limit +-{a.j5} rad")
        tgt = guard.start(list(q), (obj_pos[0], obj_pos[1]), PIVOT_XY)
        print(f"guard: servo1 will turn to {tgt:+.3f} rad ({500 + tgt * PULSE_PER_RAD:.0f} pulses), then lock")
        os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
        f = open(a.out, "w", newline=""); w = csv.writer(f)
        w.writerow(["t", "dt"] + [f"meas{i}" for i in IDS] + [f"obs{i}" for i in range(35)] + [f"act{i}" for i in range(6)]
                   + [f"cmd{i}" for i in range(5)] + [f"pulse{i}" for i in range(5)] + ["phase", "held", "grip_cmd"])
        last_act = np.zeros(6, np.float32); prev_q = q.copy(); prev_jaw = 0.0
        dq_f = np.zeros(7); last_pulses = np.array(p[:5], float); sent = np.array(p[:5], float)
        grip_cmd = a.open_pulse; grip_votes = 0; close_cnt = 0; z_close = None
        miss = 0; off = np.zeros(5); n = 0; t_prev = time.time(); t_start = t_prev; rates = []
        try:
            while time.time() - t_start < a.episode_s and guard.phase != guard.DONE:
                rclpy.spin_once(self, timeout_sec=0.001)
                now = time.time(); dt = min(0.1, max(0.015, now - t_prev)); t_prev = now
                temp_step = n > 0 and n % 90 == 0
                pos, tmp = self.read(temp=temp_step)
                if any(v is None for v in pos):
                    miss += 1
                    pos = [pv if v is None else v for v, pv in zip(pos, list(last_pulses) + [grip_cmd])]
                    if miss >= 6:
                        print("ABORT: servo reads missing 6 steps in a row"); break
                else:
                    miss = 0
                last_pulses = np.array(pos[:5], float)
                if temp_step and any(t is not None and t > a.temp_max for t in tmp):
                    print("ABORT: servo too hot", tmp); break
                off = np.where(np.abs(sent - last_pulses) > a.max_gap, off + 1, 0)
                if a.live and off.max() >= 8:                   # shadow: the arm does not follow, so no gap check
                    print(f"ABORT: servo {int(off.argmax()) + 1} is >{a.max_gap} pulses from its command for 8 steps"); break
                q = np.array([self.sign[i] * (pos[i] - 500.0) / PULSE_PER_RAD for i in range(5)])
                frac = float(np.clip((pos[5] - a.open_pulse) / max(1.0, a.close_pulse - a.open_pulse), 0, 1))   # [U] linear jaw map
                jaw = np.array([frac * JAW_TRAVEL, -frac * JAW_TRAVEL])
                dq = np.concatenate([(q - prev_q) / dt, [(frac * JAW_TRAVEL - prev_jaw) / dt, -(frac * JAW_TRAVEL - prev_jaw) / dt]])
                dq_f = 0.5 * dq_f + 0.5 * dq                  # [U] light smoothing: 1 pulse / 33 ms = 0.13 rad/s of quantisation noise
                prev_q, prev_jaw = q.copy(), frac * JAW_TRAVEL
                try:
                    tcp = self.tcp()
                except Exception as e:  # noqa: BLE001
                    print("TF:", e); continue
                obs = build_obs(q, jaw, dq_f[:5], dq_f[5:], last_act, obj_pos, tcp, desc, lying)
                act = self.sess.run(None, {self.inp: obs[None, :]})[0][0].astype(np.float32)
                want = [0.5 * float(act[i]) for i in range(5)]
                if grip_cmd == a.close_pulse:
                    close_cnt += 1
                else:
                    close_cnt = 0
                if close_cnt >= 10 and z_close is None:
                    z_close = float(tcp[2])
                held = z_close is not None and close_cnt >= 10 and float(tcp[2]) - z_close >= a.held_dz   # [U] proxy for 'object >= 4 cm up'
                cmd = guard.step(want, list(q), held, dt)
                pulses = np.array([min(LIMITS[i][1], max(LIMITS[i][0], 500.0 + self.sign[i] * cmd[i] * PULSE_PER_RAD)) for i in range(5)])
                want_close = bool(act[5] < 0)
                grip_votes = grip_votes + 1 if (want_close == (grip_cmd == a.close_pulse)) is False else 0
                g_send = None
                if grip_votes >= 3:
                    grip_cmd = a.close_pulse if want_close else a.open_pulse; g_send = grip_cmd; grip_votes = 0
                self.send(pulses, g_send, a.send_dur)
                sent = pulses; last_act = act
                w.writerow([f"{now - t_start:.3f}", f"{dt:.4f}"] + [f"{v:.1f}" for v in pos] + [f"{v:.5f}" for v in obs] + [f"{v:.4f}" for v in act]
                           + [f"{v:.4f}" for v in cmd] + [f"{v:.1f}" for v in pulses] + [guard.phase, int(held), int(grip_cmd)])
                n += 1; rates.append(dt)
                if n % 30 == 0:
                    print(f"step {n} t={now - t_start:.1f}s rate {1 / np.mean(rates[-30:]):.1f} Hz phase {guard.phase} held {int(held)} "
                          f"pulses {np.round(pulses).astype(int).tolist()} grip {'close' if grip_cmd == a.close_pulse else 'open'}")
        except KeyboardInterrupt:
            print("Ctrl+C")
        finally:
            f.close()
            p, _ = self.read_retry()
            if a.live and p is not None:
                self.send([float(v) for v in p[:5]], None, 0.3)          # hold the last measured pose
                print("hold: arm told to stay at its measured pose; gripper unchanged")
            print(f"done: {n} steps, mean rate {1 / np.mean(rates):.1f} Hz" if rates else "done: 0 steps", f"| log {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="send servo commands (default: shadow, nothing sent)")
    ap.add_argument("--onnx", default=os.path.join(HERE, "r6_policy.onnx"))
    ap.add_argument("--out", default=time.strftime("/tmp/r6_run_%m%d_%H%M%S.csv"))
    ap.add_argument("--obj", nargs=2, type=float, default=None, help="skip the camera: cube x y in base_link (m)")
    ap.add_argument("--xmin", type=float, default=0.17); ap.add_argument("--xmax", type=float, default=0.225)
    ap.add_argument("--ymax", type=float, default=0.05)
    ap.add_argument("--signs", nargs=5, type=float, default=[1, 1, 1, 1, -1])
    ap.add_argument("--open-pulse", type=float, default=201); ap.add_argument("--close-pulse", type=float, default=410)
    ap.add_argument("--episode-s", type=float, default=20.0)
    ap.add_argument("--send-dur", type=float, default=0.08)
    ap.add_argument("--max-gap", type=float, default=25.0)
    ap.add_argument("--temp-max", type=float, default=40.0)
    ap.add_argument("--held-dz", type=float, default=0.035)
    ap.add_argument("--jig", action="store_true", help="use CJ's taught grasp pose as a jig: put the cube between the open jaws, no camera")
    ap.add_argument("--color", default="red")
    ap.add_argument("--target-x", type=float, default=0.165)
    ap.add_argument("--far-min", type=float, default=0.15)
    ap.add_argument("--wmin", type=float, default=0.02); ap.add_argument("--wmax", type=float, default=0.045)
    ap.add_argument("--pan", nargs="+", type=float, default=[0, 60, -60, 120, -120], help="servo-1 offsets (pulses) for the survey")
    ap.add_argument("--j5", type=float, default=0.5, help="wrist-roll limit rad (r6 pushes joint5 to its limit; a cube needs ~0)")
    a = ap.parse_args()
    rclpy.init()
    n = R6(a)
    try:
        n.run()
    finally:
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
