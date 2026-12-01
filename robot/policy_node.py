#!/usr/bin/env python3
"""policy_node.py (CJ) - run the exported LanderPi grasp policy (policy.onnx) through ROS 2, in Isaac Sim or on the
real robot. Same topics on both. DEFAULT IS SHADOW MODE: it computes and logs commands but sends NOTHING.

What it reproduces from training (read from the task code + env.yaml of ft5, 2026-11-17; [I] = inferred, check):
  rate     30 policy steps per second (sim dt 1/120 x decimation 4)
  obs (35, in this order, no normalisation in the export):
    joint_pos 7   joint1..5 in rad relative to straight-up (0) + left_jaw, right_jaw in m (0 = open, closed = +-0.019)
                  [I] order joint1..5, left, right = articulation order; verify once in Isaac Lab
    joint_vel 7   rad/s and m/s, same order
    actions   6   the policy's own previous raw output (5 arm + 1 gripper), no clipping
    object_pos_b      3  object centre in base_link (m)
    tcp_to_object_b   3  object minus TCP, in base_link; TCP = guide_rod_link origin + R * (-0.003, 0, 0.020)
    object_desc       5  width/0.04, height/0.04, one-hot (cuboid incl. box, sphere, cylinder incl. lying)
    object_lying      3  long object (lying cylinder or box): length/0.12, cos 2a, sin 2a of its axis in base_link; else 0
    object_cone       1  0
  actions (6): arm target rad = 0.5 * a[0:5], absolute, around straight-up; gripper: a[5] < 0 -> close, else open [I:
               Isaac Lab BinaryJointPositionAction]
  object position: like training with the camera blind zone on, the estimate is taken once at the start and then HELD.

Commands (only with -p shadow:=false): /servo_controller (ServosPosition, pulses)
  pulse = 500 + sign_i * rad * 1000/240deg, clamped to the joint limits, speed-limited to max_rad_s (training 0.7 rad/s)
  signs default +1 for every joint: UNVERIFIED for elbow, wrist, wrist roll (check: +0.2 rad in sim vs +48 pulses real).
  gripper: open_pulse (201) / close_pulse (default 400, the value that held a 30 mm cube on 2026-11-16).
Before the policy starts it moves the arm to straight-up (all 500) and opens the gripper (also skipped in shadow mode).

Inputs from the robot:
  joints   joint_source:=topic -> sensor_msgs/JointState on joint_topic (Isaac Sim publishes measured joints)
           joint_source:=service -> real robot: /ros_robot_controller/bus_servo/get_state (needs servo_check.py next to
           this file; read rate UNMEASURED, may be too slow for 30/s) - jaws then come from a linear pulse map (UNVERIFIED)
  object   object_source:=camera -> estimate.py on the arm camera, once at start (needs estimate.py, estimate_once.py)
           object_source:=param  -> object_xyz/size parameters (no camera)
  TCP      TF base_link -> guide_rod_link (robot_state_publisher in sim and on the robot)

Run:  python3 policy_node.py --ros-args -p onnx:=/path/policy.onnx [-p use_sim_time:=true] [-p shadow:=false]
Log:  CSV with time, the 35 inputs, 6 outputs and the commanded pulses (log_csv parameter).
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ARM = ["joint1", "joint2", "joint3", "joint4", "joint5"]
JAWS = ["left_jaw_joint", "right_jaw_joint"]
JAW_TRAVEL = 0.019
PULSE_PER_RAD = 1000.0 / math.radians(240.0)          # 238.73
LIMITS = [(21, 979), (125, 875), (0, 1000), (42, 958), (0, 1000)]   # pulses (gaze.py), servos 1..5
TCP_OFF = np.array([-0.003, 0.0, 0.020])
OBS_DIM, ACT_DIM = 35, 6


def quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def object_features(est: dict):
    """estimate() result -> (pos_b[3], desc[5], lying[3]) in the training layout."""
    pos = np.array(est["pos"], float)
    shape = est.get("shape", "cuboid")
    if shape == "cylinder" and est.get("shape_conf") == "low":
        shape = "cuboid"            # real camera: cube vs upright cylinder is unreliable (2026-11-16); default to cuboid
    onehot = {"sphere": [0, 1, 0], "cylinder": [0, 0, 1], "cylinder_lying": [0, 0, 1]}.get(shape, [1, 0, 0])
    desc = [est["width"] / 0.04, est["height"] / 0.04, *onehot]
    lying = [0.0, 0.0, 0.0]
    long_obj = shape == "cylinder_lying" or (shape == "cuboid" and est.get("heading_ok", False))
    if long_obj:
        a = math.radians(est.get("heading_out_deg", est.get("heading_deg", 0.0)))
        lying = [est["length"] / 0.12, math.cos(2 * a), math.sin(2 * a)]
    return pos, np.array(desc, float), np.array(lying, float)


def build_obs(q_arm, q_jaw, dq_arm, dq_jaw, last_action, obj_pos_b, tcp_b, desc, lying):
    obs = np.concatenate([q_arm, q_jaw, dq_arm, dq_jaw, last_action, obj_pos_b, obj_pos_b - tcp_b, desc, lying, [0.0]])
    assert obs.shape == (OBS_DIM,), obs.shape
    return obs.astype(np.float32)


def action_to_pulses(a, signs):
    rad = 0.5 * np.asarray(a[:5], float)
    p = 500.0 + np.asarray(signs, float) * rad * PULSE_PER_RAD
    return np.array([float(np.clip(p[i], *LIMITS[i])) for i in range(5)]), bool(a[5] < 0)


class PolicyNode(Node):
    def __init__(self):
        super().__init__("grasp_policy")
        P = self.declare_parameter
        self.onnx = P("onnx", "policy.onnx").value
        self.shadow = bool(P("shadow", True).value)
        self.rate = float(P("rate", 30.0).value)
        self.episode_s = float(P("episode_s", 20.0).value)
        self.signs = list(P("signs", [1.0, 1.0, 1.0, 1.0, 1.0]).value)
        self.max_rad_s = float(P("max_rad_s", 0.7).value)
        self.open_pulse = float(P("open_pulse", 201.0).value)
        self.close_pulse = float(P("close_pulse", 400.0).value)
        self.joint_source = P("joint_source", "topic").value
        self.joint_topic = P("joint_topic", "/joint_states").value
        self.object_source = P("object_source", "camera").value
        self.base = P("base_frame", "base_link").value
        self.tcp_frame = P("tcp_frame", "guide_rod_link").value
        self.log_csv = P("log_csv", time.strftime("policy_log_%m%d_%H%M%S.csv")).value
        self.obj_xyz = list(P("object_xyz", [0.20, 0.0, -0.039]).value)
        self.obj_size = list(P("object_size", [0.03, 0.03, 0.03]).value)   # length, width, height
        import onnxruntime as ort
        self.sess = ort.InferenceSession(self.onnx, providers=["CPUExecutionProvider"])
        i, o = self.sess.get_inputs()[0], self.sess.get_outputs()[0]
        self.in_name = i.name
        if list(i.shape)[-1] != OBS_DIM or list(o.shape)[-1] != ACT_DIM:
            raise SystemExit(f"policy expects {i.shape} -> {o.shape}, this node builds {OBS_DIM} -> {ACT_DIM}")
        self.js = None
        if self.joint_source == "topic":
            self.create_subscription(JointState, self.joint_topic, lambda m: setattr(self, "js", m), 10)
        else:
            from servo_check import Reader
            self.reader = Reader(self, False)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = None
        if not self.shadow:
            from servo_controller_msgs.msg import ServoPosition, ServosPosition
            self._SP, self._SPS = ServoPosition, ServosPosition
            self.pub = self.create_publisher(ServosPosition, "/servo_controller", 1)
        self.prev_q, self.prev_t = None, None
        self.last_action = np.zeros(ACT_DIM, np.float32)
        self.cmd_pulse = None
        self.get_logger().info(f"policy {self.onnx} | {'SHADOW (nothing is sent)' if self.shadow else 'LIVE: commands are SENT'}"
                               f" | joints from {self.joint_source} | object from {self.object_source} | {self.rate}/s")

    # ---------------- inputs
    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def joints(self):
        """-> q_arm[5] rad, q_jaw[2] m, dq_arm[5], dq_jaw[2]"""
        if self.joint_source == "topic":
            m = self.js
            if m is None:
                return None
            idx = {n: k for k, n in enumerate(m.name)}
            if any(n not in idx for n in ARM):
                raise SystemExit(f"joint names {list(m.name)} lack {ARM}; set joint_topic / names")
            q = np.array([m.position[idx[n]] for n in ARM + [j for j in JAWS if j in idx]], float)
            if len(q) == 5:                      # no jaw joints published: assume open (logged)
                q = np.concatenate([q, [0.0, 0.0]])
            dq = (np.array([m.velocity[idx[n]] for n in ARM + JAWS], float)
                  if len(m.velocity) == len(m.name) and all(n in idx for n in JAWS) else None)
        else:
            pulses = []
            for sid in (1, 2, 3, 4, 5, 10):
                p, _ = self.reader.read(sid, tries=2)
                if p is None:
                    return None
                pulses.append(p)
            q_arm = [self.signs[i] * (pulses[i] - 500.0) / PULSE_PER_RAD for i in range(5)]
            frac = np.clip((pulses[5] - self.open_pulse) / max(1.0, self.close_pulse - self.open_pulse), 0, 1)
            q = np.array(q_arm + [frac * JAW_TRAVEL, -frac * JAW_TRAVEL])   # UNVERIFIED linear jaw map
            dq = None
        t = self.now_s()
        if dq is None:
            dq = np.zeros(7) if self.prev_q is None or t <= self.prev_t else (q - self.prev_q) / (t - self.prev_t)
        self.prev_q, self.prev_t = q, t
        return q[:5], q[5:], dq[:5], dq[5:]

    def tcp_b(self):
        tr = self.tf.lookup_transform(self.base, self.tcp_frame, Time())
        t = tr.transform.translation
        return np.array([t.x, t.y, t.z]) + quat_to_R(tr.transform.rotation) @ TCP_OFF

    def object_once(self):
        if self.object_source == "param":
            L, Wd, H = self.obj_size
            est = dict(pos=self.obj_xyz, shape="cuboid", length=L, width=Wd, height=H, heading_ok=False)
            return object_features(est)
        from estimate_once import Grab, img_to_np, quat_to_T, to_optical
        from estimate import estimate
        g = Grab(self.get_parameter("use_sim_time").value)
        t0 = time.time()
        while time.time() - t0 < 15.0:
            rclpy.spin_once(g, timeout_sec=0.1)
            if g.rgb is None or g.depth is None or g.info is None:
                continue
            try:
                tr = g.tf.lookup_transform("base_footprint", g.depth.header.frame_id, Time())
                to = g.tf.lookup_transform(self.base, "base_footprint", Time())
            except Exception:  # noqa: BLE001
                continue
            T, _ = to_optical(quat_to_T(tr.transform.translation, tr.transform.rotation), "auto")
            objs = estimate(img_to_np(g.rgb), img_to_np(g.depth), np.array(g.info.k, float).reshape(3, 3), T,
                            g.depth.encoding, T_out_base=quat_to_T(to.transform.translation, to.transform.rotation),
                            out_frame=self.base)
            g.destroy_node()
            if not objs:
                raise SystemExit("camera: no coloured object found")
            o = min(objs, key=lambda e: math.hypot(e["pos"][0], e["pos"][1]))
            self.get_logger().info(f"object: {o['color']} {o['shape']} at {np.round(o['pos'], 3).tolist()} "
                                   f"W {o['width']:.3f} H {o['height']:.3f}")
            return object_features(o)
        raise SystemExit("camera: no frame + TF within 15 s")

    # ---------------- outputs
    def send(self, pulses, grip_close, dur):
        if self.shadow:
            return
        m = self._SPS()
        m.duration, m.position_unit = float(dur), "pulse"
        m.position = [self._SP(id=i + 1, position=float(p)) for i, p in enumerate(pulses)]
        m.position.append(self._SP(id=10, position=float(self.close_pulse if grip_close else self.open_pulse)))
        self.pub.publish(m)

    def run(self):
        obj_pos, desc, lying = self.object_once()
        if not self.shadow:
            self.get_logger().info("moving to straight-up (all 500), gripper open, over 3 s")
            self.send([500.0] * 5, False, 3.0)
            t0 = time.time()
            while time.time() - t0 < 3.5:
                rclpy.spin_once(self, timeout_sec=0.05)
        self.cmd_pulse = np.full(5, 500.0)
        step_max = self.max_rad_s / self.rate * PULSE_PER_RAD
        f = open(self.log_csv, "w", newline="")
        w = csv.writer(f)
        w.writerow(["t"] + [f"obs{i}" for i in range(OBS_DIM)] + [f"act{i}" for i in range(ACT_DIM)]
                   + [f"pulse{i + 1}" for i in range(5)] + ["grip_close"])
        n_steps, k = int(self.episode_s * self.rate), 0
        next_t = self.now_s()
        try:
            while rclpy.ok() and k < n_steps:
                rclpy.spin_once(self, timeout_sec=0.005)
                if self.now_s() < next_t:
                    continue
                next_t += 1.0 / self.rate
                j = self.joints()
                if j is None:
                    continue
                try:
                    tcp = self.tcp_b()
                except Exception as e:  # noqa: BLE001
                    self.get_logger().warn(f"TF {self.base}->{self.tcp_frame}: {e}", throttle_duration_sec=2.0)
                    continue
                obs = build_obs(*j, self.last_action, obj_pos, tcp, desc, lying)
                act = self.sess.run(None, {self.in_name: obs[None, :]})[0][0].astype(np.float32)
                target, close = action_to_pulses(act, self.signs)
                self.cmd_pulse = self.cmd_pulse + np.clip(target - self.cmd_pulse, -step_max, step_max)
                self.send(self.cmd_pulse, close, 1.0 / self.rate)
                self.last_action = act
                w.writerow([f"{self.now_s():.3f}"] + [f"{v:.5f}" for v in obs] + [f"{v:.4f}" for v in act]
                           + [f"{v:.1f}" for v in self.cmd_pulse] + [int(close)])
                k += 1
                if k % int(self.rate) == 0:
                    self.get_logger().info(f"step {k}: tcp->obj {np.round(obj_pos - tcp, 3).tolist()} "
                                           f"pulses {np.round(self.cmd_pulse).astype(int).tolist()} grip {'close' if close else 'open'}")
        finally:
            f.close()
            self.get_logger().info(f"done after {k} steps; log {self.log_csv}")


def main():
    rclpy.init()
    n = PolicyNode()
    try:
        n.run()
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    main()
