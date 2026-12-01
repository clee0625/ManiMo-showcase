#!/usr/bin/env python3
"""
sim_kinematics_node.py - SIMULATION ONLY stand-in for Hiwonder's 'kinematics' node (search_kinematics_solutions_node).
Hiwonder's IK/FK are compiled for ARM (aarch64) and cannot run in WSL (x86_64), so this node re-implements
the same SERVICE INTERFACE from their open Python files, so mission code calls the same service on sim and robot:

  /kinematics/set_pose_target   kinematics_msgs/srv/SetRobotPose   position [x,y,z] m, pitch deg, pitch_range, resolution
  /kinematics/get_current_pose  kinematics_msgs/srv/GetRobotPose
  /kinematics/init_finish       std_srvs/srv/Trigger

Sources (Hiwonder LanderPi, driver/kinematics):
  transform.py   modified DH table, link lengths (Mecanum base_link 0.152, link1 = link2 = 0.074,
                 link3 + tool_link = 0.050 + 0.089), joint limits, joint*_map, angle_transform, rot2rpy, rot2qua
  search_kinematics_solutions_node.py   picks the solution with the smallest total servo change from the current pulses
  kinematics_control.py                 units: position m, pitch deg (-180..180)
Own parts (NOT from Hiwonder's compiled solver - verify on the real robot):
  - pitch sign: + = gripper pointing DOWN (inferred from their examples: pick at [0.11, 0, 0.09] with pitch 73 is only
    reachable with + = down)
  - search order when the target pitch has no solution: nearest pitches first, within pitch_range, step resolution
  - wrist roll (joint5) = 0 (pulse 500); Hiwonder's examples set servo 5 separately
Current pulses come from /controller_manager/joint_states (published by landerpi_sim_bridge.py).

Run (WSL):  source ~/hiwonder_msgs_ws/install/setup.bash ; python3 sim_kinematics_node.py   (or via landerpi_sim.launch.py)
"""
import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from geometry_msgs.msg import Pose
try:
    from kinematics_msgs.srv import SetRobotPose, GetRobotPose
except ImportError:
    raise SystemExit("kinematics_msgs not found - build it into ~/hiwonder_msgs_ws and source its setup.bash")

# ---- Hiwonder transform.py (Mecanum) ----
BASE_LINK, LINK1, LINK2, LINK3, TOOL_LINK = 0.152, 0.074, 0.074, 0.050, 0.089
L_TOOL = LINK3 + TOOL_LINK
LIMITS = [(-120.2, 120.2), (-180.2, 0.2), (-120.2, 120.2), (-200.2, 20.2), (-120.2, 120.2)]
MAPS = [[0, 1000, 500, -120, 120, 0], [0, 1000, 500, 30, -210, -90], [0, 1000, 500, 120, -120, 0],
        [0, 1000, 500, 30, -210, -90], [0, 1000, 500, -120, 120, 0]]
DH = [(0.0, 0.0), (-math.pi / 2, 0.0), (0.0, LINK1), (0.0, LINK2), (-math.pi / 2, 0.0)]   # (alpha_{i-1}, a_{i-1}), d = 0

# ---- servo <-> rad used by Hiwonder's controller_manager (joint_position_controller.py) ----
RAD_PER_PULSE = 240.0 / 360.0 * 2.0 * math.pi / 1000.0
ARM = ["joint1", "joint2", "joint3", "joint4", "joint5"]


def angle_transform(angle, p, inverse=False):           # Hiwonder transform.angle_transform
    if inverse:
        return ((angle - p[5]) / (p[4] - p[3])) * (p[1] - p[0]) + p[2]
    return ((angle - p[2]) / (p[1] - p[0])) * (p[4] - p[3]) + p[5]


def dh_to_pulse(th):
    return [angle_transform(math.degrees(t), m, True) for t, m in zip(th, MAPS)]


def pulse_to_dh(pulse):
    return [math.radians(angle_transform(p, m)) for p, m in zip(pulse, MAPS)]


def _T(alpha, a, theta):                                  # modified (Craig) DH link transform
    ca, sa, ct, st = math.cos(alpha), math.sin(alpha), math.cos(theta), math.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, 0], [st * sa, ct * sa, ca, 0], [0, 0, 0, 1]])


def fk(th):
    """Tool point and frame-5 rotation; tool axis = z of frame 5 (all-500 pose -> tip (0, 0, 0.439), straight up)."""
    M = np.eye(4); M[2, 3] = BASE_LINK
    for (al, a), t in zip(DH, th):
        M = M @ _T(al, a, t)
    return M[:3, 3] + L_TOOL * M[:3, 2], M[:3, :3]


def rot2rpy(R):                                           # Hiwonder transform.rot2rpy
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy >= 1e-6:
        return [math.degrees(math.atan2(R[2, 1], R[2, 2])), math.degrees(math.atan2(-R[2, 0], sy)),
                math.degrees(math.atan2(R[1, 0], R[0, 0]))]
    return [math.degrees(math.atan2(-R[1, 2], R[1, 1])), math.degrees(math.atan2(-R[2, 0], sy)), 0.0]


def ik_at_pitch(pos, pitch_deg):
    """All solutions (DH angles) for a tool point and a tool pitch (+ = pointing down)."""
    x, y, z = pos
    e = math.radians(-pitch_deg)                          # tool elevation above horizontal
    out = []
    for flip in (1, -1):                                  # reach forward / over the top backward
        r = flip * math.hypot(x, y)
        t1 = math.atan2(y, x) if flip == 1 else math.atan2(-y, -x)
        wr, wz = r - L_TOOL * math.cos(e), (z - BASE_LINK) - L_TOOL * math.sin(e)
        D = (wr * wr + wz * wz - LINK1 ** 2 - LINK2 ** 2) / (2 * LINK1 * LINK2)
        if abs(D) > 1 + 1e-9:
            continue
        D = max(-1.0, min(1.0, D))
        for s in (1, -1):                                 # elbow branches
            q2 = s * math.acos(D)
            q1 = math.atan2(wz, wr) - math.atan2(LINK2 * math.sin(q2), LINK1 + LINK2 * math.cos(q2))
            th = [t1, -q1, -q2, 0.0, 0.0]
            th[3] = -e - math.pi / 2 - th[1] - th[2]      # tool elevation = -(th2 + th3 + th4) - 90 deg
            th = [(v + math.pi) % (2 * math.pi) - math.pi for v in th]
            if th[3] > math.radians(LIMITS[3][1]):        # joint4 range is -200..20 deg: use the -360 twin
                th[3] -= 2 * math.pi
            tip, _ = fk(th)
            if np.linalg.norm(tip - np.array(pos)) > 1e-3:
                continue                                  # FK check: guards every sign convention above
            if all(lo <= math.degrees(v) <= hi for v, (lo, hi) in zip(th, LIMITS)):
                out.append(th)
    return out


class SimKinematics(Node):
    def __init__(self):
        super().__init__("kinematics")
        self.current = None                               # current servo pulses joint1..5
        self.create_subscription(JointState, "/controller_manager/joint_states", self.on_states, 10)
        self.create_service(SetRobotPose, "~/set_pose_target", self.set_pose_target_srv)
        self.create_service(GetRobotPose, "~/get_current_pose", self.get_current_pose_srv)
        self.create_service(Trigger, "~/init_finish", lambda req, res: setattr(res, "success", True) or res)
        self.get_logger().info("sim kinematics ready: /kinematics/set_pose_target, /kinematics/get_current_pose")

    def on_states(self, m):
        d = dict(zip(m.name, m.position))
        if all(j in d for j in ARM):
            self.current = np.array([500.0 + d[j] / RAD_PER_PULSE for j in ARM])   # arm servos are not flipped

    def set_pose_target_srv(self, req, res):
        res.success = True
        pos = list(req.position)
        lo, hi = (list(req.pitch_range) + [-180.0, 180.0])[:2]
        step = req.resolution if req.resolution > 0 else 1.0
        pitches = [req.pitch] + sorted((p for p in np.arange(lo, hi + 1e-9, step) if abs(p - req.pitch) > 1e-9),
                                       key=lambda p: abs(p - req.pitch))
        if self.current is None or len(pos) != 3:
            return res                                    # like Hiwonder: success with empty pulse when not possible
        for p in pitches:
            sols = ik_at_pitch(pos, float(p))
            if not sols:
                continue
            best, best_d = None, None
            for th in sols:
                pulse = np.clip(np.array(dh_to_pulse(th)), 0, 1000)
                d = float(np.sum(np.abs(pulse - self.current)))
                if best_d is None or d < best_d:
                    best, best_d, best_th = pulse, d, th
            res.pulse = [int(v) for v in best]
            res.current_pulse = [int(round(v)) for v in self.current]
            res.rpy = rot2rpy(fk(best_th)[1])
            res.min_variation = best_d
            return res
        return res

    def get_current_pose_srv(self, req, res):
        if self.current is None:
            res.success, res.solution = True, False
            return res
        tip, R = fk(pulse_to_dh(self.current))
        q = Pose()
        q.position.x, q.position.y, q.position.z = (float(v) for v in tip)
        w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
        if w > 1e-6:
            q.orientation.w = w
            q.orientation.x = (R[2, 1] - R[1, 2]) / (4 * w)
            q.orientation.y = (R[0, 2] - R[2, 0]) / (4 * w)
            q.orientation.z = (R[1, 0] - R[0, 1]) / (4 * w)
        res.success, res.solution, res.pose = True, True, q
        return res


def main():
    rclpy.init()
    n = SimKinematics()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
