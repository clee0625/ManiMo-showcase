#!/usr/bin/env python3
"""
landerpi_sim_bridge.py - SIMULATION ONLY: plays the role of Hiwonder's drivers for the Isaac Sim LanderPi.
Replaces mecanum_bridge.py (one node must own /joint_command, otherwise messages overwrite each other).

Inputs (the same topics the REAL LanderPi uses, so the same ROS 2 code runs on both):
  controller/cmd_vel   geometry_msgs/Twist           mecanum chassis (Hiwonder mecanum.py formula)
  joint_controller     sensor_msgs/JointState        joint1..joint5, r_joint in rad (Hiwonder controller_manager.py)
  servo_controller     servo_controller_msgs/ServosPosition   servo IDs 1-5, 10; unit pulse/rad/deg; moves over `duration`
Outputs:
  joint_command                    sensor_msgs/JointState  -> Isaac Sim graph (ONE message with all 14 joints, RATE Hz)
  controller_manager/joint_states  sensor_msgs/JointState  joint1..joint5, r_joint in rad (like the real robot)

Conversions copied from Hiwonder (driver/servo_controller): 1000 pulses = 240 deg, pulse 500 = 0 rad, range +-2.094 rad;
r_joint is flipped (min 1000, max 0 in servo_controller.yaml).
Gripper (servo 10) -> URDF gripper_base_joint q  (INTERIM, to be measured on the real robot):
  pulse 150 (open, Hiwonder's release value) -> q = 0        pulse 600 (closed) -> q = -1.638   linear, clamped
  then URDF mimic formulas: levers = -1.5 q, left_jaw = -0.0115995 q, right_jaw = +0.0115995 q
  (sim joints are plain joints after fix_gripper_joints.py, so the bridge sets all five)

Run (WSL; Zenoh router + Isaac Sim playing):
  source ~/hiwonder_msgs_ws/install/setup.bash
  RUST_LOG=off python3 landerpi_sim_bridge.py
"""
import math
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.clock import Clock, ClockType
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
try:
    from servo_controller_msgs.msg import ServosPosition
except ImportError:
    raise SystemExit("servo_controller_msgs not found - run:  source ~/hiwonder_msgs_ws/install/setup.bash")

# ---- chassis (Hiwonder odom_publisher_node.py, Mecanum) ----
WHEELBASE, TRACK, WHEEL_D = 0.1368, 0.1446, 0.065
K = (WHEELBASE + TRACK) / 2.0
R = WHEEL_D / 2.0
WHEELS = {"FL": "wheel_left_front_joint", "BL": "wheel_left_back_joint",
          "FR": "wheel_right_front_joint", "BR": "wheel_right_back_joint"}
SIGN = {"FL": 1.0, "BL": 1.0, "FR": 1.0, "BR": 1.0}     # verified 2026-10-29: + target rolls the robot forward
CMD_TIMEOUT_S = 0.5                                      # no cmd_vel for this long -> wheels stop

# ---- arm servos (Hiwonder joint_position_controller.py + servo_controller.yaml) ----
RAD_PER_PULSE = 240.0 / 360.0 * 2.0 * math.pi / 1000.0
LIMIT_RAD = 500 * RAD_PER_PULSE                          # +-2.094 rad
SERVO_IDS = {1: "joint1", 2: "joint2", 3: "joint3", 4: "joint4", 5: "joint5", 10: "r_joint"}
FLIPPED = {"r_joint"}
ARM = ["joint1", "joint2", "joint3", "joint4", "joint5"]

# ---- gripper (URDF gripper.urdf.xacro mimic multipliers; pulse mapping INTERIM) ----
PULSE_OPEN, PULSE_CLOSED = 150.0, 600.0
Q_CLOSED = -1.638
GRIPPER = ["gripper_base_joint", "gripper_left_join", "gripper_right_joint", "left_jaw_joint", "right_jaw_joint"]

RATE = 30.0


def rad_to_pulse(name, rad):
    rad = max(-LIMIT_RAD, min(LIMIT_RAD, rad))
    return 500.0 - rad / RAD_PER_PULSE if name in FLIPPED else 500.0 + rad / RAD_PER_PULSE


def pulse_to_rad(name, pulse):
    pulse = max(0.0, min(1000.0, pulse))
    return (500.0 - pulse if name in FLIPPED else pulse - 500.0) * RAD_PER_PULSE


def gripper_q_from_pulse(pulse):
    f = (pulse - PULSE_OPEN) / (PULSE_CLOSED - PULSE_OPEN)
    return Q_CLOSED * max(0.0, min(1.0, f))


def gripper_pulse_from_q(q):
    return PULSE_OPEN + (q / Q_CLOSED) * (PULSE_CLOSED - PULSE_OPEN)


def gripper_joints(q):
    return {"gripper_base_joint": q, "gripper_left_join": -1.5 * q, "gripper_right_joint": -1.5 * q,
            "left_jaw_joint": -0.0115995 * q, "right_jaw_joint": 0.0115995 * q}


class SimBridge(Node):
    def __init__(self):
        super().__init__("landerpi_sim_bridge",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.steady = Clock(clock_type=ClockType.STEADY_TIME)
        self.cmd, self.last_cmd = (0.0, 0.0, 0.0), None
        self.target = None          # servo-space targets in rad: joint1..5, r_joint (set from the first joint_states)
        self.moves = {}             # name -> (start_rad, goal_rad, t0_sim, duration_s)
        self.sim_pos = {}
        self.pub_cmd = self.create_publisher(JointState, "joint_command", 10)
        self.pub_state = self.create_publisher(JointState, "controller_manager/joint_states", 10)
        self.create_subscription(Twist, "controller/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(JointState, "joint_controller", self.on_joint_controller, 10)
        self.create_subscription(ServosPosition, "servo_controller", self.on_servo_controller, 10)
        self.create_subscription(JointState, "joint_states", self.on_sim_states, 10)
        self.create_timer(1.0 / RATE, self.step, clock=self.steady)
        self.get_logger().info("waiting for /joint_states from Isaac Sim (holds the current arm pose at start)")

    # ---------- inputs ----------
    def on_cmd_vel(self, m):
        self.cmd = (m.linear.x, m.linear.y, m.angular.z)
        self.last_cmd = self.steady.now()

    def on_joint_controller(self, m):                       # like Hiwonder: rad, applied at once
        if self.target is None:
            return
        for name, pos in zip(m.name, m.position):
            if name in self.target:
                self.moves.pop(name, None)
                self.target[name] = pulse_to_rad(name, rad_to_pulse(name, pos))   # same clamp as the real robot

    def on_servo_controller(self, m):                       # like Hiwonder: pulse / rad / deg, over `duration`
        if self.target is None:
            return
        now = self.sim_now()
        for sp in m.position:
            name = SERVO_IDS.get(int(sp.id))
            if name is None:
                continue
            if m.position_unit == "pulse":
                goal = pulse_to_rad(name, float(sp.position))
            elif m.position_unit == "rad":
                goal = pulse_to_rad(name, rad_to_pulse(name, float(sp.position)))
            elif m.position_unit == "deg":
                goal = pulse_to_rad(name, rad_to_pulse(name, math.radians(float(sp.position))))
            else:
                self.get_logger().warn("unknown position_unit '%s'" % m.position_unit); return
            if m.duration > 0 and now > 0:
                self.moves[name] = (self.current(name, now), goal, now, float(m.duration))
            else:
                self.moves.pop(name, None); self.target[name] = goal

    def on_sim_states(self, m):
        self.sim_pos = dict(zip(m.name, m.position))
        if self.target is None and all(j in self.sim_pos for j in ARM + ["gripper_base_joint"]):
            self.target = {j: self.sim_pos[j] for j in ARM}
            q = self.sim_pos["gripper_base_joint"]
            self.target["r_joint"] = pulse_to_rad("r_joint", gripper_pulse_from_q(q))
            self.get_logger().info("ready - arm holds its current pose; listening on controller/cmd_vel, "
                                   "joint_controller, servo_controller")

    # ---------- helpers ----------
    def sim_now(self):
        return self.get_clock().now().nanoseconds * 1e-9   # 0.0 until /clock arrives

    def current(self, name, now):
        mv = self.moves.get(name)
        if mv is None:
            return self.target[name]
        a, b, t0, d = mv
        f = min(1.0, max(0.0, (now - t0) / d))
        if f >= 1.0:
            self.moves.pop(name); self.target[name] = b
            return b
        return a + (b - a) * f

    # ---------- output ----------
    def step(self):
        vx, vy, w = self.cmd
        if self.last_cmd is None or (self.steady.now() - self.last_cmd).nanoseconds * 1e-9 > CMD_TIMEOUT_S:
            vx = vy = w = 0.0
        v = {"FL": vx - vy - K * w, "BL": vx + vy - K * w, "FR": vx + vy + K * w, "BR": vx - vy + K * w}
        names, pos, vel = [], [], []
        for k in ("FL", "BL", "FR", "BR"):
            names.append(WHEELS[k]); pos.append(0.0); vel.append(SIGN[k] * v[k] / R)   # stiffness 0: position ignored
        if self.target is not None:
            now = self.sim_now()
            for j in ARM:
                names.append(j); pos.append(self.current(j, now)); vel.append(0.0)
            q = gripper_q_from_pulse(rad_to_pulse("r_joint", self.current("r_joint", now)))
            for j, p in gripper_joints(q).items():
                names.append(j); pos.append(p); vel.append(0.0)
        js = JointState(); js.name, js.position, js.velocity = names, pos, vel
        self.pub_cmd.publish(js)

        if self.sim_pos:                                   # feedback in Hiwonder's names and units
            st = JointState()
            st.header.stamp = self.get_clock().now().to_msg()
            for j in ARM:
                if j in self.sim_pos:
                    st.name.append(j); st.position.append(self.sim_pos[j])
            if "gripper_base_joint" in self.sim_pos:
                st.name.append("r_joint")
                st.position.append(pulse_to_rad("r_joint", gripper_pulse_from_q(self.sim_pos["gripper_base_joint"])))
            self.pub_state.publish(st)


def main():
    rclpy.init()
    node = SimBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        js = JointState(); js.name = list(WHEELS.values()); js.position = [0.0] * 4; js.velocity = [0.0] * 4
        node.pub_cmd.publish(js)
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
