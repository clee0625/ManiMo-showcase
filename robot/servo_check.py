#!/usr/bin/env python3
"""
servo_check.py - LanderPi: test ONE servo at a time with a small move, read back what really happened, and log it.

Why: after the servo 4 incident (2026-11) we need, for every servo: its ID, which joint it drives, which way a HIGHER
pulse moves it, and whether it reaches its target. A servo that cannot reach its target keeps pushing (stall) and
overheats, so this script reads the real position back and backs off at once if the servo did not arrive.

Per servo:  read position + temperature -> you confirm -> move by +STEP pulses -> read back -> you type what moved ->
            return to the start position -> read back.  Everything goes to a CSV file.

  python3 servo_check.py --read-only            # moves NOTHING: prints position / temperature of every servo
  python3 servo_check.py --ids 2                # test servo 2 only (+10 pulses and back)
  python3 servo_check.py                        # all servos 1 2 3 4 5 10, one at a time, asking before each move
  python3 servo_check.py --step -10             # move the other way        (|step| is limited to MAX_STEP)
  python3 servo_check.py --sim --ids 1 2 3 4 5  # Isaac Sim: read-back from /controller_manager/joint_states

REAL ROBOT RULES (team): robot on a stand, arm clear of the floor and the chassis, one person at the power switch.
Moves are relative to the position READ from the servo, never to an assumed pose. NOT previewed in sim for the real
arm's geometry (the sim arm model does not match the real arm yet) - that is why the step is tiny.

Interfaces
  move:      /servo_controller  (servo_controller_msgs/ServosPosition, pulses) - only the tested servo is in the message
  read-back: /ros_robot_controller/bus_servo/get_state (real robot). Field names below are from Hiwonder's driver as
             I remember them (GetBusServoState: request.cmd[] with id + get_position / get_temperature flags,
             response.state[] with position / temperature arrays) - NOT re-checked against the robot. If they differ,
             the script stops BEFORE any move and prints the real definition. It never requests voltage or torque
             state (those crashed the driver on 2026-11).
Needs: source the Hiwonder workspace (robot: inside the MentorPi container; sim: ~/hiwonder_msgs_ws/install/setup.bash)
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time

import rclpy
from sensor_msgs.msg import JointState
from servo_controller_msgs.msg import ServoPosition, ServosPosition

MAX_STEP = 20                 # pulses; larger steps are refused
READ_TRIES = 4                # read attempts before a servo counts as not answering
ARRIVE_TOL = 8                # pulses; farther from the target than this after the move = "did not arrive"
TEMP_MAX = 45                 # deg C default (--temp-max); do not move a servo hotter than this
TEMP_RISE_MAX = 5             # deg C rise during one test -> stop
LIMITS = {10: (200, 700)}     # gripper range agreed by the team; arm servos use 0..1000
RAD_PER_PULSE = math.radians(240.0) / 1000.0
STATE_SRV = "/ros_robot_controller/bus_servo/get_state"
SIM_JOINTS = {1: "joint1", 2: "joint2", 3: "joint3", 4: "joint4", 5: "joint5"}   # gripper read-back not in --sim


class Reader:
    """Reads a servo's real position (pulses) and temperature. Real robot: Hiwonder service. --sim: joint states."""

    def __init__(self, node, sim):
        self.n, self.sim, self.js = node, sim, None
        if sim:
            node.create_subscription(JointState, "/controller_manager/joint_states", lambda m: setattr(self, "js", m), 5)
            return
        types = dict(node.get_service_names_and_types())
        t0 = time.time()
        while STATE_SRV not in types and time.time() - t0 < 5.0:
            rclpy.spin_once(node, timeout_sec=0.2)
            types = dict(node.get_service_names_and_types())
        if STATE_SRV not in types:
            sys.exit(f"service {STATE_SRV} not found - is the robot driver running? (nothing was moved)")
        from rosidl_runtime_py.utilities import get_service
        self.srv = get_service(types[STATE_SRV][0])
        self.cli = node.create_client(self.srv, STATE_SRV)
        req = self.srv.Request()
        if not hasattr(req, "cmd"):
            sys.exit(f"{types[STATE_SRV][0]} has no 'cmd' field: {req.get_fields_and_field_types()} - adapt Reader "
                     f"(nothing was moved)")
        from rosidl_runtime_py.utilities import get_message
        elem = req.get_fields_and_field_types()["cmd"]                 # e.g. sequence<pkg/GetBusServoCmd>
        self.cmd_cls = get_message(elem[elem.index("<") + 1: elem.rindex(">")].replace("/", "/msg/", 1))
        f = self.cmd_cls.get_fields_and_field_types()
        missing = [k for k in ("id", "get_position", "get_temperature") if k not in f]
        if missing:
            sys.exit(f"read-back command lacks {missing}; it has {list(f)} - adapt Reader (nothing was moved)")

    def read(self, sid, tries=READ_TRIES):
        """-> (position pulses or None, temperature deg C or None). The real robot's read service drops a reply now
        and then (about 1 in 30 on 2026-11-11, any servo), so a missed read is repeated before it counts as missing."""
        for k in range(max(1, tries)):
            pos, temp = self._read_once(sid)
            if pos is not None:
                return pos, temp
            time.sleep(0.3)
        return None, None

    def _read_once(self, sid):
        if self.sim:
            t0 = time.time()
            while time.time() - t0 < 2.0:
                rclpy.spin_once(self.n, timeout_sec=0.1)
                if self.js is not None and SIM_JOINTS.get(sid) in self.js.name:
                    rad = self.js.position[list(self.js.name).index(SIM_JOINTS[sid])]
                    return 500.0 + rad / RAD_PER_PULSE, None
            return None, None
        cmd = self.cmd_cls()
        cmd.id, cmd.get_position, cmd.get_temperature = int(sid), 1, 1          # never voltage / torque state
        req = self.srv.Request()
        req.cmd = [cmd]
        fut = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self.n, fut, timeout_sec=2.0)
        res = fut.result() if fut.done() else None
        if res is None or not getattr(res, "state", None):
            return None, None

        def first(v):
            try:
                return float(v[0]) if len(v) else None
            except TypeError:
                return float(v)
        st = res.state[0]
        return first(getattr(st, "position", [])), first(getattr(st, "temperature", []))


def send(pub, sid, pulse, dur):
    m = ServosPosition()
    m.duration, m.position_unit = float(dur), "pulse"
    m.position = [ServoPosition(id=int(sid), position=float(pulse))]
    pub.publish(m)


def main():
    ap = argparse.ArgumentParser(description="Test LanderPi servos one at a time with a small move and read-back")
    ap.add_argument("--ids", nargs="+", type=int, default=[1, 2, 3, 4, 5, 10])
    ap.add_argument("--step", type=int, default=10, help="pulses, + or - (|step| <= %d)" % MAX_STEP)
    ap.add_argument("--t", type=float, default=1.0, help="move duration in seconds")
    ap.add_argument("--temp-max", type=float, default=TEMP_MAX, help="deg C; hotter servos are not moved")
    ap.add_argument("--read-only", action="store_true", help="only read position / temperature, move nothing")
    ap.add_argument("--sim", action="store_true", help="Isaac Sim: read back from /controller_manager/joint_states")
    ap.add_argument("--out", default=time.strftime("servo_check_%m%d_%H%M%S.csv"))
    a = ap.parse_args()
    if a.step == 0 or abs(a.step) > MAX_STEP:
        sys.exit(f"--step must be between -{MAX_STEP} and {MAX_STEP}, not 0")

    rclpy.init()
    n = rclpy.create_node("servo_check")
    rd = Reader(n, a.sim)
    pub = n.create_publisher(ServosPosition, "/servo_controller", 1)
    rows = []
    try:
        for sid in a.ids:
            pos, temp = rd.read(sid)
            print(f"\nservo {sid}: position {pos} pulses, temperature {temp} C")
            row = dict(id=sid, start=pos, temp_start=temp, step=a.step, target="", reached="", temp_end="",
                       back="", observed="", result="read only" if a.read_only else "")
            rows.append(row)
            if a.read_only:
                continue
            if pos is None:
                row["result"] = "SKIPPED: no position read-back"
                print("   no position read-back -> NOT moved"); continue
            if temp is not None and temp > a.temp_max:
                row["result"] = f"SKIPPED: {temp} C"
                print(f"   hotter than {a.temp_max} C -> NOT moved"); continue
            lo, hi = LIMITS.get(sid, (0, 1000))
            target = pos + a.step
            if not lo <= target <= hi or not lo <= pos <= hi:
                row["result"] = f"SKIPPED: outside {lo}..{hi}"
                print(f"   start {pos} or target {target} outside {lo}..{hi} -> NOT moved"); continue
            if pub.get_subscription_count() == 0:
                t0 = time.time()
                while pub.get_subscription_count() == 0 and time.time() - t0 < 10.0:
                    rclpy.spin_once(n, timeout_sec=0.1)
                if pub.get_subscription_count() == 0:
                    sys.exit("no subscriber on /servo_controller - nothing sent")
            ans = input(f"   move servo {sid} from {pos:.0f} to {target:.0f} over {a.t} s? [Enter = yes, s = skip, q = quit] ").strip().lower()
            if ans == "q":
                row["result"] = "quit by operator"; break
            if ans == "s":
                row["result"] = "skipped by operator"; continue
            row["target"] = target
            send(pub, sid, target, a.t)
            time.sleep(a.t + 0.5)
            got, temp2 = rd.read(sid)
            row["reached"], row["temp_end"] = got, temp2
            print(f"   read back {got} (target {target:.0f}), temperature {temp2} C")
            stalled = got is None or abs(got - target) > ARRIVE_TOL
            hot = temp is not None and temp2 is not None and temp2 - temp > TEMP_RISE_MAX
            if stalled or hot:
                hold = got if got is not None else pos              # stop pushing: target = where it really is
                send(pub, sid, hold, 0.3)
                row["result"] = "STOPPED: " + ("did not arrive (possible stall)" if stalled else "temperature rise")
                print(f"   !! {row['result']} -> servo told to hold {hold:.0f}. Check the arm before continuing.")
                break
            row["observed"] = input("   what moved, and which way? (e.g. 'shoulder up', 'nothing') ").strip()
            send(pub, sid, pos, a.t)
            time.sleep(a.t + 0.5)
            back, _ = rd.read(sid)
            row["back"] = back
            ok = back is not None and abs(back - pos) <= ARRIVE_TOL
            row["result"] = "ok" if ok else "did not return to start"
            print(f"   back at {back} (start {pos:.0f}) -> {row['result']}")
            if not ok:
                send(pub, sid, back if back is not None else pos, 0.3)
                break
    except KeyboardInterrupt:
        print("\ninterrupted - no further moves")
    finally:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
            w.writeheader(); w.writerows(rows)
        print(f"\nlog: {a.out}")
        n.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
