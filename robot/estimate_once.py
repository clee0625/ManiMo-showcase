#!/usr/bin/env python3
"""estimate_once.py - grab ONE RGB + depth frame from the LanderPi camera, look up the camera pose with TF, run
estimate() and print the result. Saves the frame (npz + png) BEFORE estimating, so a failed estimate still leaves data.
It only listens: nothing is commanded.

Topics (same names in Isaac Sim and on the real robot, real names read 2026-11-16):
  /ascamera/camera_publisher/rgb0/image, /ascamera/camera_publisher/depth0/image_raw, .../depth0/camera_info, /tf
Sim needs /tf from robot_state_publisher + the depth_cam_link -> depth_camera_link static transform (see README).

Sim (WSL, sim playing):  RUST_LOG=off python3 estimate_once.py --sim-time
Real robot (container):  python3 estimate_once.py

Checks printed for the real robot (all UNVERIFIED there until these lines look right):
  depth unit   'depth at image centre' should match a ruler from the camera lens to the surface at the image centre
  camera frame --cam-frame auto guesses whether the depth frame is an optical frame (z forward) or a body frame (x forward)
               from the fact that the camera looks DOWNWARD; override with --cam-frame optical|body if the guess is wrong
  surface fit  'surface fit' should read: normal close to [0, 0, 1], offset within a few cm of 0. If not, the TF, the
               frame convention or the depth unit is wrong and the object numbers below it cannot be trusted
  alignment    RGB and depth must have the same size; pixel alignment between them is assumed, NOT checked
"""
import argparse
import os
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from estimate import back_project, depth_m, estimate, floor_plane, fmt  # noqa: E402

NS = "/ascamera/camera_publisher"
R_BODY_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # optical axes written in a body frame


def img_to_np(m: Image) -> np.ndarray:
    enc = m.encoding.lower()
    if enc in ("rgb8", "bgr8"):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 3].reshape(m.height, m.width, 3)
        return a[..., ::-1] if enc == "bgr8" else a
    if enc in ("rgba8", "bgra8"):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, : m.width * 4].reshape(m.height, m.width, 4)
        a = a[..., :3]
        return a[..., ::-1] if enc == "bgra8" else a
    if enc == "32fc1":
        return np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, : m.width]
    if enc in ("16uc1", "mono16"):
        return np.frombuffer(m.data, np.uint16).reshape(m.height, m.step // 2)[:, : m.width]
    raise ValueError(f"unsupported encoding {m.encoding}")


def quat_to_T(t, q) -> np.ndarray:
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [t.x, t.y, t.z]
    return T


def to_optical(T: np.ndarray, mode: str = "auto"):
    """Return (T base <- optical frame, convention used). estimate() needs an optical frame: z forward, x right, y down.
    auto: a camera looking downward has its optical z axis pointing down (R[2,2] < 0); a body frame (x forward, z up)
    then has x pointing down (R[2,0] < 0) and z pointing up. Only valid while the camera looks below the horizon."""
    R = T[:3, :3]
    if mode == "auto":
        if R[2, 2] < -0.1:
            mode = "optical"
        elif R[2, 0] < -0.1:
            mode = "body"
        else:
            return T, "optical (auto could not tell - camera not looking down?)"
    if mode == "body":
        T2 = T.copy()
        T2[:3, :3] = R @ R_BODY_OPT
        return T2, "body -> converted to optical"
    return T, "optical"


def save_png(path: str, rgb: np.ndarray) -> bool:
    try:
        from PIL import Image as PI
        PI.fromarray(np.ascontiguousarray(rgb)).save(path)
        return True
    except ImportError:
        pass
    try:
        import cv2
        return bool(cv2.imwrite(path, np.ascontiguousarray(rgb[..., ::-1])))
    except ImportError:
        return False


class Grab(Node):
    def __init__(self, sim_time):
        super().__init__("estimate_once", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, sim_time)])
        self.rgb = self.depth = self.info = None
        self.create_subscription(Image, NS + "/rgb0/image", lambda m: setattr(self, "rgb", m), 2)
        self.create_subscription(Image, NS + "/depth0/image_raw", lambda m: setattr(self, "depth", m), 2)
        self.create_subscription(CameraInfo, NS + "/depth0/camera_info", lambda m: setattr(self, "info", m), 2)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-time", action="store_true", help="use /clock (Isaac Sim)")
    ap.add_argument("--base", default="base_footprint", help="frame with the floor / table at z = 0 (used for the geometry)")
    ap.add_argument("--out-frame", default="base_link", help="frame for pos / heading_out_deg (SY's policy: base_link)")
    ap.add_argument("--cam-frame", default="auto", choices=("auto", "optical", "body"), help="axis convention of the depth frame")
    ap.add_argument("--out", default="perception_frames", help="folder for the saved frame")
    a = ap.parse_args()
    rclpy.init()
    n = Grab(a.sim_time)
    t0 = time.time()
    T = None
    while time.time() - t0 < 15.0:
        rclpy.spin_once(n, timeout_sec=0.1)
        if n.rgb is None or n.depth is None or n.info is None:
            continue
        try:
            tr = n.tf.lookup_transform(a.base, n.depth.header.frame_id, Time())
            to = n.tf.lookup_transform(a.out_frame, a.base, Time())
            T = quat_to_T(tr.transform.translation, tr.transform.rotation)
            T_out = quat_to_T(to.transform.translation, to.transform.rotation)
            break
        except Exception as e:  # noqa: BLE001
            last = str(e)
    if T is None:
        have = dict(rgb=n.rgb is not None, depth=n.depth is not None, info=n.info is not None)
        sys.exit(f"[EST] no complete frame + TF within 15 s: {have} {locals().get('last', '')}")
    rgb, depth = img_to_np(n.rgb), img_to_np(n.depth)
    K = np.array(n.info.k, float).reshape(3, 3)
    enc = n.depth.encoding
    T_raw = T
    T, conv = to_optical(T_raw, a.cam_frame)
    dt = abs((n.rgb.header.stamp.sec + n.rgb.header.stamp.nanosec * 1e-9) -
             (n.depth.header.stamp.sec + n.depth.header.stamp.nanosec * 1e-9))

    os.makedirs(a.out, exist_ok=True)                    # save first: a failed estimate still leaves the frame
    stamp = time.strftime("%H%M%S")
    np.savez_compressed(os.path.join(a.out, f"frame_{stamp}.npz"), rgb=rgb, depth=depth, K=K, T=T, T_raw=T_raw, T_out=T_out,
                        encoding=enc, frame=n.depth.header.frame_id)
    png = save_png(os.path.join(a.out, f"frame_{stamp}.png"), rgb)
    print(f"[EST] saved {a.out}/frame_{stamp}.npz" + (" + .png" if png else " (no png: PIL / cv2 missing)"), flush=True)

    print(f"[EST] rgb {n.rgb.encoding} {rgb.shape} | depth {enc} {depth.shape} frame {n.depth.header.frame_id} | "
          f"rgb-depth stamp gap {dt * 1000:.0f} ms", flush=True)
    print(f"[EST] K fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f}", flush=True)
    print(f"[EST] camera frame: {conv} | camera in {a.base}: xyz {np.round(T[:3, 3], 3).tolist()}, looking along "
          f"{np.round(T[:3, 2], 2).tolist()} | {a.base} in {a.out_frame}: xyz {np.round(T_out[:3, 3], 4).tolist()}", flush=True)

    d = depth_m(depth, enc)
    h, w = d.shape
    c = d[h // 2 - 5: h // 2 + 5, w // 2 - 5: w // 2 + 5]
    valid = np.isfinite(d)
    if valid.any():
        print(f"[EST] depth valid {100.0 * valid.mean():.0f} % | at image centre {np.nanmedian(c) if np.isfinite(c).any() else float('nan'):.3f} m"
              f" | min {np.nanmin(d):.3f} median {np.nanmedian(d):.3f} max {np.nanmax(d):.3f} m  <- compare the centre value "
              f"with a ruler", flush=True)
        plane = floor_plane(back_project(valid, d, K) @ T[:3, :3].T + T[:3, 3])
        if plane is None:
            print(f"[EST] surface fit: NONE - too few points within 3 cm of z = 0 in {a.base}. The TF, the frame convention "
                  f"or the depth unit is probably wrong; object numbers below are not trustworthy", flush=True)
        else:
            print(f"[EST] surface fit: normal {np.round(plane[0], 3).tolist()} offset {plane[1] * 1000:+.0f} mm  (good: normal "
                  f"near [0, 0, 1], offset within a few cm)", flush=True)
    else:
        print("[EST] depth image has NO valid pixel", flush=True)

    if rgb.shape[:2] != depth.shape:
        print(f"[EST] STOP: rgb {rgb.shape[:2]} and depth {depth.shape} differ in size - they are not pixel-aligned, so no "
              f"estimate was made. The frame is saved for working out the alignment.", flush=True)
    else:
        try:
            objs = estimate(rgb, depth, K, T, enc, T_out_base=T_out, out_frame=a.out_frame)
            for o in objs:
                print("[EST] " + fmt(o), flush=True)
            if not objs:
                print("[EST] no coloured object found (check the saved png: is an object in view?)", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[EST] estimate() failed: {type(e).__name__}: {e}  (the frame is saved)", flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
