#!/usr/bin/env python3
"""estimate.py - object estimate from the LanderPi wrist camera (RGB + depth), v0, classical (no learned model).

    estimate(rgb, depth, K, T_base_cam, ..., T_out_base=None, out_frame=...) -> list of objects, each a dict:
        color, force_class_n (grip-force limit), force_onehot (policy input, 4 values, never all zeros)
        pos [x, y, z] (m, object CENTRE in `frame`; base_link if T_out_base is given), pos_b (same in base_footprint)
        shape ('cuboid' | 'cylinder' | 'sphere' | 'cylinder_lying'; always a best guess) + shape_conf ('ok' | 'low')
            + conf_reasons
        length (long side), width (short side), height (m); a box is a cuboid with length != width
        heading_deg / heading_out_deg: long-axis yaw, 0..180 deg (180-degree symmetric), in base_footprint / `frame`;
            heading_ok False when length ~ width (heading meaningless)
        top_z, support_z, support, top_flat, top_fill, n_top, n_points (diagnostics)

Pipeline (one call per frame):
    1. colour mask in HSV (COLORS table below) AND valid depth
    2. largest connected blob per colour (scipy if available, else the whole mask)
    3. back-project the blob's pixels with the pinhole intrinsics K (ROS optical frame: x right, y down, z forward)
    4. transform to the base frame with T_base_cam (4x4, from TF on the robot: base_footprint <- camera optical frame)
    5. keep points above the floor (z > FLOOR_MIN): drops floor pixels of the same colour (the arena floor has blue and
       green tape)
    6. geometry from the points (z = height above the fitted floor):
         support = lowest visible point (floor or table top); if only the top face is visible (camera straight above),
                   the surface in a ring of pixels around the object (support 'ring'); height = top - support;
         footprint = smallest rectangle around the top patch (or all points if the top patch is small):
                     length, width, heading (long side), x-y centre
         shape:  curved top (flat_ratio < CURVED_SPLIT) and long (length > 1.6 x width) -> cylinder_lying
                 curved top, not long (or no top patch) -> sphere (support from the diameter if the underside is hidden)
                 flat top: patch round vs square (hull_fill: circle ~0.79, square ~1.0) -> cylinder / cuboid
         centre: x-y = middle of the top patch's rectangle (top cap of a sphere, ridge of a lying cylinder);
                 z = (top + support) / 2
       From one viewpoint only the camera-facing side is seen, so width/length come from the visible points and can be
       short by the hidden half: v0 HEURISTIC, to be measured against ground truth in sim (tools/cube_truth.py).

Floor: fitted per frame (floor_plane, RANSAC) and heights measured from it, not from z = 0 of the TF.
Range: points farther than MAX_RANGE from the camera are ignored.
Depth: 32FC1 = metres (Isaac Sim, checked 2026-11-08); 16UC1 / mono16 = millimetres ASSUMED. The real LanderPi camera
publishes mono16, 640x400 (read 2026-11-16); its unit is NOT yet checked against a ruler. Handled by depth_m().
Colours -> force classes: team decision 2026-11-08 (red 0.5, yellow 1.0, green 1.5, blue 1.75 N); one line to change.
HSV ranges are starting values (OpenCV-style H 0..180), to be tuned on sim and real images.
"""
from __future__ import annotations

import numpy as np

COLORS = {  # name: (force limit N, [(h_lo, h_hi), ...], s_min, v_min)   H in 0..180 like OpenCV
    "red": (0.5, [(0, 8), (172, 180)], 120, 60),
    "yellow": (1.0, [(20, 35)], 120, 80),
    "green": (1.5, [(40, 85)], 100, 50),
    "blue": (1.75, [(95, 130)], 120, 50),
}
FLOOR_MIN = 0.005     # m, points lower than this above the floor are ignored
TOP_TOL = 0.004       # m, "top patch" = points within this of the highest point
MIN_POINTS = 30       # fewer valid points -> no estimate (too far / occluded / out of range)
FILL_SPLIT = 0.90      # hull fill below this -> cylinder (circle 0.785, square 1.0; hull of a pixel grid
                       # reads a little under the true shape) - starting value, check on more sim frames
TOP_PCT = 98           # top of the object = this percentile of the heights, not the maximum: real depth has ~1 mm noise
                       # (floor residual std 0.9-1.1 mm on the real camera, 2026-11-17), so the max is a noise spike
FLAT_A, FLAT_B = 0.003, 0.009   # m; flat_ratio = points within FLAT_A of the top / points within FLAT_B of the top
CURVED_SPLIT = 0.50    # flat_ratio below this = curved top. Synthetic with 1 mm noise + real frame (2026-11-17):
                       # spheres 0.37-0.46 | lying cylinders 0.51-0.65 | cubes, boxes, upright cylinders 0.58-0.89
                       # (real 30 mm cubes 0.67-0.69). v1 of this test (share within 1 mm of the max) called every real
                       # cube a sphere.
LYING_SPLIT = 0.66     # a LONG object with flat_ratio below this is a lying cylinder (long boxes: 0.76-0.89)
MIN_TOP = 60          # fewer top-face points -> shape_conf 'low' (footprint from all visible points)
RING_IN, RING_OUT = 3, 10   # px: ring around the object's blob used to measure the surface it stands on
RING_MIN = 30          # fewer ring points -> no ring estimate
MAX_RANGE = 1.5       # m from the camera; farther points are dropped (height error grows with distance)
FLOOR_TOL = 0.003     # m, RANSAC inlier distance for the floor plane


def floor_plane(pb: np.ndarray, iters: int = 150, seed: int = 0):
    """Fit the floor plane to base-frame points near z = 0 (RANSAC + least squares).
    Returns (n, d) with n pointing up, height(p) = p @ n + d; None if too few floor points.
    Why: TF / camera mounting errors tilt the floor (sim frame 2026-11-08: floor read +3 mm at 0.7 m, +10 mm at 3 m),
    so a fixed z threshold either keeps floor pixels or cuts small objects."""
    c = pb[np.abs(pb[:, 2]) < 0.03]
    if len(c) < 200:
        return None
    rng = np.random.default_rng(seed)
    sub = c[rng.choice(len(c), min(len(c), 5000), replace=False)]
    best, best_n = None, 0
    for _ in range(iters):
        a, b, e = sub[rng.choice(len(sub), 3, replace=False)]
        n = np.cross(b - a, e - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if n[2] < 0.9:                                  # floor must be roughly horizontal in the base frame
            continue
        inl = np.abs((sub - a) @ n) < FLOOR_TOL
        if inl.sum() > best_n:
            best, best_n = inl, inl.sum()
    if best is None:
        return None
    p = sub[best]                                       # least-squares refine: z = ax + by + c
    A = np.c_[p[:, 0], p[:, 1], np.ones(len(p))]
    a_, b_, c_ = np.linalg.lstsq(A, p[:, 2], rcond=None)[0]
    n = np.array([-a_, -b_, 1.0])
    k = np.linalg.norm(n)
    return n / k, -c_ / k


def force_onehot(color: str) -> list[float]:
    """Policy input: one-hot over the force classes in COLORS order (0.5, 1.0, 1.5, 1.75 N). Never all zeros: training
    gives 'infeasible' envs the highest class one-hot (lift_crush.assign_force_class), and the camera cannot see
    feasibility (it depends on mass and friction)."""
    names = list(COLORS)
    return [1.0 if n == color else 0.0 for n in names]


def depth_m(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Depth image -> metres (float32), invalid (0, nan, inf) -> nan."""
    d = depth.astype(np.float32)
    if encoding.upper().startswith("16U") or encoding.lower() == "mono16":   # real LanderPi camera: mono16 (2026-11-16)
        d = d / 1000.0                                                        # millimetres ASSUMED - check with a ruler
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return d


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB (H, W, 3) -> HSV with H in 0..180, S and V in 0..255 (OpenCV convention), numpy only."""
    x = rgb.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    diff = mx - mn
    h = np.zeros_like(mx)
    m = diff > 1e-6
    rm = m & (mx == r)
    gm = m & (mx == g) & ~rm
    bm = m & ~rm & ~gm
    h[rm] = ((g - b)[rm] / diff[rm]) % 6
    h[gm] = (b - r)[gm] / diff[gm] + 2
    h[bm] = (r - g)[bm] / diff[bm] + 4
    s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0)
    return np.stack([h * 30.0, s * 255.0, mx * 255.0], -1)


def color_mask(hsv: np.ndarray, color: str) -> np.ndarray:
    _, hues, s_min, v_min = COLORS[color]
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hm = np.zeros(h.shape, bool)
    for lo, hi in hues:
        hm |= (h >= lo) & (h <= hi)
    return hm & (s >= s_min) & (v >= v_min)


def largest_blob(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy import ndimage
    except ImportError:
        return mask
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def back_project(mask: np.ndarray, d: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Masked pixels with valid depth -> (N, 3) points in the camera OPTICAL frame (x right, y down, z forward)."""
    v, u = np.nonzero(mask & np.isfinite(d))
    z = d[v, u]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    return np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)


def _hull(xy: np.ndarray) -> np.ndarray:
    """Convex hull of 2-D points (monotone chain), counter-clockwise; may return < 3 points for degenerate input."""
    p = np.unique(np.round(xy, 6), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(pts):
        h = []
        for q in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (q[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (q[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(q)
        return h
    return np.array(half(p)[:-1] + half(p[::-1])[:-1])


def min_rect(xy: np.ndarray):
    """Smallest enclosing rectangle of 2-D points (a side lies along a hull edge).
    Returns centre (2,), length (long side), width (short side), long-side direction (unit 2-vector), hull fill
    (hull area / rectangle area: square ~1.0, circle ~0.785). Rotation-invariant and not tied to a pixel grid."""
    h = _hull(xy)
    if len(h) < 3:
        c = xy.mean(0)
        return c, 0.0, 0.0, np.array([1.0, 0.0]), 1.0
    x, y = h[:, 0], h[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    best = None
    for e in np.roll(h, -1, 0) - h:
        n = np.linalg.norm(e)
        if n < 1e-12:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = h @ u, h @ v
        A = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or A < best[0]:
            best = (A, u, v, a, b)
    A, u, v, a, b = best
    c = u * (a.max() + a.min()) / 2 + v * (b.max() + b.min()) / 2
    la, lb = a.max() - a.min(), b.max() - b.min()
    if lb > la:
        la, lb, u = lb, la, v
    return c, float(la), float(lb), u, float(area / A) if A > 0 else 1.0


def hull_fill(xy: np.ndarray) -> float:
    """Hull area / smallest enclosing rectangle area (see min_rect)."""
    return min_rect(xy)[4]


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Square dilation by r pixels (numpy only, separable)."""
    if r <= 0:
        return mask.copy()
    H, W = mask.shape
    p = np.pad(mask, r)
    a = np.zeros((H, W + 2 * r), bool)
    for k in range(2 * r + 1):
        a |= p[k:k + H, :]
    out = np.zeros((H, W), bool)
    for k in range(2 * r + 1):
        out |= a[:, k:k + W]
    return out


def ring_mask(m: np.ndarray, r_in: int = RING_IN, r_out: int = RING_OUT) -> np.ndarray:
    """Pixels between r_in and r_out around the blob m: the surface right around the object (table top or floor)."""
    return _dilate(m, r_out) & ~_dilate(m, r_in)


def geometry(p: np.ndarray, ring_h: np.ndarray | None = None) -> dict:
    """Points of one object, z = height above the fitted floor -> centre, size, shape, heading.
    Support = lowest visible point (floor or table top). Footprint (length, width, heading, x-y centre) comes from the
    TOP patch when it has enough points (the hidden far side does not bias it), else from all visible points.
    shape is always a best guess; shape_conf = 'low' when the evidence is thin (few top points, fill near the cuboid /
    cylinder split, or support not seen)."""
    h = p[:, 2]
    top_z = float(np.percentile(h, TOP_PCT))           # robust top (see TOP_PCT); refined below for flat tops
    bottom_z = float(np.percentile(h, 2))              # 2nd percentile: robust to a few stray pixels
    support = "seen"
    ring_z = None
    if ring_h is not None:
        below = ring_h[ring_h < top_z - 0.005]          # surface points lower than the object's top
        if len(below) >= RING_MIN:
            ring_z = float(np.percentile(below, 75))    # 75th pct: table top wins over floor seen past a nearby table edge
    if bottom_z < 0.01:
        bottom_z = 0.0                                 # resting on the floor
    elif top_z - bottom_z < 2 * TOP_TOL:               # only the top face is visible (camera straight above)
        if ring_z is not None:
            bottom_z, support = (0.0 if ring_z < 0.01 else ring_z), "ring"
        else:
            bottom_z, support = 0.0, "assumed_floor"
    height = top_z - bottom_z
    top = p[p[:, 2] > top_z - TOP_TOL]
    top_flat = len(top) / len(p)
    enough_top = len(top) >= MIN_TOP
    # all visible points: used for the lying test (a lying cylinder's top patch is only a thin ridge)
    _, len_all, wid_all, dir_all, _ = min_rect(p[:, :2])
    reasons = []
    if not enough_top:
        reasons.append("few_top_points")
    if support == "assumed_floor":
        reasons.append("support_assumed_floor")
    fill = None
    # flat top: most points near the top lie IN the top face. Curved top: they spread evenly over the height.
    flat_ratio = float((h > top_z - FLAT_A).sum()) / max(int((h > top_z - FLAT_B).sum()), 1)
    curved = flat_ratio < CURVED_SPLIT and enough_top
    long_ = len_all > 1.6 * max(wid_all, 1e-6)
    if long_ and enough_top and flat_ratio < LYING_SPLIT:
        shape = "cylinder_lying"                       # curved top, long
        if not curved:
            reasons.append("flatness_near_split")      # between the sphere and the box range: could be a long box
    elif curved or top_flat < 0.15:
        shape = "sphere"                               # curved top, round (or no top patch at all)
    else:
        fill = hull_fill(top[:, :2]) if len(top) >= 3 else 1.0
        shape = "cylinder" if fill < FILL_SPLIT else "cuboid"
        if FILL_SPLIT - 0.10 <= fill < FILL_SPLIT + 0.04:
            reasons.append("fill_near_split")          # real 30 mm cubes read 0.82-0.93 (ragged edges): cuboid / cylinder
                                                       # is NOT reliable on real data yet
        top_z = float(np.median(h[h > top_z - FLAT_A]))   # flat top: its height = median of the top face (noise averages out)
        height = top_z - bottom_z
    if enough_top and shape != "cylinder_lying" and abs(flat_ratio - CURVED_SPLIT) < 0.05:
        reasons.append("flatness_near_split")
    src = top[:, :2] if enough_top else p[:, :2]
    c, length, width, d, _ = min_rect(src)
    if shape == "cylinder_lying":
        length, d = len_all, dir_all                  # the full visible extent along the axis
        width = height                                 # diameter: the camera never sees the full width of a lying cylinder
    elif shape == "sphere":
        diam = max(len_all, wid_all)                   # silhouette across the view = full diameter
        length = width = diam
        if support == "seen" and height < 0.9 * diam:  # the underside is hidden (camera above): support from diameter
            bottom_z, support = top_z - diam, "from_diameter"
            reasons.append("support_from_diameter")
        height = top_z - bottom_z
    if shape not in ("cylinder_lying", "sphere"):
        # upright box / cylinder: its vertical sides project INSIDE the top face, so the footprint of all visible points
        # is the same rectangle. On real depth the top patch alone reads short (about 10 % of the edge pixels have no
        # depth; 2026-11-17 frame: top patch 23-29 mm, all points 26-30 mm on the same cubes), so take the larger.
        if not enough_top:
            d = dir_all
        length, width = max(length, len_all), max(width, wid_all)
    heading = float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)      # long axis, 0..180 deg (180-degree symmetric)
    out = dict(shape=shape, shape_conf="low" if reasons else "ok", conf_reasons=reasons,
               length=float(length), width=float(width), height=float(height),
               heading_deg=heading, heading_ok=bool(length > 1.15 * max(width, 1e-6)),
               pos_b=[float(c[0]), float(c[1]), (top_z + bottom_z) / 2.0],
               top_z=top_z, support_z=bottom_z, support=support, top_flat=round(top_flat, 2),
               flat_ratio=round(float(flat_ratio), 2), n_top=int(len(top)),
               ring_z=None if ring_z is None else round(ring_z, 4))
    if fill is not None:
        out["top_fill"] = round(float(fill), 2)
    return out


def estimate(rgb: np.ndarray, depth: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, encoding: str = "32FC1",
             colors=None, T_out_base: np.ndarray | None = None, out_frame: str = "base_footprint") -> list[dict]:
    """See module docstring. rgb (H, W, 3) uint8 aligned with depth (H, W); K 3x3; T_base_cam 4x4 (base_footprint <-
    camera optical frame). T_out_base (4x4, out_frame <- base_footprint, e.g. base_link from TF) adds pos / heading in
    that frame; without it pos = pos_b (base_footprint)."""
    d = depth_m(depth, encoding)
    d[d > MAX_RANGE] = np.nan
    hsv = rgb_to_hsv(rgb)
    R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
    plane = floor_plane(back_project(np.ones(d.shape, bool), d, K) @ R.T + t)
    found = []
    for name in colors or COLORS:
        # floor-coloured pixels must not join the object's blob: drop them before picking the largest blob
        m = color_mask(hsv, name) & np.isfinite(d)
        if plane is not None and m.any():
            v, u = np.nonzero(m)
            z = d[v, u]
            p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ R.T + t
            low = (p @ plane[0] + plane[1]) <= FLOOR_MIN
            m[v[low], u[low]] = False
        m = largest_blob(m)
        pc = back_project(m, d, K)
        if len(pc) < MIN_POINTS:
            continue
        pb = pc @ R.T + t
        if plane is not None:
            pb[:, 2] = pb @ plane[0] + plane[1]         # z := height above the fitted floor
        pb = pb[pb[:, 2] > FLOOR_MIN]
        if len(pb) < MIN_POINTS:
            continue
        ring = ring_mask(m) & np.isfinite(d) & ~color_mask(hsv, name)
        ring_h = None
        if ring.any():
            rb = back_project(ring, d, K) @ R.T + t
            ring_h = rb @ plane[0] + plane[1] if plane is not None else rb[:, 2]
        g = geometry(pb, ring_h)
        g.update(color=name, force_class_n=COLORS[name][0], force_onehot=force_onehot(name), n_points=int(len(pb)))
        if T_out_base is None:
            g.update(pos=list(g["pos_b"]), heading_out_deg=g["heading_deg"], frame="base_footprint")
        else:
            pos = T_out_base[:3, :3] @ np.array(g["pos_b"]) + T_out_base[:3, 3]
            h = np.radians(g["heading_deg"])
            dvec = T_out_base[:3, :3] @ np.array([np.cos(h), np.sin(h), 0.0])
            g.update(pos=[float(x) for x in pos], heading_out_deg=float(np.degrees(np.arctan2(dvec[1], dvec[0])) % 180.0),
                     frame=out_frame)
        found.append(g)
    return found


def fmt(o: dict) -> str:
    """One object dict -> one readable line (rounded numbers)."""
    def r(v):
        if isinstance(v, float):
            return round(v, 4)
        if isinstance(v, list):
            return [r(x) for x in v]
        return v
    return " | ".join(f"{k} {r(v)}" for k, v in o.items())


if __name__ == "__main__":
    # self-test with a synthetic scene: camera 0.30 m above the floor looking straight down at a red 30 mm cube
    H, W = 400, 640
    K = np.array([[448.62, 0, 320], [0, 448.62, 200], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])   # optical z (forward) -> base -z (down)
    T[:3, 3] = [0.20, 0.0, 0.30]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    depth = np.full((H, W), 0.30, np.float32)                     # floor
    rgb = np.full((H, W, 3), 200, np.uint8)
    xb = 0.20 - (v - 200) * 0.30 / 448.62                         # base x / y seen by each pixel at floor depth
    yb = -(u - 320) * 0.30 / 448.62
    top = (np.abs(xb - 0.22) < 0.015) & (np.abs(yb - 0.01) < 0.015)
    depth[top] = 0.30 - 0.03
    rgb[top] = [220, 20, 20]
    for o in estimate(rgb, depth, K, T):
        print(fmt(o))
    print("truth: red cuboid, centre (0.220, 0.010, 0.015), width 0.030, height 0.030")
