#!/usr/bin/env python3
"""make_egg_scene.py (CJ 2026-12-01) - builds SPRINT5/sim/isaacsim/LanderPi_egg.usd (capsule) or LanderPi_egg_mesh.usd (egg-shaped mesh):
the LanderPi only + one green egg, for r6_sim.py.
Copy of SPRINT3/isaacsim/LanderPi.usd (robot, sensor graph, grid room; NOT changed) with /MissionEnv (2 tables + blue cube) removed,
the robot payload path re-pointed to SPRINT3/isaacsim/robots/, and /TestObject added: the same egg as add_test_object.py
(lying, 0.057 kg, across the robot, at base_link (0.1975, 0)). Needs pxr: Isaac Sim's python, or pip install usd-core.
Size = the measured egg (egg_profile.csv: 56.0 mm long, 43.4 mm wide; was the assumed 43 x 57 mm before 2026-12-01).
  capsule: as the egg model was trained (cylinder + half spheres).
  mesh:    the measured outline (egg_profile.csv, blunt end toward the robot's right) revolved about its long axis, convex-hull collider.
No lidar and no depth point cloud (their sensor-graph nodes are removed: not used for the egg, they slow the sim down).
The arm STARTS IN THE HOME (boot) POSE: servos 500 / 730 / 130 / 100 / 500 (real LanderPi boot pose, jog.py HOME, measured 2026-11-16),
set as each joint's start position and drive target (as EC545 set_home_pose.py), and the arm links are posed there
(so the arm is at home before Play too). UNVERIFIED: that a higher pulse turns each sim joint
the same way as on the real robot - check on Play that the arm is folded, camera looking ahead and down.
  python3 make_egg_scene.py              # capsule -> isaacsim/LanderPi_egg.usd
  python3 make_egg_scene.py --shape mesh # mesh    -> isaacsim/LanderPi_egg_mesh.usd
"""
import argparse, csv, math, os, sys
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("LANDERPI_USD") or sys.exit("set LANDERPI_USD to the LanderPi scene (Isaac Sim import of Hiwonder's robot model, not in this repo)")
ROBOTS = os.path.join(os.path.dirname(os.path.abspath(SRC)), "robots")   # the scene loads ./robots/... payloads
ap = argparse.ArgumentParser(); ap.add_argument("--shape", choices=["capsule", "mesh"], default="capsule"); SHAPE = ap.parse_args().shape
OUT = os.path.join(HERE, "isaacsim", "LanderPi_egg.usd" if SHAPE == "capsule" else "LanderPi_egg_mesh.usd")
PROFILE = os.path.join(HERE, "egg_profile.csv")     # measured outline: x from the blunt end, half-width r (mm)
X_BASE, Y_BASE = 0.1975, 0.0          # as add_test_object.py
EGG_D, EGG_L, EGG_YAW_DEG, EGG_MASS = 0.0434, 0.0560, 90.0, 0.057   # measured (egg_profile.csv); mass ASSUMED (USDA large)
N_AROUND = 48                         # mesh: segments around the long axis
FRICTION, BASE_LINK_HEIGHT, ROOT = (0.6, 0.5), 0.054, "/TestObject"

src = Sdf.Layer.FindOrOpen(SRC)
dst = Sdf.Layer.FindOrOpen(OUT) if os.path.exists(OUT) else Sdf.Layer.CreateNew(OUT)   # overwrite in place
dst.TransferContent(src)
REL = os.path.relpath(ROBOTS, os.path.dirname(os.path.abspath(OUT))).replace(os.sep, "/") + "/"
UsdUtils.ModifyAssetPaths(dst, lambda p: p.replace("./robots/", REL, 1) if p.startswith("./robots/") else p)
st = Usd.Stage.Open(dst)
st.RemovePrim("/MissionEnv")
for node in ("LidarRP", "LidarScan", "CamPoints"):        # FASTER SIM: the RTX lidar and the depth point cloud are not used for the egg
    st.RemovePrim("/LanderPi_Sensors/" + node)             # (estimate uses rgb0/image, depth0/image_raw, depth0/camera_info only)
PHYS = os.path.join(ROBOTS, "landerpi_description", "landerpi_mecanum_mass", "payloads", "Physics", "physics.usda")
PHYS_LAYER = Sdf.Layer.FindOrOpen(PHYS)                # keep a reference: the specs below live in it
JOINT_SPECS = []
PHYS_LAYER.Traverse("/", lambda path: JOINT_SPECS.append(PHYS_LAYER.GetPrimAtPath(path))
                    if path.IsPrimPath() and PHYS_LAYER.GetPrimAtPath(path).typeName == "PhysicsRevoluteJoint" else None)
HOME_PULSE = {"joint1": 500, "joint2": 730, "joint3": 130, "joint4": 100, "joint5": 500}
for j, pulse in HOME_PULSE.items():                 # pulse 500 = 0 deg, 1000 pulses = 240 deg (as the sim bridge)
    deg = (pulse - 500) * 0.24
    jp = st.GetPrimAtPath("/rosmentor/Physics/" + j)
    for a in ("state:angular:physics:position", "drive:angular:physics:targetPosition"):
        jp.GetAttribute(a).Set(deg)
    print("%s home %d pulses = %+.1f deg" % (j, pulse, deg))
    # also pose the link itself (what you see before Play): turn joint's child link (body1) by deg about the joint axis.
    # The child's origin is on the joint (localPos1 = 0), so only its orient changes: q_new = q_old * localRot1 * R(axis, deg) * localRot1^-1
    js = next(x for x in JOINT_SPECS if x.name == j)    # joint data from the robot's physics layer (behind a variant, so read directly)
    link = st.GetPrimAtPath(js.relationships["physics:body1"].targetPathList.GetAddedOrExplicitItems()[0])
    lr = js.attributes["physics:localRot1"].default
    ax = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[js.attributes["physics:axis"].default]
    lrd = Gf.Quatd(lr.GetReal(), Gf.Vec3d(lr.GetImaginary()))
    rot = Gf.Rotation(ax, deg).GetQuat()
    oa = link.GetAttribute("xformOp:orient"); qo = oa.Get()
    qn = Gf.Quatd(qo.GetReal(), Gf.Vec3d(qo.GetImaginary())) * lrd * rot * lrd.GetInverse()
    oa.Set(Gf.Quatf(qn.GetReal(), Gf.Vec3f(qn.GetImaginary())))

base = next(p for p in st.Traverse() if p.GetName() == "base_link" and p.GetParent().GetName() == "base_footprint")   # (offline, RigidBodyAPI is not visible)
M = UsdGeom.XformCache().GetLocalToWorldTransform(base)
o = M.ExtractTranslation(); fwd = M.TransformDir(Gf.Vec3d(1, 0, 0)); ryaw = math.atan2(fwd[1], fwd[0])
wx = o[0] + X_BASE * math.cos(ryaw) - Y_BASE * math.sin(ryaw)
wy = o[1] + X_BASE * math.sin(ryaw) + Y_BASE * math.cos(ryaw)
floor_z = o[2] - BASE_LINK_HEIGHT

UsdGeom.Xform.Define(st, ROOT)
look = UsdShade.Material.Define(st, ROOT + "/Looks/Green")
sh = UsdShade.Shader.Define(st, ROOT + "/Looks/Green/Shader")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.75, 0.15))
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
phys = UsdShade.Material.Define(st, ROOT + "/Physics/Friction")
api = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
api.CreateStaticFrictionAttr().Set(FRICTION[0]); api.CreateDynamicFrictionAttr().Set(FRICTION[1]); api.CreateRestitutionAttr().Set(0.0)
if SHAPE == "capsule":
    g = UsdGeom.Capsule.Define(st, ROOT + "/Egg")
    g.CreateRadiusAttr(EGG_D / 2.0); g.CreateHeightAttr(EGG_L - EGG_D); g.CreateAxisAttr("X")
else:
    rows = [r for r in csv.reader(l for l in open(PROFILE) if not l.startswith("#"))][1:]
    xr = [(float(a) / 1000.0, float(b) / 1000.0) for a, b in rows]
    L = xr[-1][0]; ring = xr[1:-1]                     # the two ends (r = 0) are single points
    pts = [Gf.Vec3f(-L / 2.0, 0, 0)]                   # blunt end at local -X
    for xv, rv in ring:
        pts += [Gf.Vec3f(xv - L / 2.0, rv * math.cos(2 * math.pi * k / N_AROUND), rv * math.sin(2 * math.pi * k / N_AROUND)) for k in range(N_AROUND)]
    pts.append(Gf.Vec3f(L / 2.0, 0, 0))
    tip, nr, cnt, idx = len(pts) - 1, len(ring), [], []
    for k in range(N_AROUND):                          # outward-facing faces (right-handed, normals out)
        k1 = (k + 1) % N_AROUND
        cnt.append(3); idx += [0, 1 + k1, 1 + k]
        for i_ in range(nr - 1):
            a0, a1 = 1 + i_ * N_AROUND, 1 + (i_ + 1) * N_AROUND
            cnt.append(4); idx += [a0 + k, a0 + k1, a1 + k1, a1 + k]
        last = 1 + (nr - 1) * N_AROUND
        cnt.append(3); idx += [last + k, last + k1, tip]
    g = UsdGeom.Mesh.Define(st, ROOT + "/Egg")
    g.CreatePointsAttr(pts); g.CreateFaceVertexCountsAttr(cnt); g.CreateFaceVertexIndicesAttr(idx)
    g.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.MeshCollisionAPI.Apply(g.GetPrim()).CreateApproximationAttr("convexHull")   # an egg is convex
x = UsdGeom.Xformable(g)
x.AddTranslateOp().Set(Gf.Vec3d(wx, wy, floor_z + EGG_D / 2.0 + 0.001))
x.AddRotateZOp().Set(math.degrees(ryaw) + EGG_YAW_DEG)
UsdPhysics.CollisionAPI.Apply(g.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(g.GetPrim())
UsdPhysics.MassAPI.Apply(g.GetPrim()).CreateMassAttr(EGG_MASS)
b = UsdShade.MaterialBindingAPI.Apply(g.GetPrim()); b.Bind(look); b.Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")
dst.Save()
print("base_link world (%.3f, %.3f, %.3f) yaw %.0f deg | egg world (%.3f, %.3f, %.3f) | saved %s" % (
    o[0], o[1], o[2], math.degrees(ryaw), wx, wy, floor_z + EGG_D / 2.0 + 0.001, os.path.normpath(OUT)))
