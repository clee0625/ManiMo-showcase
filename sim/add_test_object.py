# add_test_object.py (CJ 2026-11-25; moved from EC545 to ManiMo SPRINT5/sim 2026-12-01) - one GREEN test object in front of the LanderPi
# for r6_sim.py (Isaac Sim Script Editor)
#
# Creates /TestObject: a 30 mm cube or a lying egg-sized capsule, green (the finder sees red / green / blue only), on the floor at
# (X_BASE, Y_BASE) in base_link (x forward, y left). Default x 0.1975 = the centre of r6_run.py's staging window
# (x 0.17-0.225, |y| <= 0.05) = r6_sim.py's default --obj.
# Run with the simulation STOPPED. Running it again replaces /TestObject (only that prim). File > Save keeps it.
#
# Egg = a capsule (cylinder + two half spheres), as the egg model was trained (SCC job 8928448, patch_r6e.py): lying, long axis
# along EGG_YAW_DEG (0 = along the robot's forward x, 90 = across). 43 x 57 mm is an ASSUMED US "large" egg, not measured;
# training used 40x54 .. 45x60 mm. Mass 0.057 kg: USDA "large" = at least 24 oz per dozen = 56.7 g per egg (USDA Egg-Grading
# Manual, AMS); training randomised mass 0.01-0.08 kg. Friction values are choices (not measured).

import math
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

OBJECT = "egg"                  # "egg" or "cube"
X_BASE, Y_BASE = 0.1975, 0.0    # m, object centre in base_link (x forward, y left)
EGG_D, EGG_L = 0.043, 0.057     # m, egg diameter and total length (ASSUMED)
EGG_YAW_DEG = 90.0              # deg, long axis vs the robot's forward x (90 = across, choice; try 0 too)
EGG_MASS = 0.057                # kg (USDA large, see above)
CUBE = 0.030                    # m edge (kit cube)
CUBE_MASS = 0.020               # kg (choice, = generate_mission_env.py)
FRICTION = (0.6, 0.5)           # static, dynamic (choice, = generate_mission_env.py cube)
BASE_LINK_HEIGHT = 0.054        # m, base_link above the floor (30 mm cube centre is at -0.039 in base_link)
ROOT = "/TestObject"

stage = omni.usd.get_context().get_stage()
base = next(p for p in stage.Traverse() if p.GetName() == "base_link" and p.HasAPI(UsdPhysics.RigidBodyAPI))
M = UsdGeom.XformCache().GetLocalToWorldTransform(base)
o = M.ExtractTranslation()
fwd = M.TransformDir(Gf.Vec3d(1, 0, 0))
ryaw = math.atan2(fwd[1], fwd[0])
wx = o[0] + X_BASE * math.cos(ryaw) - Y_BASE * math.sin(ryaw)
wy = o[1] + X_BASE * math.sin(ryaw) + Y_BASE * math.cos(ryaw)
floor_z = o[2] - BASE_LINK_HEIGHT

if stage.GetPrimAtPath(ROOT).IsValid():
    stage.RemovePrim(ROOT)
    print("removed old", ROOT)
UsdGeom.Xform.Define(stage, ROOT)

look = UsdShade.Material.Define(stage, ROOT + "/Looks/Green")
sh = UsdShade.Shader.Define(stage, ROOT + "/Looks/Green/Shader")
sh.CreateIdAttr("UsdPreviewSurface")
sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1, 0.75, 0.15))
sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
look.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
phys = UsdShade.Material.Define(stage, ROOT + "/Physics/Friction")
api = UsdPhysics.MaterialAPI.Apply(phys.GetPrim())
api.CreateStaticFrictionAttr().Set(FRICTION[0]); api.CreateDynamicFrictionAttr().Set(FRICTION[1]); api.CreateRestitutionAttr().Set(0.0)

if OBJECT == "egg":
    g = UsdGeom.Capsule.Define(stage, ROOT + "/Egg")
    g.CreateRadiusAttr(EGG_D / 2.0)
    g.CreateHeightAttr(EGG_L - EGG_D)            # cylinder part; total length = height + 2 * radius
    g.CreateAxisAttr("X")
    z, yaw, mass = floor_z + EGG_D / 2.0 + 0.001, ryaw + math.radians(EGG_YAW_DEG), EGG_MASS
    what = "egg %.0f x %.0f mm lying, long axis %.0f deg from forward" % (EGG_D * 1000, EGG_L * 1000, EGG_YAW_DEG)
else:
    g = UsdGeom.Cube.Define(stage, ROOT + "/Cube")
    g.CreateSizeAttr(CUBE)
    z, yaw, mass = floor_z + CUBE / 2.0 + 0.001, ryaw, CUBE_MASS
    what = "cube %.0f mm" % (CUBE * 1000)
x = UsdGeom.Xformable(g)
x.AddTranslateOp().Set(Gf.Vec3d(wx, wy, z))
x.AddRotateZOp().Set(math.degrees(yaw))
UsdPhysics.CollisionAPI.Apply(g.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(g.GetPrim())
UsdPhysics.MassAPI.Apply(g.GetPrim()).CreateMassAttr(mass)
b = UsdShade.MaterialBindingAPI.Apply(g.GetPrim())
b.Bind(look)
b.Bind(phys, UsdShade.Tokens.weakerThanDescendants, "physics")

print("robot base_link at (%.3f, %.3f, %.3f), yaw %.0f deg" % (o[0], o[1], o[2], math.degrees(ryaw)))
print("%s: green %s at base_link (%.3f, %+.3f), world (%.3f, %.3f, %.3f)" % (ROOT, what, X_BASE, Y_BASE, wx, wy, z))
print("done - press Play; the arm must be at home (boot pose) before r6_sim.py")
