# patch_r6e.py (CJ 2026-11-25): task_r6h -> task_r6e = + LP_EGG (egg-like objects). Runs with the login node's python 3.6.
#   LP_EGG=1        the object variants become LYING CAPSULES (axis horizontal, rounded ends, random heading) of LP_EGG_SIZES plus
#                   LP_EGG_CUBES (default 3) cubes of LP_OBJ_SIZE. A lying capsule is handled as the existing "lying cylinder" class (kind 5):
#                   width = height = diameter, length = full length; the observation and the rewards for lying objects apply unchanged.
#   LP_EGG_SIZES    diameter x length in mm, default 40x54,42x56,43x57,44x58,45x60 (ASSUMED range for a US "large" egg; CJ to measure).
#                   The sim jaws open 49 mm (jaw_gap in lift_mdp.py), so 45 mm leaves 2 mm per side.
# Unset = task_r6h. Needs LP_SHAPES=1 LP_DESC=1 LP_LYING=1 as in r6's training line.
import sys, hashlib
d = sys.argv[1]


def load(name, md5):
    p = d + "/landerpi_reach/" + name
    raw = open(p, "rb").read()
    got = hashlib.md5(raw).hexdigest()
    assert got == md5, (p, got, "expected " + md5)
    assert b"\r" not in raw
    return p, raw.decode("utf-8").split("\n")


def save(p, lines):
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print(p, hashlib.md5(open(p, "rb").read()).hexdigest())


def one(lines, key):
    idx = [i for i, ln in enumerate(lines) if key in ln]
    assert len(idx) == 1, (key, idx)
    return idx[0]


def indent(ln):
    return ln[: len(ln) - len(ln.lstrip())]


# ---------------- cfg_lift.py (task_r6h version)
p, L = load("cfg_lift.py", "881149720e55430fd562d01f1b72981d")
i = one(L, 'ONLYCUBE = os.environ.get("LP_ONLYCUBE"')
assert indent(L[i]) == ""
L[i + 1:i + 1] = [
    'EGG = os.environ.get("LP_EGG", "0") == "1"   # v2.6e (CJ 2026-11-25): egg-like objects = lying capsules of LP_EGG_SIZES + LP_EGG_CUBES cubes (patch_r6e.py)',
    'EGG_SIZES = [tuple(float(v) / 1000.0 for v in s.split("x")) for s in os.environ.get("LP_EGG_SIZES", "40x54,42x56,43x57,44x58,45x60").split(",")]   # (diameter, length) m',
    'EGG_CUBES = int(os.environ.get("LP_EGG_CUBES", "3"))',
    'assert all(len(s) == 2 and 0.02 <= s[0] <= 0.047 and s[0] < s[1] <= 0.08 for s in EGG_SIZES) and 0 <= EGG_CUBES <= 3, (EGG_SIZES, EGG_CUBES)',
]
i = one(L, 'print(f"[ONLYCUBE] {len(variants)} cube variants')
j = [k for k in range(i - 4, i) if L[k].strip() == "if ONLYCUBE:"]
assert len(j) == 1, j
ind = indent(L[j[0]])
assert ind and set(ind) == {" "} and indent(L[i]) == ind + "    ", (repr(ind), repr(indent(L[i])))
L[i + 1:i + 1] = [
    ind + "if EGG:   # v2.6e: lying capsules (axis X, rotated about Z by the reset yaw) + cubes; replaces the list above",
    ind + '    variants = [sim_utils.CapsuleCfg(radius=dm / 2.0, height=ln - dm, axis="X", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.9, 0.8)), **_phys())',
    ind + "                for dm, ln in EGG_SIZES]",
    ind + "    variants += [sim_utils.CuboidCfg(size=(OBJ_SIZE, OBJ_SIZE, OBJ_SIZE), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c), **_phys())",
    ind + "                 for c in ((0.9, 0.1, 0.1), (0.1, 0.7, 0.2), (0.4, 0.75, 0.95))[:EGG_CUBES]]",
    ind + '    print(f"[EGG] {len(EGG_SIZES)} lying capsules (diameter x length mm) {[(round(a * 1000), round(b * 1000)) for a, b in EGG_SIZES]} + {EGG_CUBES} cubes of {OBJ_SIZE * 1000:.0f} mm", flush=True)',
]
save(p, L)

# ---------------- lift_mdp.py (SY's r6 version)
p, L = load("lift_mdp.py", "d0feef659becb0a0328a8449cb2d92c2")
i = one(L, "elif isinstance(shape, (sim_utils.CapsuleCfg,")
old = L[i + 1]
assert old.strip() == "k, w, h = 3, 2.0 * shape.radius, shape.height + 2.0 * shape.radius", repr(old)
ind = indent(old)
assert ind == indent(L[i]) + "    "
L[i + 1:i + 2] = [
    ind + 'if str(getattr(shape, "axis", "Z")).upper() != "Z":',
    ind + "    k, w, h, ln = 5, 2.0 * shape.radius, 2.0 * shape.radius, shape.height + 2.0 * shape.radius   # v2.6e: LYING capsule (egg-like) = lying-cylinder class",
    ind + "else:",
    ind + "    " + old.strip(),
]
save(p, L)
