"""mk_r6e3.py (CJ 2026-11-25) - builds task_r6e3 and cam_r6e3.qsub on SCC (egg job in rounds). Login node, Python 3.6.

Creates only new things (stops if they exist) and changes nothing that is already there:
  users/<you>/camrl/task_r6e3      = task_r6e + home_reset.py v2 + landerpi_task-0.1.dist-info (both from task_r6h2)
  users/<you>/camrl/cam_r6e3.qsub  = cam_r6e.qsub up to its training part, then training in ROUNDS of 150 iterations
Run: python3 mk_r6e3.py START_MODEL "LIFT_OK LIFTED_ONCE ZERO_DROPS_LIFTED"
  START_MODEL = full path of the start model; the three numbers = that model's cube eval from home (the reference for eval 1)

Why rounds: in job 8928177 the stock Reach curriculum raised the action_rate / joint_vel weights to LP_AR_W / LP_JV_W (-3.0 / -0.3)
after 4500 env steps = iteration 188, and the reward fell from about +50 to -200. Each new run starts that counter at 0, so runs of
150 iterations (as SY's r6 run) stay before the switch. mk_r6e2.py (one run of 1000 iterations) was never run.
"""
import hashlib
import os
import shutil
import sys

P = "/path/to/project"
W = P + "/users/<you>/camrl"
SRC, DST, H2 = W + "/task_r6e", W + "/task_r6e3", W + "/task_r6h2"
DIST = "landerpi_task-0.1.dist-info"
QIN, QOUT = W + "/cam_r6e.qsub", W + "/cam_r6e3.qsub"

HEADER = """# cam_r6e3.qsub (CJ 2026-11-25): fine-tune a home-start model on EGG-LIKE objects, in ROUNDS of 150 iterations.
# Start model: START
# Code: users/<you>/camrl/task_r6e3 = task_r6e + home_reset.py v2 + landerpi_task-0.1.dist-info. LP_EGG (patch_r6e.py): lying
# capsules 40x54 .. 45x60 mm (diameter x length, ASSUMED range for a US large egg) + 3 cubes of 30 mm, so the cube skill is kept.
# Capsules are handled as the existing lying-cylinder class.
# Training line = r6's (SY's train_lp_lift_r6.qsub) + LP_HOME_P=0.5 LP_EGG=1 LP_SPAWNZ=-0.002 (a 45 mm capsule rests 22.5 mm up;
# r6's -0.008 would start it 5 mm inside the floor) LP_LR=1.0e-4, 4096 envs, seed 7.
# Rounds: every round is a new run of 150 iterations from the last round's model. The stock Reach curriculum raises the
# action_rate / joint_vel weights to LP_AR_W / LP_JV_W after 4500 env steps (iteration 188); in job 8928177 that switch dropped the
# reward from about +50 to -200. A 150-iteration run ends before it (as SY's r6 run did).
# Order: 1 start model, patched code, egg off, from home (compared with REF)  2 start model on eggs (baseline)
#        then per round: training, eggs from home, cubes from home. The round with the best "zero drops + lifted" on eggs from
#        home becomes model_final.pt, and is evaluated from straight-up on eggs and on cubes.
# Results: logs/<you>/cam_r6e3_summary.txt. Nothing is written to users/<teammate> or logs/<teammate>."""

DISTCHECK = ('[ -f "$T/' + DIST + '/entry_points.txt" ] || { echo "missing ' + DIST
             + ' (task not registered for train.py) -> stop" | tee -a $S; exit 1; }')

# eval 1 (egg code present but off) against the start model's own from-home eval: stop if no numbers or off by > 0.05
CHECK1 = """[ -n "${RES// /}" ] || { echo "STOP: eval 1 gave no numbers" | tee -a $S; exit 0; }
awk -v a="${RES##* }" -v b="${R6##* }" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 0.05) }' || { echo "STOP: task_r6e3 with egg off ($RES) differs from the start model's from-home eval ($R6) by more than 0.05" | tee -a $S; exit 0; }
[ "$RES" = "$R6" ] && echo "  = the start model's from-home eval" | tee -a $S || echo "  NOTE: not identical to the start model's from-home eval ($R6), within 0.05" | tee -a $S""".split("\n")

TRAIN = """# ---- training in rounds. Each round is a new run, so the Reach curriculum counter starts at 0 and never reaches its switch.
TL=$L/cam_r6e3_train_${JOB_ID}.txt
M=$M1
BEST=""
BESTV=-1
for r in $(seq 1 $ROUNDS); do
  MARK=$RUN/.mark_$r
  touch "$MARK"
  sleep 2
  echo "round $r/$ROUNDS: $ITERS it from $M, eggs + 3 cubes, LP_HOME_P=0.5, LR 1.0e-4, 4096 envs, seed 7 ($(date))" | tee -a $S
  env -u DISPLAY timeout 1800 "$PROJ/scripts/isaaclab_run.sh" env PYTHONPATH="$T" $TR LP_HOME_P=0.5 $EGGS LP_LR=1.0e-4 \\
    ./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl \\
    --task Isaac-Lift-LanderPi --checkpoint "$M" --num_envs 4096 --max_iterations $ITERS --seed 7 --device cuda:0 >> "$TL" 2>&1
  echo "  training exit code: $? | last mean reward $(grep 'Mean reward' "$TL" | tail -1 | grep -oE '[-0-9.]+$') | curriculum action_rate $(grep 'Curriculum/action_rate' "$TL" | tail -1 | grep -oE '[-0-9.]+$') ($(date))" | tee -a $S
  NEWRUN=$(find "$L/rsl_rl/lift_landerpi" -mindepth 1 -maxdepth 1 -type d -newer "$MARK" 2>/dev/null | sort | tail -1)
  LAST=$(ls -v "$NEWRUN"/model_*.pt 2>/dev/null | tail -1)
  echo "  run folder: $NEWRUN | highest checkpoint: $LAST" | tee -a $S
  [ -n "$LAST" ] || { echo "STOP: round $r gave no checkpoint" | tee -a $S; break; }
  cp -p "$LAST" "$RUN/model_r${r}.pt"
  M=$RUN/model_r${r}.pt
  ev r${r}_eggs_home $M LP_HOME_P=1 $EGGS LP_EGG_CUBES=0
  V=${RES##* }
  ev r${r}_cubes_home $M LP_HOME_P=1
  if [ -n "$V" ] && awk -v a="$V" -v b="$BESTV" 'BEGIN { exit !(a >= b) }'; then BEST=$M; BESTV=$V; fi
done
[ -n "$BEST" ] || { echo "STOP: no round gave an evaluated model" | tee -a $S; exit 0; }
cp -p "$BEST" "$RUN/model_final.pt"
echo "best round on eggs from home (zero drops + lifted $BESTV): $BEST -> $RUN/model_final.pt" | tee -a $S
ev best_eggs_straight_up $RUN/model_final.pt $EGGS LP_EGG_CUBES=0
ev best_cubes_straight_up $RUN/model_final.pt
echo "model: $RUN/model_final.pt | done $(date)" | tee -a $S
"""


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def one(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    start, ref = sys.argv[1], sys.argv[2]
    assert os.path.isfile(start), start
    assert len(ref.split()) == 3 and all(0.0 <= float(v) <= 1.0 for v in ref.split()), ref
    for p in (DST, QOUT):
        if os.path.exists(p):
            sys.exit("exists, stop: " + p)
    for p in (SRC, QIN, H2 + "/landerpi_reach/home_reset.py", H2 + "/" + DIST + "/entry_points.txt"):
        if not os.path.exists(p):
            sys.exit("missing, stop: " + p)

    # ---- job script (built in memory first, so a failed check leaves nothing behind)
    with open(QIN) as f:
        lines = f.read().split("\n")
    assert lines[0].startswith("#!"), lines[0]
    i = 1
    while not lines[i].startswith("#$"):
        i += 1
    body = "\n".join(lines[i:])
    assert "task_r6e3" not in body and "cam_r6e3" not in body
    body = one(body, "#$ -N cam_r6e\n", "#$ -N cam_r6e3\n")
    body = one(body, "#$ -l h_rt=07:00:00\n", "#$ -l h_rt=03:00:00\n")
    body = one(body, "RUN=$W/r6e_${JOB_ID}", "RUN=$W/r6e3_${JOB_ID}")
    body = one(body, "ITERS=1000\n", "ITERS=150\nROUNDS=8\n")
    body = body.replace("cam_r6e_", "cam_r6e3_").replace("task_r6e", "task_r6e3")
    b = body.split("\n")

    def idx(prefix):
        k = [n for n, s in enumerate(b) if s.strip().startswith(prefix)]
        assert len(k) == 1, (prefix, k)
        return k[0]

    del b[idx("PREV=")]
    b[idx("M1=")] = "M1=" + start
    b[idx('R6="$(grep')] = 'R6="' + ref + '"   # the start model on cubes from home (job 8928177 / 8928369)'
    b.insert(idx('[ -f "$M1" ]') + 1, DISTCHECK)
    k = idx('[ -n "${RES// /}" ] && [ "$RES" = "$R6" ]')
    b[k:k + 1] = CHECK1
    b = b[:idx("# ---- training")]
    text = "\n".join([lines[0]] + HEADER.replace("START", start).replace("REF", ref).split("\n") + b) + "\n" + TRAIN
    assert "PREV" not in text and "ITERS=1000" not in text
    for tag in ("ev 1_start_patch_eggoff_home", "ev 2_start_eggs_home", "ev r${r}_eggs_home", "ev r${r}_cubes_home", "ev best_eggs_straight_up"):
        assert text.count(tag) == 1, tag

    # ---- task copy
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(H2 + "/landerpi_reach/home_reset.py", DST + "/landerpi_reach/home_reset.py")
    shutil.copytree(H2 + "/" + DIST, DST + "/" + DIST)
    with open(QOUT, "w") as f:
        f.write(text)

    for name in sorted(os.listdir(DST + "/landerpi_reach")):
        p = DST + "/landerpi_reach/" + name
        if os.path.isfile(p):
            old = SRC + "/landerpi_reach/" + name
            same = os.path.exists(old) and md5(old) == md5(p)
            print("  %-16s %s  %s" % (name, md5(p), "= task_r6e" if same else "CHANGED"))
    print("  dist-info:", sorted(os.listdir(DST + "/" + DIST)))
    print("built", DST, "and", QOUT, md5(QOUT))


if __name__ == "__main__":
    main()
