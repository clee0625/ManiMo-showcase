"""mk_r6h2.py (CJ 2026-11-25) - builds task_r6h2 and cam_r6h2.qsub on SCC. Runs on the login node (Python 3.6).

Creates only new things (stops if they exist) and changes nothing that is already there:
  users/<you>/camrl/task_r6h2      = task_r6h + home_reset.py v2 + landerpi_task-0.1.dist-info (copied from SY's task folder)
  users/<you>/camrl/cam_r6h2.qsub  = cam_r6h.qsub with the changes listed in its header
Run: python3 mk_r6h2.py   (home_reset_v2.py must sit beside this file)
"""
import hashlib
import os
import shutil
import sys

P = "/path/to/project"
W = P + "/users/<you>/camrl"
SRC, DST = W + "/task_r6h", W + "/task_r6h2"
DIST = "landerpi_task-0.1.dist-info"
SY_DIST = P + "/users/<teammate>/landerpi_task/" + DIST
QIN, QOUT = W + "/cam_r6h.qsub", W + "/cam_r6h2.qsub"
HERE = os.path.dirname(os.path.abspath(__file__))

HEADER = """# cam_r6h2.qsub (CJ 2026-11-25): second try of cam_r6h (job 8927949 stopped before training). Fine-tune SY's r6 so it also
# starts from the robot's HOME (boot) pose. task_r6h2 = task_r6h + home_reset.py v2 + landerpi_task-0.1.dist-info (the entry
# point that registers Isaac-Lift-LanderPi for train.py; job 8927949's training stopped because that folder was missing).
# Start: copy of users/<teammate>/lift_landerpi_r6/model_final.pt. Training line = SY's train_lp_lift_r6.qsub (LR 5.0e-5, 4096 envs,
# seed 7) with 300 iterations (r6: 150) and LP_HOME_P=0.5. Eval line = SY's train_lp_eval_lift_r6.qsub (512 envs x 900 steps).
# Order: 2 r6 on task_r6h2 with home off (must give 0.353 0.973 0.906) 3 r6 from home (baseline) 4 training
# 5 new model from straight-up 6 new model from home. Results: logs/<you>/cam_r6h2_summary.txt
# Nothing is written to users/<teammate> or logs/<teammate>.""".split("\n")

DISTCHECK = ('[ -f "$T/' + DIST + '/entry_points.txt" ] || { echo "missing ' + DIST
             + ' (task not registered for train.py) -> stop" | tee -a $S; exit 1; }')

EV3_CHECK = """if [ -z "${RES// /}" ]; then
  echo "eval 3 gave no numbers -> same eval again with CUDA_LAUNCH_BLOCKING=1 (exact error location)" | tee -a $S
  EVT=1800 ev 3b_r6_from_home_blocking $T $M0 LP_HOME_P=1 CUDA_LAUNCH_BLOCKING=1
  grep -n 'HOME\\|Error\\|^  File' $L/cam_r6h2_3b_r6_from_home_blocking_${JOB_ID}.txt | cut -c1-260 | tail -30 | tee -a $S
  echo "STOP: r6 from home did not run, no training" | tee -a $S; exit 0
fi""".split("\n")


def md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()[:8]


def one(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main():
    for p in (DST, QOUT):
        if os.path.exists(p):
            sys.exit("exists, stop: " + p)
    for p in (SRC, SY_DIST, QIN, HERE + "/home_reset_v2.py"):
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
    assert "task_r6h2" not in body and "cam_r6h2" not in body
    body = one(body, "#$ -N cam_r6h\n", "#$ -N cam_r6h2\n")
    body = one(body, "RUN=$W/r6h_${JOB_ID}", "RUN=$W/r6h2_${JOB_ID}")
    body = one(body, "timeout 600 ", "timeout ${EVT:-600} ")
    body = body.replace("cam_r6h_", "cam_r6h2_").replace("task_r6h", "task_r6h2")
    b = body.split("\n")

    def idx(prefix):
        k = [n for n, s in enumerate(b) if s.strip().startswith(prefix)]
        assert len(k) == 1, (prefix, k)
        return k[0]

    b.insert(idx('[ -f "$M0" ]') + 1, DISTCHECK)
    k = idx("ev 1_r6_unchanged")
    assert b[k + 1].strip() == 'R1="$RES"', b[k + 1]
    b[k:k + 2] = ['R1="0.353 0.973 0.906"   # evals 1 and 2 of job 8927949, and the eval in SY\'s own r6 log']
    del b[idx('[ "$R1" = "0.353 0.973 0.906" ]')]
    k = idx("ev 3_r6_from_home")
    assert b[k + 1].strip().startswith('grep -q "started at home (1.000)"'), b[k + 1]
    b[k + 1:k + 1] = EV3_CHECK
    text = "\n".join([lines[0]] + HEADER + b)
    assert text.count("ev 2_r6_patch_homeoff") == 1 and text.count("ev 5_new_straight_up") == 1 and text.count("ev 6_new_from_home") == 1

    # ---- task copy
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(HERE + "/home_reset_v2.py", DST + "/landerpi_reach/home_reset.py")
    shutil.copytree(SY_DIST, DST + "/" + DIST)
    with open(DST + "/" + DIST + "/entry_points.txt") as f:
        assert "landerpi = landerpi_reach" in f.read()
    with open(QOUT, "w") as f:
        f.write(text)

    for name in sorted(os.listdir(DST + "/landerpi_reach")):
        p = DST + "/landerpi_reach/" + name
        if os.path.isfile(p):
            old = SRC + "/landerpi_reach/" + name
            same = os.path.exists(old) and md5(old) == md5(p)
            print("  %-16s %s  %s" % (name, md5(p), "= task_r6h" if same else "CHANGED"))
    print("  dist-info:", sorted(os.listdir(DST + "/" + DIST)))
    print("built", DST, "and", QOUT, md5(QOUT))


if __name__ == "__main__":
    main()
