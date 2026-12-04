# Grip it, don't break it — ManiMo

EC601 project, Boston University · Cheongjae Lee · Seunghyun Sun

We teach a rescue robot (Hiwonder LanderPi: 5-joint arm, 2-finger gripper) to grasp objects it has never seen, from scratch:
deep reinforcement learning in simulation (Isaac Lab, 4,096 robots per job on the BU Shared Computing Cluster), then the real robot.

**Project page:** https://clee0625.github.io/ManiMo-showcase/

**Videos:** [the very first Isaac Sim test](https://www.youtube.com/watch?v=GNd_WP0xiPE) · [bad results](https://www.youtube.com/watch?v=3i7WgWg2fgU) · [fair results](https://www.youtube.com/watch?v=QJ6MgV2CbgA) · [demo on the real robot](https://www.youtube.com/watch?v=IlbDO6FGQC0)

## Results (simulation)

| | |
|---|---|
| Lift the cube | ~97% |
| Grasp, return, still holding | ~90% |

Arm-up start model, simulation, 2,048 robots × 900 steps. Retrained to start from the robot's folded home pose: about 85%
(re-tested on 2,048 simulated robots).

## How it learns

- **Policy:** small neural network, 35 inputs → 64 → 64 → 6 outputs, 6,854 weights, trained with PPO.
- **Inputs:** joint angles and speeds, gripper, object position / size / shape, fingertip position.
- **Outputs, 30 times a second:** 5 arm joints and open / close, run on the robot's Raspberry Pi 5.
- **Training in stages**, each starting from the last model: reach → lift → more shapes → no cheating → home pose (then egg shapes).
  Each stage is tested; we keep the best, not the last.

## Repository

| Folder | What |
|---|---|
| `robot/` | Real-robot runtime: `r6_run.py` (runs the policy, shadow mode by default), `j1rule_real.py` (stability guard), `policy_node.py` (observation / action layout), `servo_check.py`, camera object estimate (`estimate.py`, `estimate_once.py`) |
| `sim/` | Isaac Sim tests: `r6_sim.py` (the robot runtime in simulation: camera search, then one continuous grasp), `make_egg_scene.py` + `egg_profile.csv` (a measured egg, as a capsule or an egg-shaped mesh), `ros2_bridge/` (sim-side ROS 2 nodes) |
| `training/` | Isaac Lab training: `landerpi_task/` (the LanderPi lift task: environment, rewards, `j1rule.py` guard simulated in training), SCC job scripts and patches (`scc_jobs/`), torch-free checkpoint → ONNX export (`tools/`) |
| `models/egg_r6e3_round5/` | Trained egg + cube policy (ONNX) |

## Not included

- **The LanderPi robot model** (URDF, meshes, Isaac Sim scene): it comes from Hiwonder and is not ours to publish.
  The scripts read it from `LANDERPI_USD` (Isaac Sim scene) and `LANDERPI_URDF`.
- Training logs and checkpoints other than the model above.
- The SCC job scripts and the training task's robot path (`training/landerpi_task/landerpi_reach/cfg.py`, `USD`) use placeholder paths (`/path/to/project`, `users/<you>`).
- `training/landerpi_task/` is the task's latest version (late November). The egg model was trained on Nov 25 with an earlier
  copy of it plus the patches in `training/scc_jobs/` (`patch_r6e.py` egg-shaped objects, `home_reset_v2.py` home-pose starts).

## Thanks

BU Shared Computing Cluster · RASTIC Arena

## How to cite

If this project helps your work, please cite it:

> Cheongjae Lee and Seunghyun Sun. *Grip it, don't break it: ManiMo.* EC601 project, Boston University, 2026.
> https://github.com/clee0625/ManiMo-showcase

## License

MIT (see [LICENSE](LICENSE)): use, change and share freely; keep the copyright notice and license text with copies of the code.
The Hiwonder LanderPi robot model is not part of this repository and is not covered by this license.
