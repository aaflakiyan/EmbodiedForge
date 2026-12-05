# EmbodiedForge

Research on geometry-aware, proprioceptively grounded robot intelligence.

## Experiment 01: Unitree G1 spatial generalisation

The initial physical simulation uses the **actual Unitree G1 29-DOF model** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1), pinned at commit 526cc497b73413ecd990200b926be9357c6e6b26. Its original licence is retrieved with the assets. We keep the pelvis fixed to isolate manipulation from locomotion/balance; the arms have seven joints each, and the other joints hold their standing setpoints. No hardware commands are sent.

Two coloured markers above an adjustable tabletop define a bimanual reaching task. A real simulated RGB-D camera supplies marker positions, combined with live joint positions, velocities and forward kinematics. The policies do not read simulator target positions; ground truth is used for scoring only. This is a controlled fiducial-based reaching benchmark, not object grasping or assembly.

| Method | Definition |
|---|---|
| Classical | Damped least-squares Jacobian control |
| ACT | Compact ACT-style transformer CVAE, trained on expert action chunks; feature input rather than raw image backbone, prior mean at inference, first action of chunk executed |
| Hybrid | Same trained ACT plus body-model candidate scoring across learned, blended and analytical actions; reports selection frequencies |

All methods receive the same sensor information, action limits, physics timestep, control rate, paired evaluation seeds, contact checks and success tolerance. ACT learns from synthetic classical expert rollouts at 0.80 m; this is not human teleoperation. Hybrid reuses the same weights. No world model, RL, language model, grasping or free-standing balance has been implemented yet.

## Install and run

Python 3.11 recommended. On Linux headless, install OSMesa (Ubuntu: sudo apt-get install libosmesa6 libgl1), then set MUJOCO_GL=osmesa. For desktop use the default GLFW backend instead. Windows PowerShell uses the standard virtual environment activation command.

```bash
git clone https://github.com/aaflakiyan/EmbodiedForge.git
cd EmbodiedForge
python -m venv .venv
# activate the virtual environment for your OS
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
python -m pytest -q
python -m embodiedforge.benchmark --demos 40 --epochs 20 --trials 10
```

For a quick desktop viewer after activation (on macOS use mjpython instead of python for the viewer):
```bash
python -m embodiedforge.benchmark --demos 2 --epochs 1 --trials 1 --steps 80 --heights .80 --view classical --view-height .85
```

Change table height with --view-height or the benchmark height list; the environment also exposes set_height(height). The viewer prints live joint positions, velocities and errors to the terminal during the rollout. On headless systems omit --view.

Output: runs/g1/trials.csv, summary.json, expert_trials.json, expert_data.npz, act.pt and camera_example.npz (RGB, depth, q, dq). Inference timing excludes sensor rendering and controller execution. Training and test seeds are disjoint. The default benchmark is exploratory, not adequately powered for a definitive comparison.

## Validation and limitations

The G1 integration is experimental and pending actual MuJoCo execution. GitHub Actions installs pinned MuJoCo, retrieves assets, checks camera geometry and runs a tiny integration benchmark. Smoke-test success rates are not research results. The initial local authoring environment could not resolve PyPI or GitHub download hosts. Do not interpret unrun code, smoke-test results or the earlier planar-arm experiment as evidence of humanoid generalisation.

Next: establish successful expert rollouts, refine contact metrics, run multi-seed learning curves, add realistic objects and hands, then introduce contact-aware adaptive control and predictive reasoning.
