# EmbodiedForge

**Continuous physical workshop (experimental):** [Six-station navigation, docking and manipulation](docs/WORKSHOP.md). One floating-base simulation; integrated controller qualification is separate from the PRISM fixed-pelvis learning benchmark.


**PRISM learning workbench:** [Guide](docs/PRISM.md) — train from approved human recordings, including articulated fingers.


**Articulated hand upgrade:** [Real finger-contact grasping](docs/ARTICULATED_HANDS.md). The Autonomous Teacher and Contact Lab now use G1's three-finger hands, not adhesion pads. Old learned checkpoints are incompatible.


**Start here: [Autonomous teacher](docs/MENTOR.md)** — `python -m embodiedforge.mentor_ui`.


**Research experiment:** [Online physical adaptation](docs/FORCE_ADAPTATION.md) · `python -m embodiedforge.force_lab`


**New physical manipulation lab:** [Guide](docs/CONTACT_LAB.md) · `python -m embodiedforge.contact_lab`


**Newest: [Composable experiment studio (v3)](docs/COMPOSABLE_V3.md)** — launch with `python -m embodiedforge.studio`.

**Recommended: [v2 live adaptation research console](docs/ADAPTIVE_V2.md)**

```powershell
python -m embodiedforge.workstation
```

The remaining sections document the earlier v1 benchmark/dashboard. Use the v2 console for dynamic retargeting, physical pushing, live training previews and predictive-controller ablations.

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
git clone -b research/g1-height-benchmark https://github.com/aaflakiyan/EmbodiedForge.git
cd EmbodiedForge
python -m venv .venv
# activate the virtual environment for your OS
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
python -m pytest -q
python -m embodiedforge.benchmark --demos 40 --epochs 20 --trials 10
```

## Research laboratory GUI (recommended)

After installation, launch the complete desktop dashboard:

```powershell
python -m embodiedforge.dashboard
```

The dashboard launches the **official native MuJoCo passive viewer**, not a custom bitmap viewport. It uses the same model and data as the dashboard, with native orbit/zoom/pan and built-in visualisation menus. Open MuJoCo restores a closed viewer. On Windows, Arrange attempts to position the application's own native GLFW window on the left, RGB-D monitor below it and dashboard on the right; if the OS window cannot be identified, use Windows Snap (Win+Left / Win+Right). On other platforms, position native MuJoCo with the system window manager. Orbit, Front, Top and Torso buttons select native views. Camera monitor opens an independently resizable RGB-D companion window (shown on normal startup) showing the actual policy sensor frames; the native viewer itself shows one camera at a time. The Sensors tab retains telemetry and both images. Use mjpython on macOS, and the normal desktop GLFW backend.

The **Tasks** tab provides bimanual reach, editable multi-stage sequential reach, cluttered reaching, experimental physical block pushing, and a custom workbench. The custom editor places up to three rigid-body props (box, cylinder, obstacle), with validated XY positions, and supports 1–12 ordered bimanual waypoint pairs (relative dx, dy, dz), optional stop-on-prop-contact, and JSON save/load of a reproducible scene. It is a declarative task editor, not a general-purpose grasp/assembly planner. Advanced tasks use the classical controller; their task success is not established and existing reach checkpoints are not treated as manipulation policies. Physical prop scenes reset when changing geometry; reach/sequence can preserve the current robot pose. Switching controllers retains the applied height, seed and target geometry while resetting the pose. Manual episode limits prevent endless unsuccessful runs. The block-push task scores actual displacement and robot contact, not just marker error. The original training worker still uses the original G1 scene, not the interactive prop scene. Evaluate policies with no checkpoint to measure the classical expert first.

For larger text:

```powershell
python -m embodiedforge.dashboard --ui-scale 1.15
```

No training needed for classical control. Windows Python from python.org includes Tkinter; on Linux install Tk support for your Python distribution. Use a desktop OpenGL backend (unset MUJOCO_GL if you set osmesa earlier).

- **Simulation:** separate live MuJoCo viewport, actual RGB and depth images in Sensors, controller selection, table height and target position sliders, apply geometry, pause/run/single-step, matched-seed reset, camera angle, playback rate, and live q/dq/action and tracking-error plots. Geometry sliders take effect when Apply geometry is clicked; this pauses the simulation so intersections can be inspected. Reset returns to seeded target positions.
- **Training:** choose MLP behaviour cloning, compact ACT-style CVAE, or compact conditional DDPM diffusion policy. All selected models train on the same classical-expert dataset. Configure demonstrations, epochs, learning rate, batch size, seed, episode horizon, train/test heights and evaluation trials. Successful-only filtering is optional. Incomplete demonstrations are clearly reported. A separate worker process streams progress, training losses and checkpoints back to the GUI.
- **Results:** evaluate loaded policies without retraining or evaluate after training. Classical and hybrid (when its selected base is available) are included using identical observations, action limits and paired test seeds. Results show actual success, mean maximum hand error and contact counts.
- **Logs:** worker command, progress, warnings and failure details. Stop job terminates the local worker. Completed checkpoints load automatically. Load model supports earlier ACT checkpoints too.

Each worker job writes a unique directory under runs/lab/ with configuration, expert outcomes, dataset, model weights, loss curves and optional evaluation CSV/JSON. Train and test seeds are disjoint; height lists can overlap to establish in-distribution baselines. Training loss scales differ across objectives. All policies are lightweight research implementations using shared 47-D camera-derived/proprioceptive features, not original full image-based ACT/Diffusion Policy or pretrained VLAs. The hybrid selects between learned, classical and blended actions; it is not separately trained. Simulation speed is best effort; rendering may limit wall-clock rate.

Example CLI equivalent:

```bash
python -m embodiedforge.lab --out runs/example --methods bc act diffusion --demos 40 --epochs 20 --steps 120 --train-heights .80 --test-heights .70 .80 .90 --trials 5 --evaluate
```

## Interactive desktop simulation (no training required)

On Windows PowerShell, after installing dependencies and fetching assets:

```powershell
python -m embodiedforge.interactive
```

The simulation window opens directly and stays open until you close it, including after success or table contact. Focus the viewer window for keyboard controls:

| Key | Action |
|---|---|
| 1 | Classical controller |
| 2 | ACT (requires checkpoint) |
| 3 | Hybrid (requires checkpoint) |
| [ / ] | Lower / raise desk 5 cm, pause to inspect |
| P | Pause or resume |
| R | Reset at current height |
| V | Toggle overhead camera / free overview |

Switching controller resets to the same seed and current height. Height changes preserve the current pose and pause; resume to test adaptation, or reset if the desk intersects the robot. Terminal displays live joint states, tracking validity, errors and hybrid choice. The camera view is not a separate RGB-D dashboard.

To start with a different height or a saved learned policy:

```bash
python -m embodiedforge.interactive --height .85 --method hybrid --checkpoint runs/g1/act.pt
```

If you have already run a benchmark, the default checkpoint is loaded automatically. Otherwise the classical controller works without training. On macOS use mjpython for the interactive command. Use the default desktop GLFW backend (unset MUJOCO_GL if previously set to osmesa). The legacy benchmark --view option now also launches the persistent interactive viewer, but only after benchmarking. On headless systems omit --view and do not launch interactive mode.

Output: runs/g1/trials.csv, summary.json, expert_trials.json, expert_data.npz, act.pt and camera_example.npz (RGB, depth, q, dq). Inference timing excludes sensor rendering and controller execution. Training and test seeds are disjoint. The default benchmark is exploratory, not adequately powered for a definitive comparison.

## Validation and limitations

Earlier G1 physics and integration smoke tests passed in GitHub Actions, but the short 12-step smoke rollouts did not achieve success. The initial dashboard and expanded learning methods passed the Linux virtual-display and worker smoke tests. The earlier dual-window UI passed its virtual-display smoke test. The native viewer and task catalogue now have additional integration checks; Windows/macOS appearance and task success still require qualification. GitHub Actions installs pinned MuJoCo, retrieves assets, checks camera geometry and runs a tiny integration benchmark. Smoke-test success rates are not research results. The initial local authoring environment could not resolve PyPI or GitHub download hosts. Do not interpret unrun code, smoke-test results or the earlier planar-arm experiment as evidence of humanoid generalisation.

Next: establish successful expert rollouts, refine contact metrics, run multi-seed learning curves, add realistic objects and hands, then introduce contact-aware adaptive control and predictive reasoning.
