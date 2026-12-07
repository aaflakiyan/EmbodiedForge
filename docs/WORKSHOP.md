# Continuous physical workshop (experimental)

```powershell
git switch research/g1-height-benchmark
git pull
python scripts/fetch_assets.py
pip install onnxruntime==1.20.1
python scripts/fetch_walk_policy.py
python -m embodiedforge.workshop_ui
```

Choose any of the six tasks. The robot releases/stows its hands if working, retreats to the clear central passage, walks along it, turns towards the selected table and docks. The same floating-base MuJoCo model and data are used for physical arm and finger manipulation; there is no subprocess handoff, object repositioning or base teleport during station switching. A reset is an explicit user action. Tables are irregularly staggered in a deterministic layout with neutral surfaces and dark legs, without raised headers. Overview and follow camera views are available.

The published pinned Unitree RL Lab velocity policy runs at 50 Hz. During manipulation the lower body continues receiving stance commands and active arm joints receive bounded analytical task commands. The action gate checks opposing finger forces, supported placement, lift, physical mechanism travel and table collision. These are experimental controllers, not a certified whole-body loco-manipulation policy. Failure, timeout and falls remain visible. Manual jog/open/close can assist the current physical task, but are not connected to the PRISM recorder/trainer. PRISM's established fixed-pelvis benchmark remains separate research code; no new simulator is launched by the workshop.

The previous straight-aisle model passed six continuous transfers, including a return, but did not turn to face a workbench. The new qualification checks actual dock position and heading, then separately requires real task success and a subsequent transfer. A passing navigation test is not evidence of successful grasping.

```powershell
python -m embodiedforge.workshop_test --out runs/workshop-route.json --route pick_right dual_pick tray button drawer pick_left
python -m embodiedforge.workshop_test --out runs/workshop-work.json --route button drawer --work
```

The scene uses known station and object locations (privileged simulator geometry), not visual SLAM or language planning. Policy assets come from Unitree RL Lab pinned revision 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3, checked against upstream blob hashes.

Turning uses an experimental yaw command bound of 0.45 rad/s, beyond the upstream deployment configuration of ±0.2. Actual orientation, fall state and docking remain measured, and the wider command range is not yet qualified.

## Teaching in the workshop
Select a task and wait for docking. The camera automatically focuses on the current robot. Teach yourself runs three same-station practice attempts with clearance/approach variants. Take control opens a separate controller panel (not a second simulation), including adjustable Cartesian steps, wrist rotations, joint/finger jogging, open/close, stop and escape. Finish and review to approve only completed, contact-free phases. Recorded, nearest-neighbour retrieval and ridge behaviour cloning use 28 actual action channels and privileged state. Compare runs the four methods from the same recorded start; untrained phases fall back to analytical control and action sources are logged. Explicit practice/replay resets the saved integration state in the current scene; task switches never do. These are workshop-specific methods, not all eleven PRISM methods, and there is no cross-session model reload yet. Raw attempts and approvals are stored under runs/workshop. Navigation uses a per-waypoint deadline and simulation speed selector; work withdrawal raises the hands before stowing. The larger yaw command remains experimental. Full grasp and learning success remain subject to qualification.

## Complete docked Teacher (default launch)
The default `python -m embodiedforge.workshop_ui` now uses the original Autonomous Teacher GUI and PRISM/Policy Replay windows, sharing the SAME MuJoCo model and data as navigation. Select a station or enter a task and press Teach yourself. After measured docking, a simulated pelvis-to-mocap weld is enabled at the measured pose, and the walking policy stops while the original manipulation controllers run. This is explicit stationary support, not unsupported whole-body control. The original full experiment budget, competency, human controller, review, learned world/action model, RGB-D, and PRISM methods are retained. PRISM and policy replay open control panels, not another simulation. Closing them requires a new Teacher session to avoid resuming stale state. Ordinary navigation stows arms and releases support before locomotion; explicit experiments reset the current docked state. The separate floating-base research variant remains available with `--legacy-floating`. Supported docking does not by itself prove task success or generalisation.

The default supported integration test passed on `6efdd02`: actual right station docking, original Teacher action recording and review, all ten non-replay PRISM methods, support drift below 25 mm, and a subsequent transfer to dual-pick using the same model/data. The expanded route and GUI interaction checks are separate. The legacy unsupported manipulation test remains a strict failure gate; do not interpret it as a failure of the supported controller or interpret supported tests as full task success. Saved sessions may be opened at the corresponding docked station; isolated snapshots are rejected if the docking frame differs.

## Performance
The docked Teacher/PRISM state-based controllers no longer render RGB-D on every physics interval. Opening the camera requests actual live images (the dashboard refreshes the camera at most around 10 Hz; the camera selector and manual refresh remain available). The original single-table observation contract is unchanged. Competency rows are rebuilt only when their values change. No integration steps, prediction horizons or physical success criteria are reduced. `python -m embodiedforge.workshop_speed --out runs/workshop-speed.json` measures real pose/predictive controller latency with and without per-step rendering on the same dock, and checks that physics trajectories agree. Timing varies with hardware and renderer. Navigation simulation speed remains adjustable independently.
