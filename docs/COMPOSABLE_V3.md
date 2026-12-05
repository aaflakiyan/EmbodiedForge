# EmbodiedForge Studio (composable-v3)

```powershell
git pull origin research/g1-height-benchmark
python -m embodiedforge.studio
```

Use the existing Python environment. Native MuJoCo and console share state; RGB-D opens on demand. Arrange or use OS window snapping. The legacy dashboard and v2 workstation remain available.

## Workflow

- Live: select a task, Load/reset, select a controller, Run. Switch LIVE retains arm state and simulation time. Controller changes take effect at the next control step; missing weights pause.
- Tasks: copy a preset into the JSON editor, append reach/push stages, edit independent left/right targets or block destinations, validate and select. Save/load declarative task JSON. Consecutive pushes keep the same block. A new live plan can spawn a block if absent.
- Combine: select DLS, pose-aware control, BC, ACT and/or diffusion. Use direct (one source), mean blend, or physics-predictive ranking (1–4 intervals) with optional table-contact rejection. Apply the combination; it becomes a selectable controller.
- Live interventions: a table request advances by up to 2 mm per control step and waits if the proposed geometry intersects the robot. Target offsets or push destination can change without reset. These are simulation interventions, not a physical table actuator or guaranteed recovery.
- Train/test: choose training tasks, test tasks, controller combinations and learned methods independently. Train from the shared expert dataset or evaluate existing models. Unavailable learned policies are omitted with a log warning. Watch actual worker rollouts in native MuJoCo; loss curves are numerical optimisation.
- Evidence: full-task success, stages completed, contact and predicted-stop counts; HTML report and raw per-step traces. Results use matched conditions. Success requires all stages, not just reaching a marker.

## Research contribution to investigate

Separate task specification, action generation and candidate arbitration. Compare DLS, orientation-aware classical, predictive-only, learned and hybrid on identical tasks. The learned contribution must be measured against predictive-only, not assumed. Physics prediction uses simulator state including the object (oracle assumption). No formal safety proof. The 3-step candidate prediction includes braking; if all candidates are predicted to collide, execution stops and the trial is a failure. Fixed pelvis, spherical wrist attachments; no grasping, balance or semantic planning. Plans contain at most 12 explicit reach/push primitives. A second push stage commands a different destination, not a verified general sorting capability.

v2 qualification exposed collisions during table raises and physical pushing, and ACT/hybrid failure with two demonstrations. v3 introduces gradual table changes, wrist-axis control for pushing, a higher approach phase, selectable lookahead and explicit stops. Do not claim improvements until v3 results support them. The experiment matrix applies reproducible bounded coordinate jitter (default ±8 mm), saving the resulting plan for each trial. Set jitter to zero for exact geometry. Broader dynamics randomisation and multi-seed statistics remain future research work.

CLI:
```bash
python -m embodiedforge.matrix_run --spec examples/suite-qualification.json --out runs/my-matrix
```

## Guided teaching, recovery and camera inspection

Use Quick start, right-click a labelled button, or focus it and press F1 for help. The Teleop tab offers bounded Cartesian jogging: select an arm, choose a 0.5–3 cm increment, press a direction button. W/S move world X, A/D world Y, R/F world Z while the tab has keyboard focus. Each command has a finite step budget, DLS and a short-horizon table-contact check. This is position jogging, not full 6-DOF haptic teleoperation. Start recording captures task observations and the applied joint increments; Save recording exports NPZ with metadata. These files are not automatically added to a training dataset. Record complete episodes starting from reset; do not use unsuccessful traces as successful expert demos.

Explore / recover is explicit assisted execution. It keeps the goal, pose and clock, and tries up to three alternate approach profiles or a retreat/re-approach. Auto recovery detects stalled progress over 30 steps. It uses pose-aware predictive feedback, not online network optimisation or a learned exploration policy. Actual collision, fallen object, missing vision or exhausted attempts stop execution. Standard matrix controllers do not silently use this assistance.

RGB-D opens an independent camera monitor: overhead policy sensor, torso and both wrist-mounted diagnostic cameras, and an external front view. AR guidance projects actual kinematic tips, current commanded subgoals, and the camera-estimated block-to-goal direction. It is an operator display, not an obstacle-free trajectory or a policy input. During worker preview only raw camera feedback is displayed.

Table-motion changes are now applied before v3 prediction, and pushing re-enters a high approach while the table is moving. This changes the experimental protocol behaviour; rerun both baseline and assisted experiments before drawing comparisons. Checkpoints retain the same observation/action format, but new training is recommended.
