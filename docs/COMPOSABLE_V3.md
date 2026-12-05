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
