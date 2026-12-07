# EmbodiedForge v2: live adaptation experiment

## Start here

```powershell
git pull origin research/g1-height-benchmark
python -m embodiedforge.workstation
```

This opens the official native MuJoCo window and a focused research console. The simulation occupies most of the screen; the RGB-D monitor is optional, not automatically stacked beneath it. On Windows Arrange attempts to place the native viewer left and console right. Use Windows Snap if it fails. Both windows can be maximised independently. `--ui-scale 1.15` increases text, not physical simulation resolution. macOS uses `mjpython`.

### First five minutes

1. Select Reach both targets and Classical. Click Load task (reset), then Run.
2. While moving, click Raise 10 cm or Shift target. The same robot state and simulation clock are preserved. If paused, click Run again.
3. Select Predictive. Its decision table shows candidate scores and contact predictions. Select Push block into goal and Switch task LIVE: the scene contains a physical orange block, green goal, and no hovering reach markers. Push uses a shared visual approach/push state machine. Move push goal LIVE changes the goal without resetting.
4. Train: choose ACT, Quick demo, and Train + evaluate. The native viewer displays real worker rollouts during demonstration collection/evaluation. The training stage shows epoch and loss, not a pretend robot animation. Failed examples are excluded by default; if no expert succeeds, training stops with an explicit error. Allow failed demos is exploratory only.
5. Evidence: compare classical, predictive-only, learned and hybrid under paired seeds and disturbances. Load a saved v2 checkpoint to inspect a policy.

## Research question

Does adding a learned action proposal to a physics-predictive classical controller improve recovery and task success under live geometric and task changes? The relevant ablation is **hybrid versus predictive-only**, not only hybrid versus a weak learned baseline.

| Controller | Candidate generation | Selection |
|---|---|---|
| Classical | Damped least squares from RGB-D and proprioception | Execute |
| BC/ACT/diffusion | Learned from same expert data | Execute |
| Predictive | DLS, half DLS, hold | Clone MuJoCo state, simulate one interval, reject predicted table contact, minimise tracking cost |
| Hybrid | Predictive candidates plus learned and blended actions | Same scoring and contact criterion |

The candidate cost is squared predicted hand tracking error plus a small action penalty. In the current implementation one-step predictions use the true simulator state, including object state, an oracle assumption. This is not a learned world model, formal safety proof, novel method claim, or full human-like reasoning. The push state machine is shared across all methods. The pusher spheres are simulated attachments, not Unitree dexterous hands. Both arms are controlled, pelvis fixed; no locomotion or balance. Goal-zone pose is a task command, object position is estimated from RGB-D; simulator block pose only scores task completion and is present in the oracle prediction. A discrete table-height intervention translates the supported block, not a physically motorised table.

## Evidence protocol

Training uses classical-generated demos at one height. Held-out seeds start at 10000. Interventions occur at one third of the episode, without resetting the robot. Reach scoring: both tip errors <45mm for three steps. Push scoring: block centre within 45mm of goal, sustained three steps with prior robot contact and block on table. Report success counts, final error, collision counts, intervention coverage, conditional recovery time and selected candidate counts. A single seed is qualification only. Different tasks have different error definitions; do not pool their metrics.

```bash
python -m embodiedforge.adaptive_run --out runs/my-experiment --task reach --demos 10 --epochs 15 --steps 160 --trials 3 --heights .75 .80 .85 --disturbances none height target
```

See Actions → Adaptive v2 research qualification for raw evidence. The original dashboard and benchmark remain available for compatibility; v2 checkpoints are intentionally marked incompatible with v1. No physical-task success or improvement is claimed until measured.

The Evidence tab can open a standalone visual report (`report.html`) with measured error curves, intervention markers and success/contact/recovery counts. Per-step action-selection scores are retained in `trials.jsonl`.
