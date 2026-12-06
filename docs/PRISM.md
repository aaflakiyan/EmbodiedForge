# PRISM v1 — Learn from me

Update the research branch, open Teacher, and approve your demonstration. Click PRISM — Learn from my demonstrations. Or open an old approved session without repeating the demonstration:

```powershell
python -m embodiedforge.prism_ui --session "runs/mentor/YOUR-SESSION"
```

Select the recording and scope. For exact replay, use the original seed and height (old recordings lack height; set it manually). 1. Reproduce approved recording executes recorded arm increments and finger actuator targets under physics. 2. Practise verified variations changes initial seeds and table height, with object/goal-relative translation tracking and recorded wrist orientation when available. Only successful requested rollouts contribute new training segments. 3. Train arm + finger policy learns eight-step chunks of 28 motor commands with receding horizon two steps, masked tails and fourfold human weighting. 4. Play learned or hybrid; Compare uses the same fresh seed for pose, relative, learned and hybrid. A phase-only run may use a labelled classical or recorded prefix. Check scope before comparing; full task is never inferred from partial success. Results and training provenance are saved in the session's prism subfolder.

Old approved recordings are supported (finger targets already recorded), but exact wrist pose is absent and older recordings may have no height metadata. New Teacher recordings include wrist orientation and height. Single successful phase can train immediately; this is a candidate, not a qualified generalising model. Pending, rejected and unselected phases are excluded; table-contact contaminated segments are not imported. If the recorded approach cannot reproduce a phase, the trial fails rather than teleporting. Relative transfer here is translation tracking with optional recorded orientation, not full SE(3) retargeting. Existing mentor checkpoints remain separate. The compact chunk MLP is not ACT or diffusion, and the hybrid is a simple geometric blend, not residual RL or a learned world model. The separate Teacher world predictor is unchanged. No foundation models or hardware safety claims. Baseline comparison is limited to these four controllers, not proof of novelty.

PRISM uses privileged simulation state and scripted task success gates. Finger targets are learned as actual absolute joint position motor targets; arm commands are bounded joint increments. Compare at held-out seeds to assess learning rather than training loss. Checkpoint reload is supported. Automatic practice → train → compare runs one bounded batch; no parallel rollouts or automatic persistent learning loop yet.

After approving a demonstration, choose Accept and open PRISM learning to go directly to the new workbench. Use Automatic practice → train → compare to run the bounded sequence, or choose each step individually. Training metadata counts human control intervals and separate approved/generated segments per phase. Whole recorded replay requires a single complete approved episode; select an individual skill for partial recordings.

## Faster headless state-based experiments

`python -m embodiedforge.prism_bench --session runs/mentor/YOUR-SESSION --out runs/prism-benchmark --scope clearance --variations 10 --epochs 40 --trials 5`

Omit --scope for a full task. This entry point skips camera rendering because PRISM v1 does not consume pixels. It retains all physical integration, contacts and finger control. The output includes separate reproduction/augmentation/evaluation trials and wall-clock times. Use --height 0.80 if your older recording has no saved table height. The CI fixture is real clearance experience, not a successful grasp; its evaluation measures that phase only.
