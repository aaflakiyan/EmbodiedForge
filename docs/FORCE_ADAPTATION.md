# Physical adaptation research experiment

Launch `python -m embodiedforge.force_lab` (or the Adaptation button in the contact lab). Select nominal, feedback or adaptive, then Reset and Run. After the pad establishes contact, change the environment stiffness slider and Apply hidden physical change LIVE. The mechanism changes stiffness, not the arm pose or clock; controller history is retained. The visible stiffness value is an experimenter setting, not a policy input.

The goal is 2 N contact force, within ±0.35 N for 12 consecutive 20 Hz samples. Nominal uses fixed penetration based on a 140 N/m assumption. Feedback changes penetration using fixed gain; adaptive estimates local force/travel slope with recursive least squares and uses it to scale feedback. Both feedback methods have the same 1 mm per-step command limit. The simulated plunger travel and pad contact force are instrumented measurements; the initial approach still uses exact geometry. Stiffness is set on the environment side only. This is a small test of online adaptation, not a learned world model or a claim of a novel estimation method.

```
python -m embodiedforge.force_bench --out runs/my-force-test --stiffness 90 140 280 420 --steps 220 --trials 3
python -m embodiedforge.force_bench --out runs/my-live-test --stiffness 140 --change-at 130 --change-to 420 --steps 300
```

Reports include actual force trajectories, peak sampled force, estimated slope, success and episode length. A missed intervention is not a success. The 8 N stop condition is sampled at the 20 Hz control rate, not a hard physical force cap. Do not confuse estimated local slope with ground-truth stiffness. No claim of superiority until measured; compare adaptive with the feedback-only baseline, not only fixed displacement. Contact-lab clearance-first changes separately address collisions from the initial low arm posture.
