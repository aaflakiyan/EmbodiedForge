# Research validation protocol

## Hypothesis
Competency-driven agentic physical learning improves full physical task success per unit of human teaching time, collected experience and total compute relative to classical, imitation and fixed hybrid baselines.

## Stage 1: no-demo diagnosis (implemented)
Run the paired benchmark on a disjoint diagnostic seed partition. Classical pose, original adaptive, fast clearance, optional position-priority/bias compensated candidates, and their blocked/stalled recovery variant all use the same task resets, steps and physical verifier. Report phase transitions, actual contacts, predicted collision body links, terminal target errors, joint margins, recovery actions, prediction counts and elapsed rollout time. These are development experiments, never holdout qualification. All previously implemented methods remain available. No success is inferred from the final phase alone.

```bash
python -m embodiedforge.prism_validation --out runs/diagnostic-pick --task pick_left --trials 2 --conditions nominal shifted higher --steps 200
```

## Stage 2: sample efficiency (planned, requires genuine approved human recordings)
Collect a fixed, independently reviewed dataset of successful full episodes and targeted interventions. Compare full demonstrations and targeted intervention strategies using the same robot, task, operator protocol, physical success verifier, and matched human-time budgets. Log operator time including corrections/rejected data, robot transitions including failed practice, training/inference wall time and hardware. Use entire episodes as the unit of split; do not split adjacent frames. At each budget (e.g. 1, 5, 10, 20 demonstrations or matched minutes), compare relative, nearest, BC, ACT-style, diffusion, chunks, fixed hybrid, adaptive and agentic with equivalent data and tuning budgets. Include pose-only and zero-data controls. The existing prism_bench runner supports compatible approved data and matched conditions, but operator-time accounting and automated budget curves remain to implement. Automated fixture data are NOT human demonstrations. No data means no imitation sample-efficiency claim.

## Stage 3: separate confirmation
Freeze selected recipe/checkpoint and verifier before running independent seeds/conditions and additional object geometries. Use paired initial scenes, multiple training seeds and randomised evaluation ordering. Report full-task pass@1, bounded in-context retry success separately, paired differences and uncertainty intervals; report phase success only as a diagnostic. Compare number of interventions, total time to verified success, energy/force metrics if available, and computation. Ablate competency selection, retrieval, augmentation, learning, predictive safety, agent rules and adaptive computation individually. Use fresh holdout blocks; never tune against reused holdout. A diagnostic win does not qualify a controller.

## Known modelling limits
Fixed pelvis, privileged simulator state, artificial table/object domain, and short-horizon exact simulator predictions. Unsupported floating-base manipulation is a separate failing experimental gate. No real-robot claims. Geometry candidates relax orientation constraints only in proposed actions; the verifier, original IK, motor limits and collision guard remain unchanged. They may be selected only when the existing predictor accepts them, and are opt-in.

## Completed evidence

See [11 December 2026 experiment report](RESEARCH_RESULTS_2026-12-11.md) for measured baseline and agentic results, with failure evidence and links to the new diagnostic comparison.

### Targeted finger-geometry follow-up
The first left-pick diagnostic identified distal middle-finger table interference. An optional preshape recipe tests earlier partial finger closure and wrist roll before contact, plus a soft penalty for low predicted finger-to-table clearance. Exact physical collision veto and success criteria are unchanged. This tests a concrete diagnosis rather than changing the environment. It is experimental until paired success improves.
