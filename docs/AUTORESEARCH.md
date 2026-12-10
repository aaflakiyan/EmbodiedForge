# Bounded physical autoresearch

Inspired by [ENPIRE](https://research.nvidia.com/labs/gear/enpire/) ([paper](https://arxiv.org/abs/2606.19980)). This is an original small policy-recipe search for EmbodiedForge, not a port of NVIDIA's code or a claim of real-world performance.

## Run

```bash
python -m embodiedforge.prism_evolve --out runs/evolution-01 --task pick_left --budget 4 --trials 2 --steps 300
```

For a quick isolated **clearance-only** investigation, add `--scope clearance`. For approved **single-table** demonstrations, pass `--session runs/mentor/YOUR-SESSION --variations 5 --epochs 20`. No GUI or pixels are needed. Install the standard dependencies and fetch the robot assets first. Do not use the supported workshop's snapshots as single-table training data.

## Research loop

1. Freeze source-file hashes, reset/scenario definitions, action bounds, outcome verifier and a budget. Save the protocol, source commit and approved-data hashes.
2. Optionally collect training-only adaptive rollouts and retain verified phases from successful trials; fit a single shared policy on approved and generated segments (human-weighted action chunks plus nearest neighbour).
3. Evaluate the unmodified adaptive recipe on matched nominal/shifted development scenes.
4. Use observed failed phases to propose bounded changes to motor speed, transient raised approach waypoint, wrist pitch, stagnation threshold, probe ranking or conditional clearance compute. Log each hypothesis, parent recipe, physical trace and decision. Search is deterministic, not LLM code evolution.
5. Select only a candidate that improves the development gate. Evaluate that candidate once against the original baseline on distinct higher/lower/low-friction scenes and seeds. No holdout data are used for training or search.
6. Export a qualified recipe only if there is no matched regression or new observed table contact and either verified success improves, or matched successful trials use at least 20% fewer candidate predictions with no more than 10% additional control steps. All failed rollouts remain in the report. An all-failure run cannot qualify through speed alone.

The fast clearance option still checks the same two-control-interval physics horizon before acting; it skips comparison with the half-action candidate only when the primary prediction is free of table contact. This is not a general safety guarantee. Existing UI and controllers are unchanged by default.

Artifacts: protocol.json, results.json (full traces), hypotheses.json, summary.json, optional shared-policy.pt, variation NPZs and qualified-recipe.json. The latter is a recommendation only. To use programmatically, pass Recipe(**config) to an adaptive Trial. The PRISM workbench can explicitly load a qualified recipe JSON for an exploratory adaptive trial at the corresponding task and scope. If the recipe was evaluated with a shared-policy checkpoint, use that same checkpoint for the closest reproduction. Any change of checkpoint, recording pool, scene model or seed is a transfer experiment, not inherited qualification. No automatic deployment occurs. Explicit scope results do not establish full-task success. Source hashes are an integrity check during the run, not an adversarial sandbox; this is not a statistically powered test. Repeated reuse of the same holdout seeds invalidates their independence for subsequent research.

## Next experiments

A stronger contribution would combine the phase failure and competence estimates with real corrective demonstrations, object-frame augmentation, residual RL, calibrated uncertainty and failure-conditioned recovery (report pass@1 and bounded in-context retry success separately). Current trials reset between episodes; they are not ENPIRE's in-context retries. The current implementation uses privileged simulator state, not hardware perception, and does not change code autonomously or train residual RL.

The recipe never changes the environment profile or phase target. Raised waypoints and wrist angles alter only the candidate controller input, while the existing physical verifier retains its original targets and thresholds. All controller modules are hashed at run start. The supported workshop can try a recipe, but the fixed-pelvis search does not qualify the supported scene. A replay must report its recipe and actual trial outcome.
