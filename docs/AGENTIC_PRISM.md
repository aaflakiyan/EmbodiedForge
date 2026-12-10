# Agentic PRISM — constrained policy synthesis

Inspired by [ENPIRE](https://research.nvidia.com/labs/gear/enpire/), this is an optional experiment agent on top of the existing PRISM controller bank. It is not a reproduction of NVIDIA's unrestricted coding-agent pipeline. The agent can compose policy-side rules and propose hypotheses based on observed failures; the evaluator, physical targets, resets and action bounds are outside its control.

## Start

```bash
python -m embodiedforge.prism_agent_run --out runs/agent-clearance --scope clearance --budget 3 --trials 2 --seed-block 1
python -m embodiedforge.prism_agent_run --out runs/agent-pick --task pick_left --budget 6 --trials 2 --seed-block 2
```

Use a new output directory and a previously unused seed block (1–89). Reusing a holdout after seeing its result is not fresh evaluation. Optional `--session runs/mentor/SESSION --variations 5 --epochs 20` uses approved single-table recordings and training-only verified variations; workshop snapshots are not compatible with the headless evaluator. The existing `prism_evolve` recipe search and all 11 PRISM methods remain.

## Agent loop

Observe development trials → diagnose phase, rejected collision predictions, stalled intervals and completed skills → propose a falsifiable hypothesis and typed controller program → run identical development trials → compare with the original adaptive controller → evaluate at most one candidate on separate holdout → export only if the gate passes.

Rules select phase, trigger (always, stalled, blocked), and a bounded primitive (offset, pitch, partial finger opening, smaller motor increment or hold). They generate additional candidate actions, not state changes. Blocked rules enable up to four recovery actions per phase **from the current measured physics state**, only if the existing predictor accepts them. Actual contact or object drop is still terminal. This is limited recovery before predicted collision, not a guarantee of recovery from all physical failures.

## Optional model planner

The local planner needs no credentials or network. To let a model propose the policy program instead, configure a trusted chat-completions-compatible endpoint, for example a loopback server:

```powershell
$env:EMBODIEDFORGE_AGENT_URL = "http://localhost:8000/v1/chat/completions"
$env:EMBODIEDFORGE_AGENT_MODEL = "your-served-model"
python -m embodiedforge.prism_agent_run --out runs/agent-model --planner model --budget 4 --seed-block 3
```

For a trusted remote HTTPS provider, set the endpoint and model ID and supply its key via `EMBODIEDFORGE_AGENT_KEY` if required. This explicitly sends summarised development outcomes and prior hypotheses to the configured provider; do not use confidential experiments without authorisation. The agent has no shell, repository-write or arbitrary code execution access. It receives no raw demonstration data or holdout outcomes. Invalid, repeated or out-of-bounds proposals stop the planner and are recorded. No automatic remote fallback or deployment. The API is optional; live external model service compatibility is not qualified by CI.

## Evidence

See protocol.json, hypotheses.json, results.json, summary.json and optional qualified-recipe.json. A qualified recipe is scoped to a small simulation experiment, not a deployment guarantee. Load it with **Try researched recipe JSON** in the existing PRISM UI, select its task/scope and use Adaptive PRISM. Choose **Original adaptive** to revert. Checkpoint, frame, recording and seed changes are new transfer experiments. Local tests cover actual physics, bounded recovery, model-output validation via mock transport and preservation of the original verifier. No claim of proven full grasping, residual RL or unrestricted Python evolution.
