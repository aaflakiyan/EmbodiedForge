# EmbodiedForge autonomous teacher

```powershell
git pull origin research/g1-height-benchmark
python -m embodiedforge.mentor_ui
```

Choose a supported task, e.g. "press the button", "open the drawer", "move the orange block to the green goal", "carry the tray with both hands", "move both blocks to their goals". Press Teach yourself. The local validated command compiler maps a limited set of exact task aliases to six physical environments; unsupported instructions are rejected rather than hallucinated. The robot cannot invent new physical task definitions yet.

The system checks local joint limits, Jacobian rank and initial target distances, then practices using pose-aware and predictive controllers and alternate clearance, speed and object-feedback profiles. It records actual state/action/next-state transitions including failures. The compact joint world/action neural model has a shared encoder, an action head trained only on successful episodes, and an action-conditioned dynamics head trained on all practice transitions. Two independently initialized models provide disagreement estimates (not calibrated uncertainty). One entire successful practice episode is held out for a one-step prediction check against persistence. Learned predictive ranking is enabled only if it beats persistence on tip MAE. Physics-based candidate checking still uses exact simulator state. The learned-only baseline also uses the contact prediction guard. No pretrained VLA/WAM or video generator is installed.

After training, fixed pose, physics-only, learned-with-guard and hybrid controllers run matched held-out seeds. Qualification requires hybrid success on all configured trials and no lower success count than either classical baseline; this is not superiority, and learned-only is separately reported. The system requests assistance on failure or insufficient demonstrations. Click Teach the difficult phase: a new practice seed is rolled toward the requested failed phase, then pauses for Cartesian jogging. Human corrections are recorded and labeled. Resume the same episode using Return control. If successful it can become a demonstration; no failed trajectory is relabeled as success. Grip is a shared task supervisor by default; manual grip can override it during correction. The system cannot recover from all collisions and may request a new episode. If the first hybrid evaluation fails, the system automatically attempts two additional practice episodes once, using the previous learned model as a candidate in alternate trials; it retrains and evaluates on a separate seed block. Further retries require an explicit user action. Retrying uses new practice seeds and a different held-out evaluation block. Recorded grip commands are stored separately; the action head learns only the arm increments. Pick/placement qualification additionally checks release and low final object velocity. All recorded trials and model validation are saved under runs/mentor. The report opens in a browser.

Limitations: fixed pelvis, simulated contact adhesion, exact simulated object geometry and a shared task phase supervisor; RGB-D camera and overlay are diagnostic only. A learned state predictor and action head are a small WAM-inspired implementation, not a foundation-scale world-action model, and the capability assessment is local rather than a global reachability proof. The initial qualification is intentionally small; do not make generalisation or novelty claims. No automatic reinforcement learning, arbitrary language planning or cross-task skill reuse yet. The existing force-adaptation, contact lab and Studio remain available.

Headless:
```bash
python -m embodiedforge.mentor_run --task "press the button" --out runs/first-mentor --attempts 5 --epochs 12 --trials 2
```
