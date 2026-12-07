<div align="center">

# EmbodiedForge

**Teach a humanoid once. Let it practise. Measure what it actually learns.**

A research platform for geometry-aware, proprioceptively grounded robot learning, human intervention and physical verification.

[Quick start](#quick-start) · [Workshop](#one-robot-six-workstations) · [PRISM](#prism--learning-from-demonstrations) · [Evidence](#measured-evidence) · [Research tools](#research-tools)

</div>

<!-- MEDIA:BEGIN -->
> Full desktop screenshot: pending upload of the original user-supplied file. No generated replacement is used.

<p align="center">
  <img src="docs/media/six-tasks.png" alt="Six actual MuJoCo task setups: left pick, right pick, dual pick, tray, button and drawer" width="100%">
</p>
<p align="center"><em>Six workstations · actual rendered task setups, not claims of completed manipulation</em></p>

<table>
<tr><th>Physical walking and docking</th><th>Bimanual tray attempt</th></tr>
<tr><td width="50%"><img src="docs/media/walk-to-station.gif" alt="Actual physical navigation"></td><td width="50%"><img src="docs/media/tray-attempt.gif" alt="Actual tray manipulation attempt"></td></tr>
<tr><td>Measured station arrival · approximately 4× playback</td><td>Attempt only; completion not verified · supported stance · approximately 1.5× playback</td></tr>
</table>

[Capture provenance](docs/media/capture.json) · [Reproduce the simulation visuals](docs/media/README.md)
<!-- MEDIA:END -->

## Why EmbodiedForge?

A robot should not need to learn every movement from scratch. It should use its own geometry when that is sufficient, retrieve useful experience, ask for help when it gets stuck, and test what it learns against physical outcomes.

EmbodiedForge is an experimental platform for investigating that idea. It combines a Unitree G1 humanoid, physical contact simulation, interactive teaching, compact learning policies and matched evaluation in a single desktop research environment.

- **Walk, dock and work:** six permanent workstations in one continuous simulation.
- **Teach the difficult part:** intervene with Cartesian, wrist, arm-joint and individual finger controls; approve only verified demonstration phases.
- **Learn and compare:** train from approved 28-channel arm-and-finger recordings; switch between 11 controller options in PRISM.
- **Test rather than assume:** evaluate physical contacts, task outcomes, out-of-distribution conditions, inference latency and training costs.

This is a research prototype, not a pretrained general-purpose humanoid or a hardware-ready controller.

## Quick start

Python 3.11 is recommended. The repository is currently private; GitHub access is required to clone it.

```bash
git clone https://github.com/aaflakiyan/EmbodiedForge.git
cd EmbodiedForge
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install the pinned dependencies and retrieve the upstream robot meshes and walking checkpoint:

```bash
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
python scripts/fetch_walk_policy.py
python -m embodiedforge.workshop_ui
```

Windows: use the default desktop GLFW backend. Ubuntu: install `python3-tk libgl1`; for headless experiments also install `libosmesa6` and set `MUJOCO_GL=osmesa`. On macOS, use `mjpython -m embodiedforge.workshop_ui` for the native viewer. Linux virtual-display tests have been run in CI; platform-specific desktop behaviour is not fully qualified.

For the original single-table Teacher, run `python -m embodiedforge.mentor_ui`.

## One robot, six workstations

| Station | Physical objective |
| --- | --- |
| Left-hand pick | Grasp, lift, transport and place the orange cylinder |
| Right-hand pick | Grasp, lift, transport and place the blue cylinder |
| Dual pick | Coordinate both hands and move two objects |
| Tray | Bimanual handling and transport |
| Button | Depress a spring-loaded mechanism |
| Drawer | Engage and pull a sliding mechanism |

Select a task in the workshop. The robot physically walks to the appropriate table, turns, docks and opens the original teaching workflow. Switching tasks releases the stationary support before walking to the next table. No robot or object is teleported during navigation.

**Important modelling assumption:** the walking policy controls a free-floating pelvis; after measured docking, an explicit simulated support constraint anchors the pelvis at its measured pose. Manipulation therefore isolates arm and hand learning from unsupported whole-body balance. Ordinary task switching preserves the scene; explicit training episode resets restore the docked starting state.

### Teach a skill

1. Select a workstation and let the Autonomous Teacher practise.
2. When a difficult phase is identified, press **Take control**.
3. Use the separate manual-control panel to jog arms, rotate wrists and move individual fingers.
4. Finish the demonstration, review the physical outcomes, and approve only the useful phases.
5. Open **PRISM — Learn from my demonstrations**. Reproduce the recording, practise variations, train and compare.

A rejected or incomplete phase is not a successful imitation example. Isolated same-start replay diagnoses one skill; it is not full-task or held-out generalisation evidence.

## PRISM — learning from demonstrations

PRISM (Physical Reasoning and Intervention-driven Skill Mastery) explores how to combine analytical controllers, experience retrieval, targeted human corrections and short-horizon physical prediction.

```mermaid
flowchart TD
    A[Select physical task] --> B[Walk and dock]
    B --> C[Autonomous practice]
    C --> D{Verified progress?}
    D -->|No| E[Human correction]
    E --> F[Review and approve phases]
    D -->|Yes| F
    F --> G[Replay and verify variations]
    G --> H[Train or retrieve skills]
    H --> I[Matched physical evaluation]
    I --> J{Verified outcome?}
    J -->|No| C
    J -->|Yes| K[Retain evidence]
```

*The diagram describes the bounded teaching and comparison workflow, not an unbounded autonomous learning guarantee.*

### Interchangeable controllers

All PRISM methods operate on a shared state-based action contract: 14 bounded arm increments and 14 finger motor targets.

| Controller | Approach |
| --- | --- |
| Classical pose | Analytical inverse kinematics |
| Recorded | Replay actual motor commands |
| Relative | Feedback-corrected trajectory transfer |
| Nearest neighbour | Retrieve similar demonstrated states |
| BC | Single-step neural behaviour cloning |
| PRISM chunks | Intervention-weighted MLP action chunks |
| Transformer | State-conditioned action sequences |
| ACT-style | Compact conditional VAE and Transformer |
| Diffusion | State-conditioned iterative denoising |
| Fixed hybrid | Blend geometric and learned actions |
| Adaptive PRISM | Phase-aware candidate selection, physics prediction and bounded probing |

The ACT-style and diffusion implementations are compact research baselines, not official upstream implementations or pretrained foundation models. PRISM is state-based; its contact and object observations use simulator geometry. The Teacher also contains a small learned action-conditioned dynamics predictor, distinct from PRISM's exact MuJoCo look-ahead.

### Robustness and experimental control

Compare matched seeds and held-out table heights, object displacement, contact friction and payload mass. Record physical success, failures, action sources and timing. A phase-only experiment cannot establish successful grasp-and-place. Quick and full method presets are available in the UI.

See the [PRISM guide](docs/PRISM.md) for detailed controls and replay requirements. For headless experiments with compatible **single-table** approved recordings:

```bash
python -m embodiedforge.prism_bench --session runs/mentor/YOUR-SESSION --out runs/prism-test --variations 20 --epochs 50 --trials 5 --workers 4 --conditions nominal higher shifted low_friction
```

For docked workshop recordings, use the shared PRISM panel at the corresponding station; isolated snapshots require a compatible docking frame.

## Measured evidence

The following are actual CI results from specific controlled experiments, not claims of general-purpose robot competence.

| Experiment | Observed result | Evidence |
| --- | --- | --- |
| Supported workshop route | Six station transfers, no falls; tested return to initial station | [Run 47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Stationary support | Less than 0.1 mm root drift over five manipulation control intervals at each of six docks | [Run 47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Shared scene learning | Original Teacher, replay and ten comparison controllers executed; manual panel and PRISM viewer integration passed | [Run 47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Rendering optimisation | Pose: 491.2 → 10.9 ms; predictive: 596.9 → 125.0 ms per measured interval (12 each) | [Run 47725351583](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47725351583) |
| Unsupported full manipulation | Not qualified; autonomous grasp-and-place reliability remains unresolved | [Run 47725351583](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47725351583) |

Rendering timing was measured on one CI runner, without desktop frame overhead. The test checked matching physical trajectories. It does not predict performance on your hardware.

An earlier four-trial clearance-only comparison found classical, trajectory retrieval, nearest-neighbour, fixed hybrid and adaptive PRISM at 4/4; BC, MLP chunks, Transformer, ACT-style and diffusion at 0/4 under that small training budget. See [the original benchmark](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47648467610). No claim of statistically established superiority or successful grasping follows from these trials.

## Research tools

| Entry point | Purpose |
| --- | --- |
| `python -m embodiedforge.workshop_ui` | Complete supported workshop and teaching interface |
| `python -m embodiedforge.mentor_ui` | Original single-table Autonomous Teacher |
| `python -m embodiedforge.prism_ui --session PATH` | Single-table PRISM workbench |
| `python -m embodiedforge.contact_lab` | Contact-rich manipulation experiments |
| `python -m embodiedforge.force_lab` | Online physical adaptation |
| `python -m embodiedforge.studio` | Composable experiment studio |
| `python -m embodiedforge.dashboard` | Original vision-based reaching and learning laboratory |

The workshop has a separate experimental unsupported mode (`--legacy-floating`). Its failures are retained, rather than hidden in the supported qualification.

### Project structure

```text
embodiedforge/
  workshop.py, workshop_docked.py   # scene, navigation, supported adapter
  workshop_studio.py               # original Teacher UI + navigation
  hands.py, manipulation.py         # physical task and contact mechanics
  mentor.py, mentor_models.py       # autonomous teacher and dynamics learning
  prism.py, prism_methods.py         # demonstration learning and policy selection
  prism_bench.py, prism_qualify.py    # matched experiment runners
scripts/                           # pinned upstream assets
tests/                             # physical and software regression tests
docs/                              # user guides and evidence
runs/                              # local recordings, checkpoints and reports
```

### Reproducibility

```bash
python -m pytest -q
python -m embodiedforge.workshop_speed --out runs/workshop-speed.json
```

On a headless Linux machine use OSMesa for physics and offscreen rendering, or Xvfb with GLFW for desktop smoke tests. The [Actions page](https://github.com/aaflakiyan/EmbodiedForge/actions) retains independent regression, benchmark and experimental qualification runs. Failures are evidence, not proof of missing functionality.

## Research boundaries and next steps

Reliable autonomous articulated grasping, unsupported whole-body loco-manipulation, generalisation from very few demonstrations, and calibrated world-model-guided exploration remain open research problems here. There is no hardware safety certification, no visual SLAM, and no general-purpose language planning. Current workstation positions are known. The focus is reproducible experiments, not claimed state-of-the-art performance.

## Documentation and acknowledgements

[Workshop](docs/WORKSHOP.md) · [Autonomous Teacher](docs/MENTOR.md) · [PRISM](docs/PRISM.md) · [Articulated hands](docs/ARTICULATED_HANDS.md) · [Force adaptation](docs/FORCE_ADAPTATION.md) · [Contact lab](docs/CONTACT_LAB.md) · [Composable studio](docs/COMPOSABLE_V3.md) · [Original benchmark guide](docs/LEGACY_BENCHMARK.md)

Built with [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/unitree_g1), [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3), PyTorch and ONNX Runtime. Upstream assets and their licences are fetched separately at pinned revisions.

Related research: [ACT](https://tonyzhaozh.github.io/aloha/), [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/), [DexMimicGen](https://dexmimicgen.github.io/), [HIL-SERL](https://hil-serl.github.io/) and [MT3](https://www.robot-learning.uk/learning-1000-tasks). These are research inspirations, not claims of affiliation or equivalent implementations.

**Research project by Ali Aflakian.** No repository-wide open-source licence has yet been selected; upstream components retain their respective licences.
