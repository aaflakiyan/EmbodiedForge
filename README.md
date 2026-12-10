# EmbodiedForge

**Humanoid manipulation, interactive robot learning and physical verification**

EmbodiedForge combines a Unitree G1 simulation with analytical control, human-guided skill acquisition, imitation learning and comparative evaluation in MuJoCo.
<img width="1280" height="759" alt="1" src="https://github.com/user-attachments/assets/8d598f46-4a5e-40db-9a61-9e27bcf2cb8f" />

<!-- MEDIA:BEGIN -->
<p align="center">
  <img src="docs/media/six-tasks.png" alt="Six actual MuJoCo task setups: left pick, right pick, dual pick, tray, button and drawer" width="100%">
</p>
<p align="center"><em>Six manipulation workstations in the same MuJoCo environment.</em></p>

<table>
<tr><th>Locomotion and docking</th><th>Bimanual tray manipulation</th></tr>
<tr><td width="50%"><img src="docs/media/walk-to-station.gif" alt="Actual G1 walking and docking"></td><td width="50%"><img src="docs/media/tray-attempt.gif" alt="Actual bimanual tray attempt"></td></tr>
<tr><td>Measured station arrival · 4× playback</td><td>Approach and engagement attempt · 1.5× playback</td></tr>
</table>

Both recordings are captured directly from MuJoCo. The tray attempt did not complete within the step budget. [Capture data](docs/media/capture.json).
<!-- MEDIA:END -->

[Installation](#installation) · [Architecture](#architecture) · [Controllers](#controllers) · [Experimental results](#experimental-results) · [Documentation](#documentation)

## Research objectives

I developed EmbodiedForge to investigate how analytical robot control and data-driven learning can complement each other in contact-rich manipulation. The platform provides a common experimental environment for studying targeted human intervention, sample-efficient skill learning, physical reasoning and recovery from failure.

The current implementation includes:

- A continuous six-station workshop, with policy-driven walking, turning and docking.
- Articulated three-finger hands, contact feedback, proprioception and RGB-D monitoring.
- Interactive teleoperation, phase-level demonstration review and autonomous practice.
- A shared action interface for classical, imitation-learning and hybrid controllers.
- Matched evaluation under variations in table height, object position, mass and friction.

## Installation

Python 3.11 is recommended. Repository access is required while the project is private.

```bash
git clone https://github.com/aaflakiyan/EmbodiedForge.git
cd EmbodiedForge
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python scripts/fetch_assets.py
python scripts/fetch_walk_policy.py
python -m embodiedforge.workshop_ui
```

Ubuntu desktop installations require Tk and OpenGL libraries (`python3-tk libgl1`). Headless rendering can use OSMesa (`libosmesa6`). On macOS, use `mjpython -m embodiedforge.workshop_ui` for the native viewer. Automated desktop testing currently uses Linux/Xvfb; desktop behaviour has not been fully qualified across platforms.

## Architecture

```mermaid
flowchart LR
    A[Task selection] --> B[Locomotion and docking]
    B --> C[Autonomous Teacher]
    C --> D[Physical task execution]
    D --> E{Verified progress?}
    E -->|Human correction| F[Teleoperation and review]
    E -->|Completed phase| G[Verified experience]
    F --> G
    G --> H[PRISM policies]
    H --> I[Matched evaluation]
    I --> C
```

### Simulation and task mechanics

Six permanent workstations cover single-arm pick-and-place (left and right), dual-arm pick-and-place, bimanual tray handling, spring-loaded button pressing and drawer pulling. The Unitree RL Lab locomotion policy operates the floating-base robot between stations. After measured docking, an explicit stationary pelvis constraint isolates manipulation from unsupported whole-body balancing. Support is disabled during walking.

Task switching retains the same MuJoCo model and data. Explicit training resets restore a recorded docked starting state. Object positions and contact observations use privileged simulator geometry; the project does not implement visual SLAM or claim autonomous visual perception for the state-based learning policies.

### Autonomous Teacher and PRISM

The Teacher decomposes the task into physical phases, records experience, tracks competency and requests human intervention when necessary. The manual panel supports Cartesian jogging, wrist orientation, arm joints and individual fingers. Only reviewed, verified phases are used for human imitation.

PRISM combines geometric control, trajectory retrieval, intervention-weighted action learning and short-horizon physics prediction. The Teacher also implements a small learned action-conditioned dynamics model. Its learned prediction is distinct from PRISM's exact simulator look-ahead.

To use the workflow:

1. Select a workstation and allow the robot to dock and practise.
2. Press **Take control** to demonstrate a difficult phase.
3. Finish the demonstration and approve the useful verified segments.
4. Open **PRISM — Learn from my demonstrations** to replay, train and compare.

## Controllers

All PRISM policies share a 28-channel action contract: 14 bounded arm-joint increments and 14 finger motor targets.

| Method | Implementation |
| --- | --- |
| Classical pose | Analytical inverse kinematics |
| Recorded | Replay of demonstrated motor commands |
| Relative | Feedback-corrected trajectory transfer |
| Nearest neighbour | State-conditioned experience retrieval |
| BC | Neural single-step behaviour cloning |
| PRISM chunks | Intervention-weighted MLP action chunks |
| Transformer | State-conditioned action sequences |
| ACT-style | Compact conditional VAE with Transformer decoder |
| Diffusion | State-conditioned iterative denoising |
| Fixed hybrid | Geometric and learned action blending |
| Adaptive PRISM | Phase-aware selection, physics prediction and bounded probing |

The ACT-style and diffusion policies are compact research implementations, not the official upstream models or pretrained foundation policies. Controller execution, phase completion and full physical task success are evaluated separately.

## Experimental results

Results below are from recorded simulation runs, rather than theoretical estimates.

| Experiment | Measured outcome | Run |
| --- | --- | --- |
| Continuous supported workshop route | 6/6 station transfers, including return; no falls | [47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Supported station stability | Root drift under 0.1 mm over five manipulation intervals at each dock | [47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Shared-scene integration | Teacher recording, replay and ten comparison controllers executed | [47722388354](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47722388354) |
| Navigation GIF | 2.575 m travelled; arrival after 20.7 simulated seconds | [47732581972](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47732581972) |
| Tray GIF | Reached engagement; no verified lift or completion after 300 steps | [47732581972](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47732581972) |

### Runtime optimisation

The docked state-based controllers no longer render RGB-D images on every control interval. A 12-interval benchmark on one CI runner measured:

| Controller | Before | After |
| --- | ---: | ---: |
| Classical pose | 491.2 ms | 10.9 ms |
| Predictive | 596.9 ms | 125.0 ms |

The test verified matching physical trajectories. These timings exclude desktop rendering overhead and are hardware-dependent. [Benchmark run](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47725351583).

### Current limitations

An earlier clearance-only comparison (four trials per method) favoured classical, trajectory tracking, nearest-neighbour and hybrid methods under the tested small data budget; the neural baselines did not complete those clearance trials. [Benchmark results](https://github.com/aaflakiyan/EmbodiedForge/actions/runs/47648467610). This is not evidence of statistically established superiority or reliable grasp-and-place.

Reliable autonomous articulated grasping, generalisation from limited demonstrations and unsupported whole-body manipulation remain open problems. No hardware safety or deployment qualification is claimed.

## Research validation

The [paired physical validation protocol](docs/RESEARCH_VALIDATION.md) defines the full-task success and human-effort hypotheses, separates development diagnostics from holdout qualification, and adds a no-demonstration benchmark with collision-link diagnostics and optional position-priority IK and gravity-aware alternatives. A real human teaching dataset is required to establish sample efficiency.

## Agentic policy research

The optional [PRISM research agent](docs/AGENTIC_PRISM.md) inspects development failures, proposes bounded policy programs, tests them in MuJoCo and exports a recipe only after the paired holdout gate. It supports a local evidence-driven planner and an opt-in model-backed planner; neither can edit the physical verifier or execute arbitrary code. Existing controllers and the original recipe search remain available.

```bash
python -m embodiedforge.prism_agent_run --out runs/agent-01 --scope clearance --budget 4 --seed-block 1
```

## Automated policy research

An [ENPIRE-inspired bounded experiment loop](docs/AUTORESEARCH.md) searches policy recipes based on measured phase failures, keeps the evaluation contract fixed, and tests one selected candidate against the original adaptive baseline on separate holdout conditions. It can use approved demonstrations and verified training-only augmentation. A recipe is exported only if it passes a conservative paired gate; no existing policy is silently replaced. This is simulation-based parameter search, not NVIDIA's autonomous coding-agent or real-robot system.

## Running experiments

| Entry point | Purpose |
| --- | --- |
| `python -m embodiedforge.workshop_ui` | Integrated workshop and Teacher |
| `python -m embodiedforge.mentor_ui` | Single-table teaching environment |
| `python -m embodiedforge.prism_ui --session PATH` | Single-table PRISM workbench |
| `python -m embodiedforge.contact_lab` | Contact-rich manipulation |
| `python -m embodiedforge.force_lab` | Online force adaptation |
| `python -m embodiedforge.studio` | Composable experiments |
| `python -m embodiedforge.dashboard` | Original reaching and vision benchmark |

The separate unsupported floating-base experimental variant remains available with `--legacy-floating`. Docked workshop recordings should be used through the shared PRISM panel at the corresponding station.

For compatible single-table approved recordings:

```bash
python -m embodiedforge.prism_bench --session runs/mentor/YOUR-SESSION --out runs/prism-test --variations 20 --epochs 50 --trials 5 --workers 4 --conditions nominal higher shifted low_friction
```

Reproduce the regression tests and runtime benchmark:

```bash
python -m pytest -q
python -m embodiedforge.workshop_speed --out runs/workshop-speed.json
```

## Repository structure

```text
embodiedforge/
  workshop.py           Scene and locomotion
  workshop_docked.py    Supported manipulation adapter
  workshop_studio.py    Integrated Teacher interface
  hands.py              Articulated hand and contact mechanics
  mentor.py             Autonomous teaching
  mentor_models.py      Learned action-conditioned dynamics
  prism.py              Demonstration learning and replay
  prism_methods.py      Comparative controllers
  prism_bench.py        Matched evaluation
scripts/                Upstream assets and utilities
tests/                  Regression and physical qualification
docs/                   Guides and simulation evidence
```

## Documentation

[Workshop](docs/WORKSHOP.md) · [Teacher](docs/MENTOR.md) · [PRISM](docs/PRISM.md) · [Articulated hands](docs/ARTICULATED_HANDS.md) · [Force adaptation](docs/FORCE_ADAPTATION.md) · [Contact lab](docs/CONTACT_LAB.md) · [Composable studio](docs/COMPOSABLE_V3.md) · [Original benchmark](docs/LEGACY_BENCHMARK.md) · [Simulation media](docs/media/README.md)

## Acknowledgements

The project uses [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab), PyTorch and ONNX Runtime. Upstream assets are fetched at pinned revisions and retain their respective licences.

Related research includes [ACT](https://tonyzhaozh.github.io/aloha/), [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/), [DexMimicGen](https://dexmimicgen.github.io/), [HIL-SERL](https://hil-serl.github.io/) and [MT3](https://www.robot-learning.uk/learning-1000-tasks).

## Licence

Original EmbodiedForge code is released under the [MIT License](LICENSE). Third-party software, robot assets and pretrained checkpoints remain subject to their respective upstream licences.
