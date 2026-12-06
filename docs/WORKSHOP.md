# Physical workshop (experimental)

The scene contains six permanent workstations with independently placed objects, spring button and drawer, actual G1 articulated meshes, a free floating pelvis and a pinned Unitree RL Lab 29-DOF velocity policy. Navigation is leg-actuated physics, not an animation, teleport or moving table. Select a station and the controller attempts to walk along the aisle. A fall, timeout or failure to arrive is reported. The user may explicitly reset. Overview and Follow robot camera controls are provided.

Installation in the existing environment:

```powershell
python scripts/fetch_assets.py
pip install onnxruntime==1.20.1
python scripts/fetch_walk_policy.py
python -m embodiedforge.workshop_ui
```

The policy and deploy parameters are retrieved from the pinned upstream [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3), with Git blob checksums and licence. The observation uses the published joint order, five-sample term-major history and gains. The hand-equipped Menagerie model is not the exact upstream training model, so policy transfer is experimental.

When the navigation controller detects arrival, Open arrived station in Teacher opens a separate fixed-pelvis manipulation simulation preselected for that task. Workshop objects stay in place; this is not yet an integrated floating-base manipulation controller or a shared physical handoff. No walking is inferred from a GUI smoke test. The workflow separately requires measured arrival for qualification, and records actual displacement, travelled distance and failure if any.

```powershell
python -m embodiedforge.workshop_test --out runs/workshop-navigation.json
```

This only tests one station transfer; it does not certify all routes or physical hardware.

The first lateral-only transfer test did not reach the station (approximately 5 cm total travelled, no fall). The revised controller faces along the aisle and requests forward/backward velocity, with yaw correction and measured arrival. Qualification must still pass; no root movement is imposed after reset. Command, policy action norm, leg positions and floating base position are logged to diagnose non-moving policies.

## Measured navigation qualification
The aisle-aligned controller passed the adjacent left-to-right station transfer on commit `989f068`: 170 policy intervals (3.40 s simulated), 1.3537 m net base displacement, 1.3929 m travelled, no fall. This verifies one route, not all routes. The extended continuous route test visits all other stations and returns to the initial one without resetting the robot. It is a separate qualification.
