# Native articulated hands

Run `python scripts/fetch_assets.py` if the pinned hand model is missing, then launch `python -m embodiedforge.mentor_ui` or `python -m embodiedforge.contact_lab`. These use the upstream MuJoCo Menagerie `g1_with_hands.xml` at the existing pinned revision, with the original three-finger geometry and fourteen finger actuators. The arm model is fixed pelvis. The legacy force-adaptation experiment deliberately retains its old pad mechanics for reproducibility; it is not a grasping demonstration.

Each hand has a thumb (3 joints), index finger (2) and middle finger (2). Closure commands actuate those joints with finite effort limits. The previous suction bodies and adhesion actuators are removed from the generated hand model; there is no equality attachment. Free objects are positioned only during scene reset. Cylindrical grasp objects and tray/drawer handles are chosen to suit this initial three-finger grasp experiment.

Sequence: clearance, approach with open fingers, align, close, verify opposing normal contacts for four control samples, lift and sustain contact for eight samples, transport, lower, open, retreat and verify the supported object's low velocity and destination. The button and drawer retain independent mechanical success checks. A grasp attempt that fails to establish opposing contact is a failure, not a pickup. Joint position and velocity and per-digit normal load are exposed in the observation. In the Teacher, Close fingers / Open fingers operates the native finger motors.

The hand geometry and closure targets are initial experimental choices. No claim that every object or task can be grasped: use the real qualification logs and the recorded grasp, lift and settled-release metrics. Grasp planning currently uses exact object pose; finger closure is a scripted motor synergy rather than a learned dexterous controller. Contact-based grasp checks are necessary but not a formal force-closure proof. The teacher model input has expanded to 87 features and the new protocol is mentor-hands-v2. Contact lab arm-policy checkpoints use contact-hands-v2. Old suction-era learned policies must be retrained.

```bash
python -m pytest -q tests/test_hands.py
python -m embodiedforge.contact_bench --out runs/hand-grasps --tasks pick_left pick_right dual_pick tray --methods pose predictive --steps 360
```

The qualification workflow also has a separate physical acceptance gate: both left and right single-arm pick-and-place must achieve opposing contact, sustained lift and settled release. A software smoke test passing does not satisfy this gate. Per-step finger joint/force and object traces are saved with evaluation results.
