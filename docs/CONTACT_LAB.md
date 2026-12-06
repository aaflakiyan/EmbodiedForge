# Contact manipulation lab

Launch from Studio → Contact manipulation lab, or directly:

```powershell
git pull origin research/g1-height-benchmark
python -m embodiedforge.contact_lab
```

Select a task, Load task (reset), choose POSE, then Run. Use RGB-D for overhead/torso/wrist cameras and optional calibrated subgoal arrows. The lab measures actual physical outcomes: finger contact, object lift, release into goal, simultaneous two-hand tray lift, button compression and drawer translation. The six tasks are distinct physics scenes; they are not waypoint-only demos. Use Results for failure details and Train / compare for a matched task/controller matrix. Training uses successful expert episodes only and contact-hands-v2 checkpoints; v3 checkpoints are incompatible. The learned networks predict 14 arm joint increments. The grip schedule and task phase supervisor are shared across methods, not learned. The supervisor currently uses exact simulated object poses; camera observations are diagnostic, not a vision-driven grasping policy. The native G1 three-finger articulated hands now manipulate through frictional contact. No adhesion, weld or moving free objects during a trial. Grip requires opposing thumb and index/middle contact; lifting and settled release are verified independently. Table height and task geometry change on reset only in this lab. The earlier Studio remains available for live changes and teleop.

CLI qualification:
```
python -m embodiedforge.contact_bench --out runs/contact-test --tasks pick_left pick_right dual_pick tray button drawer --methods classical pose predictive --steps 240
```

Task success is evaluated from simulated object/mechanism state, not reaching a hand target. Qualification runs record failure as failure. See the Contact manipulation qualification workflow and results.json artifact; no performance claim is made without measured results.
