import mujoco
import numpy as np
from embodiedforge.hands import HandEnv,TASKS
from embodiedforge.suite import choose_action
from embodiedforge.plans import CONTROLLERS

def test_articulated_hands_no_attachment():
    e=HandEnv()
    try:
        assert e.hand_a.shape==(2,7)
        assert e.model.neq==0
        names=[e.model.actuator(i).name for i in range(e.model.nu)]
        assert not any(n.endswith("_grip") for n in names)
        assert not any("pad_geom" in e.model.geom(i).name for i in range(e.model.ngeom))
        # Close/open actual actuators under dynamics, no object pose writes.
        e.reset_task("pick_left",.8,123)
        before=e.data.qpos[e.hand_q].copy()
        e.command(e.data,np.zeros(14),[1,1])
        for _ in range(100):mujoco.mj_step(e.model,e.data)
        after=e.data.qpos[e.hand_q].copy()
        assert np.linalg.norm(after-before,axis=1).min()>.1
        e.command(e.data,np.zeros(14),[0,0])
        for _ in range(100):mujoco.mj_step(e.model,e.data)
        assert np.linalg.norm(e.data.qpos[e.hand_q]-after,axis=1).min()>.1
    finally:e.close()

def test_all_hand_tasks_and_prediction():
    e=HandEnv()
    try:
        for task in TASKS:
            o=e.reset_task(task,.8,123)
            assert o["finger_q"].shape==(2,7) and o["finger_force"].shape==(2,3)
            assert not np.any(o["secure_grasp"])
            assert np.isfinite(o["features"]).all()
            q=e.data.qpos.copy();t=e.data.time
            a,info=choose_action(e,o,CONTROLLERS["predictive"],{})
            assert np.array_equal(q,e.data.qpos) and e.data.time==t
            assert np.isfinite(a).all()
            e.step_task(np.zeros(14))
            assert e.step_count==1 and not e.done
    finally:e.close()

def test_lifting_requires_opposing_fingers():
    e=HandEnv()
    try:
        e.reset_task("pick_left",.8,123)
        e.phase="close";e.grasp_streak=0
        # Open fingers cannot meet the opposing-contact gate merely by requesting a grasp.
        e.manual_grip=np.zeros(2)
        e.step_task(np.zeros(14))
        assert e.phase=="close" and not e.lifted[0] and not e.secure_seen[0]
    finally:e.close()
