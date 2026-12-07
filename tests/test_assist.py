import numpy as np
from embodiedforge.suite import SuiteEnv
from embodiedforge.plans import PRESETS
from embodiedforge.assist import Recovery,jog_action
from embodiedforge.guidance import project

def test_teleop_recovery_and_projection():
    e=SuiteEnv()
    try:
        o=e.reset_plan(PRESETS["reach"],.8,123)
        q=e.data.qpos.copy();t=e.data.time
        targets=o["tips"].copy();targets[0,2]+=.01
        a,info=jog_action(e,o,targets)
        assert a.shape==(14,) and np.isfinite(a).all() and np.max(np.abs(a))<=.035001
        assert np.array_equal(q,e.data.qpos) and e.data.time==t
        for name in ("overhead","torso_view","left_wrist_view","right_wrist_view"):
            cid=e.model.camera(name).id
            p=e.data.cam_xpos[cid]-e.data.cam_xmat[cid].reshape(3,3)[:,2]*.3
            uv,valid=project(e.model,e.data,name,[p],192,192)
            assert valid[0] and np.allclose(uv[0],[96,96])
        original=e.plan.copy();r=Recovery()
        assert r.start(e,o,"test")
        assert e.plan==original and np.array_equal(q,e.data.qpos) and e.data.time==t
        a,info=r.action(e,o,{},{});assert a.shape==(14,) and info["selected"].startswith("recovery")
        assert r.start(e,o,"test") and r.start(e,o,"test") and not r.start(e,o,"test")
        e.reset_plan(PRESETS["push"],.8,123)
        e.stage="push";e.request_height(.84)
        assert e.stage=="approach_high"
        e.prepare_step()
        assert .8<e.height<=.802001
    finally:e.close()
