import numpy as np
import pytest
from embodiedforge.plans import PRESETS,CONTROLLERS,validate_plan,validate_controller,randomise_plan
from embodiedforge.suite import SuiteEnv,choose_action

def test_task_and_controller_schema():
    for p in PRESETS.values():assert validate_plan(p)["stages"]
    for c in CONTROLLERS.values():assert validate_controller(c)["sources"]
    with pytest.raises(ValueError):validate_controller(dict(sources=["dls","pose"],strategy="direct",horizon=1,guard=False))
    with pytest.raises(ValueError):validate_plan(dict(name="bad",stages=[]))

def test_suite_live_changes_and_combinations():
    env=SuiteEnv()
    try:
        obs=env.reset_plan(PRESETS["reach"],.80,123)
        q=env.data.qpos[env.qids].copy();t=env.data.time
        obs=env.switch_plan(PRESETS["sort"])
        assert env.task=="push" and obs["valid"] and env.block_active
        assert np.allclose(q,env.data.qpos[env.qids]) and env.data.time==t
        p=env.block_position().copy();env.index=1;obs=env.activate()
        assert np.array_equal(p,env.block_position())
        before=env.data.qpos.copy()
        a,info=choose_action(env,obs,CONTROLLERS["predictive"],{})
        assert np.array_equal(before,env.data.qpos) and len(info["scores"])==3
        assert np.isfinite(a).all()
        env.request_height(.84);env.height_tick()
        assert env.height<=.802001 and env.data.time==t
        env.reset_plan(PRESETS["asymmetric"],.80,123)
        obs=env.shift_targets(.01,0,0)
        assert obs["valid"]
    finally:env.close()

def test_seeded_task_variation():
    p=PRESETS["compose"]
    assert randomise_plan(p,42)==randomise_plan(p,42)
    assert randomise_plan(p,42)!=randomise_plan(p,43)
    assert randomise_plan(p,42,0)==validate_plan(p)
