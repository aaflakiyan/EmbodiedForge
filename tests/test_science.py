import numpy as np
from embodiedforge.science import AdaptiveEnv,control
from embodiedforge.adaptive_run import rollout

def test_live_intervention_keeps_robot_state():
    env=AdaptiveEnv()
    try:
        obs=env.reset_task("reach",.8,3)
        q=env.data.qpos[env.qids].copy();t=env.data.time
        obs=env.retarget(height=.85,x=.40,shift=.03)
        assert np.allclose(env.data.qpos[env.qids],q) and env.data.time==t
        assert obs["valid"] and env.events[-1]["event"]=="geometry"
        before=env.data.qpos.copy()
        a,info=control(env,obs,"predictive")
        assert np.array_equal(before,env.data.qpos)
        assert a.shape==(14,) and len(info["scores"])==3
        obs=env.retask("push")
        assert env.block_position()[0]<.6 and obs["valid"]
        assert np.allclose(env.data.qpos[env.qids],q) and env.data.time==t
        assert env.stage=="approach"
        env.change_goal(.52,.20)
        assert np.allclose(env.goal,[.52,.20])
        obs,_=env.step_task(np.zeros(14))
        assert np.isfinite(obs["features"]).all()
    finally:env.close()
