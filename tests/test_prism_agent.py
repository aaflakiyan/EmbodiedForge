import json
import pytest
from embodiedforge.prism_agent import Agent,parse_proposal
from embodiedforge.prism_recipe import Recipe
from embodiedforge.prism_program import Rule

def row():
    return dict(condition="nominal",seed=1,success=False,phase="engage",reason="all candidates predict table contact",
        steps=20,prediction_calls=40,verified_segments=["clearance","approach"],trace=[dict(scores=[dict(name="base",contact=True,score=.1)])])

def test_agent_program_and_model_validation():
    b=Recipe();h,g=Agent().propose("pick_left",None,b,[row()],[],{b})
    assert g.geometry_candidates
    h,r=Agent().propose("pick_left",None,b,[row()],[],{b,g})
    assert r.rules and all(x.trigger=="blocked" for x in r.rules)
    assert Recipe(**json.loads(json.dumps(r.config())))==r
    prompt=[]
    def fake(d):
        prompt.append(d)
        return json.dumps(dict(hypothesis="Test primary candidate first",recipe=dict(fast_clearance=True)))
    h,p=Agent("model",transport=fake).propose("pick_left","clearance",b,[row()],[],{b})
    assert p.fast_clearance and "holdout" not in prompt[0] and "trace" not in prompt[0]["development"][0]
    for bad in ({"recipe":{"arm_scale":5},"hypothesis":"bad"},{"recipe":{"rules":[dict(phase="lift",trigger="blocked",op="partial_open",amount=.3)]},"hypothesis":"bad"},
                {"recipe":{"rules":[dict(phase="engage",trigger="blocked",op="offset",axis=2,amount=-.01)]},"hypothesis":"bad"},
                {"recipe":{"python":"import os"},"hypothesis":"bad"},{"recipe":{},"hypothesis":"repeat"}):
        with pytest.raises((ValueError,TypeError)):parse_proposal(json.dumps(bad),{b})
def test_program_candidates_do_not_write_live_state():
    import numpy as np
    from embodiedforge.prism_bench import FastEnv
    from embodiedforge.prism_program import candidates
    from embodiedforge.prism import limits
    from embodiedforge.prism_methods import choose
    e=FastEnv()
    try:
        o=e.reset_task("pick_left",.8,9)
        base=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
        rule=Rule("clearance","blocked","offset",2,.02)
        q=e.data.qpos.copy();clock=e.data.time
        assert not candidates(e,o,base,(rule,),False)
        c=candidates(e,o,base,(rule,),False,blocked=True)
        assert len(c)==1 and c[0][1].shape==(28,)
        lo,hi=limits(e);choose(e,o,c,lo,hi)
        assert np.array_equal(e.data.qpos,q) and e.data.time==clock
    finally:e.close()

def test_blocked_rule_recovery_uses_real_physics(monkeypatch):
    import numpy as np
    import embodiedforge.prism as prism
    from embodiedforge.prism_bench import FastEnv
    e=FastEnv()
    try:
        # Force a primary rejection to exercise recovery, but retain real
        # MuJoCo prediction and actual integration for the alternative.
        original=prism.choose
        def reject_primary(env,o,c,lo,hi,*args,**kwargs):
            if not c[0][0].startswith("agent rule"):
                return None,"fixture rejection",[dict(name=c[0][0],contact=True,score=1.)]
            return original(env,o,c,lo,hi,*args,**kwargs)
        monkeypatch.setattr(prism,"choose",reject_primary)
        recipe=Recipe(rules=(Rule("clearance","blocked","offset",2,.02),))
        t=prism.Trial(e,"pick_left",[],"adaptive",201000,.8,8,"clearance",recipe=recipe)
        time=e.data.time
        t.step()
        assert e.step_count==1 and e.data.time>time and not t.done
        assert t.trace[-1]["selected"].startswith("agent rule") and t.recovery_actions==1
        assert e.phase=="clearance"
    finally:e.close()
