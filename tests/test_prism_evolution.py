import pytest
from embodiedforge.prism_recipe import Recipe,variants
from embodiedforge.prism_evolution_metrics import gate,rank,summarize

def row(seed,success,calls=100,contact=False,condition="nominal"):
    return dict(seed=seed,condition=condition,success=success,trace=[dict(contact=contact)],verified_segments=["clearance"] if success else [],phase="clearance",prediction_calls=calls,steps=20,wall_seconds=1.)
def test_promotion_gate():
    b=[row(1,True),row(2,False)]
    assert gate(b,[row(1,True),row(2,True)])[0]
    assert not gate(b,[row(1,False),row(2,True)])[0]
    assert not gate(b,[row(1,True,10,True),row(2,True)])[0]
    assert gate(b,[row(1,True,79),row(2,False)])[0]
    assert not gate([row(1,False)],[row(1,False,1)])[0]
    with pytest.raises(ValueError):gate(b,[row(3,True)])
    with pytest.raises(ValueError):gate(b,[row(1,True),row(1,True)])
def test_failure_directed_recipes():
    r=Recipe()
    assert variants(r,"close")[0][1].geometry_candidates
    assert any(x.stall_intervals==6 for _,x in variants(r,"close"))
    assert variants(r,"approach")[0][1].geometry_candidates
    assert any(x.approach_lift_m==.035 for _,x in variants(r,"approach"))
    assert variants(r,None)[0][1].fast_clearance
    with pytest.raises(ValueError):Recipe(stall_intervals=0)
    with pytest.raises(ValueError):Recipe(probe_slack=float("nan"))
    with pytest.raises(ValueError):Recipe(arm_scale=99)
    with pytest.raises(ValueError):Recipe(approach_lift_m=.5)
def test_physics_fast_clearance():
    from embodiedforge.prism import Trial
    from embodiedforge.prism_bench import FastEnv,collect
    e=FastEnv()
    try:
        for r in (Recipe(),Recipe(fast_clearance=True)):
            t=Trial(e,"pick_left",[],"adaptive",200000,.8,100,"clearance",recipe=r)
            result=collect(t)
            assert result["success"],result["reason"]
            assert result["prediction_calls"]==sum(len(x["scores"]) for x in result["trace"])
            if r.fast_clearance:fast=result
            else:base=result
        assert fast["prediction_calls"]<base["prediction_calls"]
        assert not any(t["contact"] for t in fast["trace"])
    finally:e.close()

def test_recipe_preserves_verifier_targets():
    import numpy as np
    from embodiedforge.prism import Trial
    from embodiedforge.prism_bench import FastEnv
    e=FastEnv()
    try:
        a=Trial(e,"pick_left",[],"adaptive",200000,.8,100,recipe=Recipe())
        original=a.o["targets"].copy()
        b=Trial(e,"pick_left",[],"adaptive",200000,.8,100,recipe=Recipe(arm_scale=.7,approach_lift_m=.035,wrist_pitch_deg=12.))
        assert np.array_equal(b.o["targets"],original) and b.profile==0
        # Keep fixed phase targets even when the candidate chooses different IK inputs.
        e.phase="approach";b.o=e.observe();o=b.o["targets"].copy();b.step()
        assert e.profile["clearance"]==.20 and e.profile["approach"]==.075
        if e.phase=="approach":assert np.allclose(e.desired()[0],o,atol=.005)
    finally:e.close()
