import numpy as np
from embodiedforge.prism_bench import FastEnv
from embodiedforge.prism import Trial,limits
from embodiedforge.prism_geometry import geometry_candidates
from embodiedforge.prism_methods import choose
from embodiedforge.prism_recipe import Recipe

def test_geometry_only_changes_candidate_actions():
    e=FastEnv()
    try:
        t=Trial(e,"pick_left",[],"adaptive",410001,.8,100,recipe=Recipe(geometry_candidates=True))
        while e.phase=="clearance" and not t.done:t.step()
        assert e.phase=="approach"
        o=t.o;before=e.data.qpos.copy();time=e.data.time;targets=o["targets"].copy()
        a=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
        c=geometry_candidates(e,o,a)
        assert len(c)==3 and all(np.isfinite(x).all() and x.shape==(28,) for _,x in c)
        lo,hi=limits(e);_,_,scores=choose(e,o,c,lo,hi)
        assert all("table_links" in x for x in scores)
        assert np.array_equal(e.data.qpos,before) and e.data.time==time and np.array_equal(o["targets"],targets)
        t.step();assert e.data.time>time or t.done
    finally:e.close()

def test_preshape_geometry_is_only_candidate_side():
    from embodiedforge.prism_geometry import preshape_candidates,finger_table_distance
    e=FastEnv()
    try:
        trial=Trial(e,"pick_left",[],"adaptive",411000,.8,100,recipe=Recipe())
        while e.phase=="clearance" and not trial.done:trial.step()
        assert e.phase=="approach"
        o=trial.o;before=e.data.qpos.copy();time=e.data.time
        base=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
        c=preshape_candidates(e,o,base);assert len(c)==4
        assert np.isfinite(finger_table_distance(e,e.data))
        lo,hi=limits(e);_,_,scores=choose(e,o,c,lo,hi,clearance_margin=True)
        assert all(np.isfinite(x["finger_table_distance_m"]) for x in scores)
        assert np.array_equal(e.data.qpos,before) and e.data.time==time
    finally:e.close()
