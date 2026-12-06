import numpy as np
import torch
from embodiedforge.prism import train,Policy,Trial,limits,state
from embodiedforge.prism_methods import choose,COMPARE
from embodiedforge.prism_bench import FastEnv

def test_all_methods_actual_physics():
    e=FastEnv()
    try:
        assert e.renderer is None
        o=e.reset_task("pick_left",.8,0);ss=[];aa=[];nn=[]
        for _ in range(80):
            phase=e.phase
            if phase!="clearance":break
            s=state(e,o);a=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
            e.manual_fingers=a[14:].reshape(2,7);o,hit=e.step_task(a[:14])
            assert not hit
            ss.append(s);aa.append(a);nn.append(state(e,o))
        assert e.phase=="approach"
        r=dict(phase="clearance",s=np.array(ss),a=np.array(aa),next=np.array(nn),human=np.zeros(len(aa),bool),rotation=None,seed=0,profile=0,height=.8,source="test",full=False,origin="approved")
        lo,hi=limits(e);d=train([r],lo,hi,2,extra_methods=("nearest","bc","transformer","act","diffusion"));p=Policy(d)
        for method in COMPARE:
            t=Trial(e,"pick_left",[r],method,20000,.8,2,"clearance",p,"test" if method in ("relative","hybrid","adaptive") else None)
            q=e.data.qpos.copy()
            t.step()
            assert len(t.trace)==1
            assert t.trace[0]["method"]==method
            assert e.step_count==1 or (method=="adaptive" and t.done)
            if e.step_count==1:assert np.isfinite(e.data.qpos).all() and not np.array_equal(q,e.data.qpos)
            if method=="adaptive":assert t.trace[0]["scores"]
        # Relative replay is allowed to settle longer than the recording; no time-exhaustion shortcut.
        t=Trial(e,"pick_left",[r],"relative",20000,.81,100,"clearance",source="test")
        while not t.done:t.step()
        assert t.result["reason"]!="Demonstrated phase exhausted without verified transition"
        o=e.reset_task("pick_left",.8,0);q=e.data.qpos.copy();clock=e.data.time
        a=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
        saved=e.manual_fingers
        choice,name,scores=choose(e,o,[("pose",a)],lo,hi)
        assert np.array_equal(q,e.data.qpos) and e.data.time==clock and e.manual_fingers is saved
        assert len(scores)==1
    finally:e.close()

def test_domains_are_real_and_restored():
    from embodiedforge.prism_domains import scenario
    e=FastEnv()
    try:
        e.reset_task("pick_left",.8,2);p=e.position("orange");bid=e.model.body("orange").id;gid=e.model.geom("orange_geom").id
        mass=float(e.model.body_mass[bid]);fr=float(e.model.geom_friction[gid,0])
        _,d=scenario("pick_left",.8,"shifted");e.reset_task("pick_left",.8,2,domain=d)
        assert np.linalg.norm(e.position("orange")[:2]-p[:2]-np.array([.025,.02]))<.006
        _,d=scenario("pick_left",.8,"heavier");e.reset_task("pick_left",.8,2,domain=d)
        assert np.isclose(e.model.body_mass[bid],1.75*mass)
        _,d=scenario("pick_left",.8,"low_friction");e.reset_task("pick_left",.8,2,domain=d)
        assert np.isclose(e.model.geom_friction[gid,0],.5*fr) and np.isclose(e.model.body_mass[bid],mass)
        e.reset_task("pick_left",.8,2)
        assert np.isclose(e.model.geom_friction[gid,0],fr) and np.allclose(e.position("orange"),p,atol=.006)
    finally:e.close()

def test_no_demo_adaptive_and_probe_physics():
    from embodiedforge.prism_methods import probes
    e=FastEnv()
    try:
        t=Trial(e,"pick_left",[],"adaptive",20000,.8,80,"clearance")
        while not t.done:t.step()
        assert t.result["phase_reached"] and t.result["selected_actions"]
        # This test asserts controller execution, not successful grasping.
        assert all(row["method"]=="adaptive" for row in t.trace)
        o=e.reset_task("pick_left",.8,0)
        for _ in range(80):
            o,_=e.step_task(e.pose_action(o))
            if e.phase!="clearance":break
        assert e.phase=="approach"
        q=e.data.qpos.copy();clock=e.data.time
        a=np.r_[e.pose_action(o),e.finger_targets(o["grip"]).ravel()]
        pp=probes(e,o,a)
        assert pp and all(x.shape==(28,) for _,x in pp)
        lo,hi=limits(e);choose(e,o,pp,lo,hi,explore=True)
        assert np.array_equal(q,e.data.qpos) and e.data.time==clock
    finally:e.close()
