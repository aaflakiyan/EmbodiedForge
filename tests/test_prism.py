import numpy as np
import torch
from embodiedforge.mentor import Mentor,MentorEnv
from embodiedforge.prism import load_approved,train,limits,Policy,Trial,CHUNK

def test_approved_physical_replay_and_full_action_training(tmp_path):
    e=MentorEnv();m=Mentor(e,tmp_path/"session",3,80,1,1)
    try:
        m.start("move the orange block to the green goal")
        m.take_human();m.grip(0,False);m.advance();m.stop_jog();m.resume_practice()
        for _ in range(60):
            m.advance()
            if e.phase!="clearance":break
        assert e.phase=="approach" and not e.failure
        m.take_human();m.finish_demonstration()
        ids=[r["id"] for r in m.pending_review[0]["skills"] if r["eligible"] and r["phase"]=="clearance"]
        assert ids
        m.review_demo("accept",ids)
        task,rs=load_approved(m.out)
        assert len(rs)==1 and rs[0]["a"].shape[1]==28 and rs[0]["rotation"].shape[1:]==(2,3,3)
        assert rs[0]["human"].sum()>=1
        r=rs[0];t=Trial(e,task,rs,"recorded",r["seed"],r["height"],80,"clearance",source=r["source"])
        for _ in range(80):
            t.step()
            if t.done:break
        assert t.result["success"] and not e.done
        lo,hi=limits(e);d=train(rs,lo,hi,2);p=Policy(d)
        a=p.chunk("clearance",r["s"][0]);assert a.shape==(CHUNK,28) and np.isfinite(a).all()
        assert np.all(a>=lo-1e-6) and np.all(a<=hi+1e-6)
        t=Trial(e,task,rs,"chunk",20000,.8,2,"clearance",p)
        from embodiedforge.mentor_models import state
        expected=p.chunk("clearance",state(e,t.o))[0,14:]
        t.step();assert t.trace[0]["method"]=="chunk"
        assert np.allclose(e.data.ctrl[e.hand_a].ravel(),expected,atol=1e-5)
    finally:m.close();e.close()

def test_human_weight_and_finger_targets():
    rng=np.random.default_rng(1);s=rng.normal(size=(12,87)).astype(np.float32);a=np.zeros((12,28),np.float32);a[:,14:]=.6
    lo=-np.ones(28);hi=np.ones(28)
    r=dict(phase="close",s=s,a=a,human=np.ones(12,bool))
    d=train([r],lo,hi,50);p=Policy(d)
    assert d["bank"]["close"]["human_steps"]==12
    assert np.abs(p.chunk("close",s[0])[0,14:]-.6).mean()<.2

def test_phase_snapshot_isolation(tmp_path):
    from embodiedforge.prism_context import capture,restore
    from embodiedforge.prism_bench import FastEnv
    from embodiedforge.prism import state
    import pytest
    e=FastEnv()
    try:
        o=e.reset_task("pick_left",.8,0)
        for _ in range(100):
            o,_=e.step_task(e.pose_action(o))
            if e.phase!="clearance":break
        assert e.phase=="approach"
        x,meta=capture(e);before=state(e,o);count=e.step_count
        e.reset_task("pick_left",.8,0)
        restored=restore(e,x,meta)
        assert e.phase=="approach" and e.step_count==count
        assert np.allclose(state(e,restored),before,atol=1e-4)
        with pytest.raises(ValueError):restore(e,x,meta)
    finally:e.close()
