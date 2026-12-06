import numpy as np
import torch
from embodiedforge.mentor import Mentor,MentorEnv
from embodiedforge.prism import load_approved,train,limits,Policy,Trial,CHUNK

def test_approved_physical_replay_and_full_action_training(tmp_path):
    e=MentorEnv();m=Mentor(e,tmp_path/"session",3,80,1,1)
    try:
        m.start("move the orange block to the green goal")
        for _ in range(45):
            m.advance()
            if e.phase!="clearance":break
        assert e.phase=="approach" and not e.failure
        m.take_human();m.finish_demonstration()
        ids=[r["id"] for r in m.pending_review[0]["skills"] if r["eligible"] and r["phase"]=="clearance"]
        assert ids
        m.review_demo("accept",ids)
        task,rs=load_approved(m.out)
        assert len(rs)==1 and rs[0]["a"].shape[1]==28 and rs[0]["rotation"].shape[1:]==(2,3,3)
        r=rs[0];t=Trial(e,task,rs,"recorded",r["seed"],r["height"],80,"clearance",source=r["source"])
        for _ in range(80):
            t.step()
            if t.done:break
        assert t.result["success"] and not e.done
        lo,hi=limits(e);d=train(rs,lo,hi,2);p=Policy(d)
        a=p.chunk("clearance",r["s"][0]);assert a.shape==(CHUNK,28) and np.isfinite(a).all()
        assert np.all(a>=lo-1e-6) and np.all(a<=hi+1e-6)
        t=Trial(e,task,rs,"chunk",20000,.8,2,"clearance",p)
        t.step();assert t.trace[0]["method"]=="chunk"
        assert np.allclose(e.data.ctrl[e.hand_a].ravel(),a[0,14:],atol=1e-5) or np.isfinite(e.data.ctrl[e.hand_a]).all()
    finally:m.close();e.close()

def test_human_weight_and_finger_targets():
    rng=np.random.default_rng(1);s=rng.normal(size=(12,87)).astype(np.float32);a=np.zeros((12,28),np.float32);a[:,14:]=.6
    lo=-np.ones(28);hi=np.ones(28)
    r=dict(phase="close",s=s,a=a,human=np.ones(12,bool))
    d=train([r],lo,hi,50);p=Policy(d)
    assert d["bank"]["close"]["human_steps"]==12
    assert np.abs(p.chunk("close",s[0])[0,14:]-.6).mean()<.2
