import numpy as np
import pytest
from embodiedforge.mentor import MentorEnv,Mentor,compile_task,capabilities
from embodiedforge.mentor_models import state,physical,fit,Learner

def test_command_validation():
    assert compile_task("press the button")["task"]=="button"
    assert compile_task("carry the tray with both hands")["task"]=="tray"
    with pytest.raises(ValueError):compile_task("make me coffee")

def test_joint_world_action(tmp_path):
    rng=np.random.default_rng(1);episodes=[]
    for i in range(3):
        s=rng.normal(size=(20,87)).astype(np.float32)
        a=rng.uniform(-.03,.03,(20,14)).astype(np.float32)
        nxt=s.copy();nxt[:,28:34]+=.002
        episodes.append(dict(s=s,a=a,next=nxt,success=i!=1))
    m=fit(episodes,1)
    assert m.propose(s[0]).shape==(14,)
    pred,spread=m.predict(s[0],a[0]);assert pred.shape==spread.shape==(14,)
    path=tmp_path/"model.pt";m.save(path);assert np.allclose(Learner.load(path).propose(s[0]),m.propose(s[0]))

def test_actual_state_and_human(tmp_path):
    e=MentorEnv();m=Mentor(e,tmp_path/"session",3,3,1,1)
    try:
        m.start("press the button")
        assert state(e,m.obs).shape==(87,) and capabilities(e,m.obs)["arm_dof"]==14
        m.advance();assert e.step_count==1
        m.take_human();assert m.stage=="human"
        m.jog(0,2,1);m.advance()
        m.resume_practice();assert m.stage=="practice"
        for _ in range(20):
            m.advance()
            if m.stage=="review":m.review_demo("discard")
            if m.stage=="help":break
        assert m.stage=="help" and len(m.practice)==3
        assert not any(r["success"] for r in m.practice)
        assert (m.out/"practice-000.npz").is_file()
        m.take_human();assert m.stage in ("human","assist_replay")
    finally:m.close();e.close()
