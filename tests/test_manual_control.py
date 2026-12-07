import numpy as np
from embodiedforge.mentor import Mentor,MentorEnv
from embodiedforge.skills import segments

def test_rejected_jog_can_reverse_and_direct_bypasses_prediction(tmp_path,monkeypatch):
    env=MentorEnv();m=Mentor(env,tmp_path/"jogs",3,80,1,1)
    try:
        m.start("press the button");m.take_human();m.set_manual_mode("assisted")
        q=env.data.qpos.copy();tips=m.obs["tips"].copy()
        def reject(*args):return dict(contact=True,score=1.,predicted_error_m=.1)
        monkeypatch.setattr(env,"predict_candidate",reject)
        m.jog(0,0,1);m.advance()
        assert m.stage=="human" and m.jog_steps==0 and np.array_equal(q,env.data.qpos)
        assert np.allclose(m.manual_target,tips)
        m.jog(0,0,-1);assert np.isclose(m.manual_target[0,0],tips[0,0]-.01)
        m.advance();assert m.jog_steps==0
        m.set_manual_mode("direct")
        def unexpected(*args):raise AssertionError("Direct mode must not call prediction")
        monkeypatch.setattr(env,"predict_candidate",unexpected)
        m.joint_jog(0,0,3);m.advance()
        assert env.step_count==1 and m.stage=="human" and len(m.trace)==1
        assert m.trace[-1]["manual_mode"]=="direct"
        assert np.allclose(m.aa[-1][7:],0)
        m.stop_jog();assert m.jog_steps==0 and np.allclose(m.manual_target,m.obs["tips"])
    finally:m.close();env.close()

def test_contact_does_not_lock_manual_control(tmp_path,monkeypatch):
    env=MentorEnv();m=Mentor(env,tmp_path/"contact",3,80,1,1)
    try:
        m.start("press the button");m.take_human();m.set_manual_mode("direct")
        phase=env.phase
        monkeypatch.setattr(env,"table_contact",lambda d:True)
        m.jog(0,2,1);m.advance()
        assert m.stage=="human" and not env.failure and m.jog_steps==9
        assert env.phase==phase and m.manual_contacts==1 and m.trace[-1]["table_contact"]
        m.jog(0,2,-1);m.advance()
        assert env.step_count==2 and m.stage=="human"
        m.finish_demonstration()
        assert m.stage=="review" and not m.pending_review[0]["success"]
        assert not any(s["eligible"] for s in m.pending_review[0]["skills"])
    finally:m.close();env.close()

def test_contact_taints_whole_segment():
    a=np.zeros((2,14));s=np.zeros((2,87))
    trace=[dict(from_phase="close",phase_completed=False,source="human",table_contact=True),
           dict(from_phase="close",phase_completed=True,source="human",table_contact=False)]
    assert not segments(trace,s,a,s)[0]["success"]

def test_stop_is_manual_only_and_assistance_prefix_not_frozen(tmp_path):
    import pytest
    env=MentorEnv();m=Mentor(env,tmp_path/"prefix",3,80,1,1)
    try:
        m.start("move the orange block to the green goal")
        with pytest.raises(ValueError):m.stop_jog()
        assert env.manual_fingers is None
        m.request_help(dict(phase="close",reason="test",hint="test"))
        m.take_human()
        assert m.stage=="assist_replay" and env.manual_fingers is None
        m.advance()
        assert env.manual_fingers is None
    finally:m.close();env.close()

def test_real_manual_recovery_after_prefix(tmp_path,monkeypatch):
    env=MentorEnv();m=Mentor(env,tmp_path/"real-prefix",3,80,1,1)
    try:
        m.start("move the orange block to the green goal")
        m.request_help(dict(phase="approach",reason="test",hint="test"))
        m.take_human()
        for _ in range(80):
            m.advance()
            if m.stage=="human":break
        assert m.stage=="human" and env.phase=="approach"
        assert m.manual_mode=="direct"
        m.set_manual_mode("assisted")
        monkeypatch.setattr(env,"predict_candidate",lambda *args:dict(contact=True,score=1.,predicted_error_m=.1))
        before=env.step_count;m.jog(0,0,1);m.advance()
        assert env.step_count==before and m.jog_steps==0
        m.escape_up(0)
        assert m.manual_mode=="direct" and m.jog_steps==10
        before=env.data.qpos[env.qids].copy()
        m.episode_deadline=env.step_count
        for _ in range(4):m.advance()
        assert m.stage=="human"
        assert np.linalg.norm(env.data.qpos[env.qids][:7]-before[:7])>1e-5
        assert m.manual_deadline>env.step_count
        m.stop_jog();assert m.jog_steps==0
        m.grip(0,True);m.advance()
        assert np.allclose(m.aa[-1],0)
    finally:m.close();env.close()
