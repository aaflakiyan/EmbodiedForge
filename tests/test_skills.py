import numpy as np
from embodiedforge.skills import segments,competency,bottleneck,fit_bank,SkillBank
from embodiedforge.mentor import MentorEnv
from embodiedforge.skill_player import Replay

def test_phase_data_and_held_out_bank(tmp_path):
    rng=np.random.default_rng(8);records=[]
    for i in range(3):
        s=rng.normal(size=(6,87)).astype(np.float32);a=np.zeros((6,14),np.float32);n=s.copy()
        trace=[dict(from_phase="approach",phase_completed=j==2,source="pose") for j in range(3)]
        trace += [dict(from_phase="engage",phase_completed=False,source="human" if i==2 else "pose") for j in range(3)]
        records.extend(segments(trace,s,a,n))
    rows={r["phase"]:r for r in competency("pick_left",records)}
    assert rows["approach"]["successes"]==3 and rows["engage"]["attempts"]==2
    assert rows["engage"]["assisted_attempts"]==1 and rows["lift"]["status"]=="unattempted"
    assert bottleneck("pick_left",records)=="engage"
    bank=fit_bank("pick_left",records,1,0)
    assert list(bank.models)==["approach"]
    p=tmp_path/"skills.pt";bank.save(p)
    restored=SkillBank.load(p,"pick_left")
    assert np.allclose(restored.get("approach").propose(s[0]),bank.get("approach").propose(s[0]))
    env=MentorEnv()
    try:
        r=Replay(env,"pick_left");r.load(p);r.reset("learned",.8,20000,3);r.step()
        assert r.finished and r.reason=="No learned model for clearance" and not r.rows[-1]["success"]
        r.reset("hybrid",.8,20000,1);r.step()
        assert r.finished and r.trace[0]["effective_method"]=="predictive"
    finally:env.close()
