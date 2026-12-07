import numpy as np
import pytest
from embodiedforge.demo_review import select,full_eligible,options
from embodiedforge.mentor import Mentor,MentorEnv

def test_selective_approval():
    records=[dict(phase="approach",success=True,human=False,steps=3),dict(phase="close",success=True,human=True,steps=4),dict(phase="lift",success=False,human=True,steps=2)]
    assert select(records,[1])==[records[1]]
    for ids in ([],[2],[1,1],[99]):
        with pytest.raises(ValueError):select(records,ids)
    assert not full_eligible({"success":False},records,[0,1])
    assert not full_eligible({"success":True},records[:2],[1])
    assert full_eligible({"success":True},records[:2],[0,1])

def test_actual_review_excludes_and_retries(tmp_path):
    e=MentorEnv();m=Mentor(e,tmp_path/"review",3,30,1,1)
    try:
        m.start("press the button")
        m.take_human();seed=m.seed;profile=m.profile
        m.finish_demonstration()
        assert m.stage=="review" and not m.episodes and not m.skill_records
        with pytest.raises(ValueError):m.review_demo("accept",[0])
        m.review_demo("redo")
        assert m.stage=="human" and m.seed==seed and m.profile==profile
        assert m.practice[0]["review"]["status"]=="rejected"
        assert not m.episodes and not m.skill_records
        m.finish_demonstration();m.review_demo("discard")
        assert not m.episodes and not m.skill_records
        assert len(m.practice)==2
    finally:m.close();e.close()

def test_real_completed_prefix_can_be_approved(tmp_path):
    e=MentorEnv();m=Mentor(e,tmp_path/"partial",3,80,1,1)
    try:
        m.start("move the orange block to the green goal")
        for _ in range(45):
            m.advance()
            if e.phase!="clearance":break
        assert e.phase=="approach" and not e.failure
        m.take_human();m.finish_demonstration()
        assert m.stage=="review" and not m.skill_records
        row,records,_=m.pending_review
        ids=[s["id"] for s in row["skills"] if s["phase"]=="clearance" and s["eligible"]]
        assert len(ids)==1
        m.review_demo("accept",ids)
        assert len(m.skill_records)==1 and m.skill_records[0]["phase"]=="clearance"
        assert not m.episodes and not m.practice[0]["review"]["full_training"]
        assert (m.out/"practice-000.review.json").is_file()
    finally:m.close();e.close()
