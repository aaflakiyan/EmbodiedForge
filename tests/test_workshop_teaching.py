import numpy as np
from embodiedforge.workshop import Workshop

def test_review_gate_and_real_action_recording(tmp_path):
    e=Workshop(teaching_out=tmp_path)
    # Docking is separately qualified. Here begin a labelled fixture at reset,
    # testing the recording pipeline with actual physics, not successful manipulation.
    from embodiedforge.workshop import STATIONS,point
    e.active_task="pick_left";e.stage="working"
    e.worker.start(e.active_task,STATIONS[e.active_task],point);e.work_gains(True);e.teaching.arrive()
    e.take_human();e.worker.jog(0,2,1)
    e.step()
    assert len(e.teaching.trace)==1 and e.teaching.trace[0]["a"].shape==(28,)
    e.worker.freeze();e.stage="finished";e.teaching.finish("Test manual attempt")
    assert e.teaching.pending is not None and not e.teaching.approved
    e.teaching.review("discard")
    assert not e.teaching.approved
    e.teaching.retry()
    assert e.stage=="working" and e.teaching.trace==[]
