"""Physical integration of existing Teacher and PRISM with docked workshop."""
import numpy as np
import mujoco
from embodiedforge.workshop import Workshop,STATIONS,angle,dock
from embodiedforge.workshop_docked import DockedEnv
from embodiedforge.mentor import Mentor,PROFILES,action
from embodiedforge.mentor_models import state
from embodiedforge.prism import Trial,train,limits,Policy
from embodiedforge.prism_methods import COMPARE

def navigate(e,task):
    before=e.data.qpos.copy();e.select(task);assert np.array_equal(before,e.data.qpos)
    for _ in range(14500):
        e.step()
        if e.stage=="navigate":assert not e.data.eq_active[e.support_id]
        if e.stage=="docked" or e.fallen or e.stage=="idle":break
    assert e.stage=="docked" and e.arrived==task and not e.fallen,e.report()["status"]
    assert e.data.eq_active[e.support_id]
    assert abs(angle(e.yaw()-STATIONS[task][2]))<.15
    assert np.linalg.norm(e.data.qpos[:2]-dock(task))<.16
def test_original_teacher_and_prism_shared_scene(tmp_path):
    e=Workshop(supported=True,teaching_out=tmp_path/"nav");v=DockedEnv(e,render=False)
    assert v.model is e.model and v.data is e.data
    try:
        navigate(e,"pick_right");v.activate("pick_right")
        o=v.reset_task("pick_right",.8,0);root=e.data.qpos[:3].copy();m=e.model;d=e.data
        assert np.allclose(v.world_points(v.tip_positions()),d.site_xpos[v.sites])
        assert state(v,o).shape==(87,)
        ss=[];aa=[];nn=[]
        for _ in range(80):
            if v.phase!="clearance":break
            s=state(v,o);a=v.pose_action(o);f=v.finger_targets(o["grip"]).ravel();o,hit=v.step_task(a)
            if hit:break
            ss.append(s);aa.append(np.r_[a,f]);nn.append(state(v,o))
        assert np.linalg.norm(d.qpos[:3]-root)<.025,"Support drift"
        assert v.phase=="approach" and not v.failure, (v.phase,v.failure,np.linalg.norm(o["targets"]-o["tips"],axis=1))
        r=dict(phase="clearance",s=np.array(ss),a=np.array(aa),next=np.array(nn),human=np.zeros(len(ss),bool),rotation=None,seed=0,profile=0,height=.8,source="fixture",full=False,origin="approved")
        lo,hi=limits(v);checkpoint=train([r],lo,hi,2,extra_methods=("nearest","bc","transformer","act","diffusion"));policy=Policy(checkpoint)
        replay=Trial(v,"pick_right",[r],"recorded",0,.8,80,"clearance",source="fixture")
        while not replay.done:replay.step()
        assert replay.result["success"],replay.result["reason"]
        for method in COMPARE:
            trial=Trial(v,"pick_right",[r],method,20000,.8,2,"clearance",policy,"fixture" if method in ("relative","hybrid","adaptive") else None)
            trial.step();assert trial.trace and trial.trace[0]["method"]==method
            assert np.linalg.norm(d.qpos[:3]-root)<.025
        teacher=Mentor(v,tmp_path/"teacher",3,100,1,1)
        try:
            teacher.start("pick_right");teacher.take_human();teacher.jog(1,2,1);teacher.advance()
            assert teacher.stage=="human" and len(teacher.aa)>0
            teacher.finish_demonstration();assert teacher.stage=="review";teacher.review_demo("discard")
        finally:teacher.close()
        navigate(e,"dual_pick");assert e.model is m and e.data is d
        v.activate("dual_pick");o=v.reset_task("dual_pick",.8,2);assert state(v,o).shape==(87,)
    finally:v.close()

def test_continuous_supported_route(tmp_path):
    e=Workshop(supported=True,teaching_out=tmp_path/"nav");v=DockedEnv(e,render=False)
    model,data=e.model,e.data
    rows=[]
    try:
        for task in ("pick_right","dual_pick","tray","button","drawer","pick_left"):
            ticks=e.ticks;navigate(e,task);v.activate(task);o=v.reset_task(task,.8,2)
            root=e.data.qpos[:3].copy()
            for _ in range(5):
                o,hit=v.step_task(v.pose_action(o))
                if hit:break
            drift=float(np.linalg.norm(e.data.qpos[:3]-root))
            assert drift<.025 and e.data.eq_active[e.support_id]
            assert e.model is model and e.data is data
            rows.append(dict(task=task,simulation_seconds=(e.ticks-ticks)*.02,dock_error_m=float(np.linalg.norm(root[:2]-dock(task))),support_drift_m=drift,phase=v.phase,contact=bool(hit)))
            print(rows[-1],flush=True)
        assert len(rows)==6
    finally:v.close()
