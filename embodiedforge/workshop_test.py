"""Measure navigation, facing, actual arm motion and task outcome in one scene."""
import argparse,json
from pathlib import Path
import numpy as np
from .workshop import Workshop,STATIONS,dock,angle
def run(out,route=None,work=False):
    route=route or ["pick_right"]
    e=Workshop();initial=e.data.qpos[:3].copy();rows=[]
    assert len(STATIONS)==6 and all(e.model.body("station_"+k).id>=0 for k in STATIONS)
    assert not any("header_" in e.model.geom(i).name for i in range(e.model.ngeom))
    assert e.observation(np.zeros(3)).shape==(1,480)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    model,data=e.model,e.data
    for task in route:
        q=e.data.qpos.copy();e.select(task);assert np.array_equal(q,e.data.qpos)
        start=e.data.qpos[:3].copy();ticks=e.ticks;travel=e.report()["travelled_m"]
        for _ in range(14500):
            e.step()
            if e.fallen or e.arrived==task or (e.goal is None and e.stage=="idle"):break
        result=e.report()
        yaw_error=abs(angle(e.yaw()-STATIONS[task][2]))
        row=dict(target=task,arrived=e.arrived,fallen=e.fallen,status=e.status,steps=e.ticks-ticks,
            start=start.tolist(),position=e.data.qpos[:3].tolist(),displacement_m=float(np.linalg.norm(e.data.qpos[:2]-start[:2])),
            travelled_m=result["travelled_m"]-travel,simulation_seconds=(e.ticks-ticks)*.02,
            heading_error_deg=float(np.rad2deg(yaw_error)),dock_error_m=float(np.linalg.norm(e.data.qpos[:2]-dock(task))))
        if work and e.arrived==task and not e.fallen:
            arm=e.data.qpos[e.worker.q].copy()
            for _ in range(1801):
                e.step()
                if e.stage=="finished" or e.fallen:break
            row.update(work=e.worker.report(),arm_movement_rad=float(np.linalg.norm(e.data.qpos[e.worker.q]-arm)),fallen=e.fallen)
        rows.append(row);print(json.dumps(row),flush=True)
        path.write_text(json.dumps(dict(route=route,results=rows,initial=initial.tolist(),diagnostics=e.diagnostics),indent=2))
        assert e.model is model and e.data is data,"Scene changed during task switch"
        if e.fallen or e.arrived!=task:break
    assert np.isfinite(e.data.qpos).all()
    assert len(rows)==len(route) and all(r["arrived"]==r["target"] and not r["fallen"] and r["heading_error_deg"]<12 and r["dock_error_m"]<.18 for r in rows),"Navigation/facing not qualified; inspect actual results."
    if work:assert all(r.get("work",{}).get("success") for r in rows),"One or more physical tasks failed; see measured results."
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="runs/workshop-navigation.json")
    p.add_argument("--route",nargs="+",choices=list(STATIONS));p.add_argument("--work",action="store_true");a=p.parse_args();run(a.out,a.route,a.work)
