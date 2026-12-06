"""Measure real sequential station navigation without resetting the robot."""
import argparse,json
from pathlib import Path
import numpy as np
from .workshop import Workshop,STATIONS
def run(out,route=None):
    route=route or ["pick_right"]
    e=Workshop();initial=e.data.qpos[:3].copy();rows=[]
    assert len(STATIONS)==6 and all(e.model.body("station_"+k).id>=0 for k in STATIONS)
    assert e.observation(np.zeros(3)).shape==(1,480)
    path=Path(out);path.parent.mkdir(parents=True,exist_ok=True)
    for task in route:
        q=e.data.qpos.copy();e.select(task);assert np.array_equal(q,e.data.qpos)
        start=e.data.qpos[:3].copy();ticks=e.ticks;travel=e.report()["travelled_m"]
        for _ in range(2500):
            e.step()
            if e.fallen or e.arrived or e.goal is None:break
        result=e.report()
        row=dict(target=task,arrived=e.arrived,fallen=e.fallen,status=e.status,steps=e.ticks-ticks,
            start=start.tolist(),position=e.data.qpos[:3].tolist(),displacement_m=float(np.linalg.norm(e.data.qpos[:2]-start[:2])),
            travelled_m=result["travelled_m"]-travel,simulation_seconds=(e.ticks-ticks)*.02)
        rows.append(row);print(json.dumps(row),flush=True)
        path.write_text(json.dumps(dict(route=route,results=rows,initial=initial.tolist(),diagnostics=e.diagnostics),indent=2))
        if e.fallen or e.arrived!=task:break
    assert np.isfinite(e.data.qpos).all()
    assert len(rows)==len(route) and all(r["arrived"]==r["target"] and not r["fallen"] for r in rows),"One or more station transfers failed; see measured results."
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="runs/workshop-navigation.json")
    p.add_argument("--route",nargs="+",choices=list(STATIONS));a=p.parse_args();run(a.out,a.route)
