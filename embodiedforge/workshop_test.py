"""Measure real station locomotion. Failed navigation is explicit."""
import argparse,json
from pathlib import Path
import numpy as np
from .workshop import Workshop,STATIONS
def run(out):
    e=Workshop();initial=e.data.qpos[:3].copy()
    # selecting a station must never move the root or any prop.
    q=e.data.qpos.copy();e.select("pick_right");assert np.array_equal(q,e.data.qpos)
    assert len(STATIONS)==6 and all(e.model.body("station_"+k).id>=0 for k in STATIONS)
    assert e.observation(np.zeros(3)).shape==(1,480)
    for _ in range(2500):
        e.step()
        if e.fallen or e.arrived or e.goal is None:break
    result=e.report();result["initial"]=initial.tolist();result["root_displacement_m"]=float(np.linalg.norm(e.data.qpos[:2]-initial[:2]))
    Path(out).parent.mkdir(parents=True,exist_ok=True);Path(out).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="diagnostics"}),flush=True)
    print("First/last locomotion diagnostics",json.dumps(result["diagnostics"][:2]+result["diagnostics"][-2:]),flush=True)
    assert e.ticks>0 and np.isfinite(e.data.qpos).all()
    assert e.arrived=="pick_right" and not e.fallen,"Physical navigation not qualified (see recorded result)"
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="runs/workshop-navigation.json");a=p.parse_args();run(a.out)
