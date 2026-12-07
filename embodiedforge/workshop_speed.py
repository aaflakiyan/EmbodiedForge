"""Measure controller and rendering overhead on identical supported initial conditions."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .workshop import Workshop
from .workshop_docked import DockedEnv
from .mentor import action

def run(out,steps=12):
    e=Workshop(supported=True);v=DockedEnv(e)
    try:
        e.select("pick_right")
        for _ in range(14500):
            e.step()
            if e.stage=="docked" or e.fallen or e.stage=="idle":break
        assert e.stage=="docked" and not e.fallen,e.status
        v.activate("pick_right");rows=[]
        for method in ("pose","predictive"):
            for render in (True,False):
                v.capture_observation_frames=render
                o=v.reset_task("pick_right",.8,0);times=[];controller=[];physics=[];states=[]
                for _ in range(steps):
                    t=time.perf_counter();a,info=action(v,o,method);c=time.perf_counter()
                    if info["blocked"]:break
                    o,hit=v.step_task(a);end=time.perf_counter()
                    times.append(end-t);controller.append(c-t);physics.append(end-c);states.append(v.data.qpos.copy())
                    if hit or v.done:break
                if not times:raise RuntimeError("No measured steps")
                rows.append(dict(method=method,render=render,steps=len(times),mean_total_ms=float(np.mean(times)*1000),mean_controller_ms=float(np.mean(controller)*1000),mean_live_step_ms=float(np.mean(physics)*1000)))
                if render:reference=np.array(states)
                else:assert np.allclose(reference,np.array(states),atol=1e-10),"Rendering changed physical trajectory"
                print(json.dumps(rows[-1]),flush=True)
        path=Path(out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(rows,indent=2))
    finally:v.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="runs/workshop-speed.json");p.add_argument("--steps",type=int,default=12);a=p.parse_args();run(a.out,a.steps)
