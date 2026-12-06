"""Headless PRISM experiment: train from approved data and verified practice only."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from .mentor import MentorEnv
from .prism import load_approved,Trial,train,limits,Policy
from .skills import phases
from .prism_methods import COMPARE

class FastEnv(MentorEnv):
    """State-based policy: omit expensive image rendering, retain physical dynamics."""
    def camera_frames(self):
        return np.zeros((self.size,self.size,3),np.uint8),np.zeros((self.size,self.size),np.float32)

def collect(t):
    start=time.perf_counter()
    while not t.done:t.step()
    t.result["wall_seconds"]=time.perf_counter()-start
    return t.result

def run(folder,out,source=None,scope=None,height=None,variations=5,epochs=40,trials=3,steps=1000,methods=COMPARE):
    if not methods or not set(methods)<=set(COMPARE):raise ValueError("Invalid comparison methods")
    task,rs=load_approved(folder)
    if not rs:raise ValueError("No approved demonstrations")
    if source is None:source=rs[-1]["source"]
    pool=[r for r in rs if r["source"]==source]
    if not pool:raise ValueError("Unknown recording")
    if scope is not None and scope not in phases(task):raise ValueError("Unknown phase")
    if height is None:
        height=pool[0]["height"]
        if height is None:raise ValueError("Old recording lacks height; specify --height in metres")
    if not .70<=height<=.94 or not 0<=variations<=100 or not 1<=epochs<=300 or not 1<=trials<=100 or not 1<=steps<=5000:raise ValueError("Invalid experiment budget")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    e=FastEnv();rows=[];generated=[]
    def record(t,group):
        row=collect(t);row["group"]=group;rows.append(row)
        (out/"results.json").write_text(json.dumps(rows,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k not in ("trace","metrics")}),flush=True)
        return row
    try:
        if scope or all(r["full"] for r in pool):
            record(Trial(e,task,rs,"recorded",pool[0]["seed"],height,steps,scope,source=source),"reproduction")
        for i in range(variations):
            # Seeds used for augmentation and evaluation are disjoint.
            t=Trial(e,task,rs,"relative",1000+i,float(np.clip(height+(.0,.01,-.01,.02,-.02)[i%5],.70,.94)),steps,scope,source=source)
            row=record(t,"augmentation")
            if row["success"]:
                generated.extend(r for r in t.generated if scope is None or r["phase"]==scope)
        for i,r in enumerate(generated):
            np.savez_compressed(out/f"variation-{i:03d}.npz",states=r["s"],actions=r["a"],next_states=r["next"],phase=r["phase"],seed=r["seed"],height=r["height"])
        lo,hi=limits(e);start=time.perf_counter();d=train(rs+generated,lo,hi,epochs,extra_methods=tuple(m for m in methods if m in ("nearest","bc","transformer","diffusion")));d["task"]=task;policy=Policy(d)
        torch.save(d,out/"prism.pt")
        provenance=dict(task=task,scope=scope,source=source,approved_segments=len(rs),generated_segments=len(generated),
            training_wall_seconds=time.perf_counter()-start,epochs=epochs,
            phases={p:{k:r[k] for k in ("loss","steps","human_steps","approved_segments","generated_segments")} for p,r in d["bank"].items()})
        (out/"training.json").write_text(json.dumps(provenance,indent=2))
        for i in range(trials):
            for method in methods:
                record(Trial(e,task,rs,method,20000+i,height,steps,scope,policy,source if method in ("relative","hybrid","adaptive") else None),"evaluation")
        results={m:dict(successes=sum(r["success"] for r in rows if r["group"]=="evaluation" and r["method"]==m),trials=trials) for m in methods}
        (out/"summary.json").write_text(json.dumps(results,indent=2))
        return results
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--session",required=True);p.add_argument("--out",required=True)
    p.add_argument("--source");p.add_argument("--scope");p.add_argument("--height",type=float)
    p.add_argument("--variations",type=int,default=5);p.add_argument("--epochs",type=int,default=40);p.add_argument("--trials",type=int,default=3);p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--methods",nargs="+",choices=COMPARE,default=COMPARE)
    a=p.parse_args();print(run(a.session,a.out,a.source,a.scope,a.height,a.variations,a.epochs,a.trials,a.steps,a.methods))
if __name__=="__main__":main()
