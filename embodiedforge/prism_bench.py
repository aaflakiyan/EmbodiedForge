"""Headless PRISM experiment: train from approved data and verified practice only."""
import argparse,json,time,multiprocessing
from concurrent.futures import ProcessPoolExecutor
from atexit import register
from pathlib import Path
import numpy as np
import torch
from .mentor import MentorEnv
from .prism import load_approved,Trial,train,limits,Policy
from .skills import phases
from .prism_methods import COMPARE
from .prism_domains import SCENARIOS,scenario

class FastEnv(MentorEnv):
    """State-based policy: omit expensive image rendering, retain physical dynamics."""
    def __init__(self):super().__init__(render=False)
    def camera_frames(self):
        return np.zeros((self.size,self.size,3),np.uint8),np.zeros((self.size,self.size),np.float32)

def collect(t):
    start=time.perf_counter()
    while not t.done:t.step()
    t.result["wall_seconds"]=time.perf_counter()-start
    return t.result

_worker_env=None
_worker_records=None
_worker_policy=None
_worker_task=None
def worker_init(task,rs,checkpoint):
    global _worker_env,_worker_records,_worker_policy,_worker_task
    torch.set_num_threads(1)
    _worker_env=FastEnv();register(_worker_env.close)
    _worker_task=task;_worker_records=rs;_worker_policy=Policy(checkpoint) if checkpoint is not None else None
def worker_run(job):
    method,seed,height,steps,scope,source,condition=job
    t=Trial(_worker_env,_worker_task,_worker_records,method,seed,height,steps,scope,_worker_policy,source,condition)
    return collect(t),t.generated

def batches(env,task,rs,checkpoint,jobs,workers):
    if workers==1:
        policy=Policy(checkpoint) if checkpoint is not None else None
        for method,seed,height,steps,scope,source,condition in jobs:
            t=Trial(env,task,rs,method,seed,height,steps,scope,policy,source,condition)
            yield collect(t),t.generated
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                initializer=worker_init,initargs=(task,rs,checkpoint)) as pool:
            yield from pool.map(worker_run,jobs)

def run(folder,out,source=None,scope=None,height=None,variations=5,epochs=40,trials=3,steps=1000,methods=COMPARE,workers=1,conditions=("nominal",)):
    if not methods or not set(methods)<=set(COMPARE) or len(set(methods))!=len(methods):raise ValueError("Invalid comparison methods")
    if not 1<=workers<=8:raise ValueError("Choose 1–8 workers")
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
    if not conditions or len(set(conditions))!=len(conditions):raise ValueError("Invalid conditions")
    for condition in conditions:scenario(task,height,condition)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    e=FastEnv();rows=[];generated=[]
    def record(row,group):
        row["group"]=group;rows.append(row)
        (out/"results.json").write_text(json.dumps(rows,indent=2))
        print(json.dumps({k:v for k,v in row.items() if k not in ("trace","metrics")}),flush=True)
        return row
    try:
        if scope or all(r["full"] for r in pool):
            record(collect(Trial(e,task,rs,"recorded",pool[0]["seed"],height,steps,scope,source=source)),"reproduction")
        start_aug=time.perf_counter()
        jobs=[("relative" if i%2==0 else "adaptive",1000+i,float(np.clip(height+(.0,.01,-.01,.02,-.02)[i%5],.70,.94)),steps,scope,source,"nominal") for i in range(variations)]
        for row,segments in batches(e,task,rs,None,jobs,workers):
            record(row,"augmentation")
            if row["success"]:generated.extend(r for r in segments if scope is None or r["phase"]==scope)
        aug_wall=time.perf_counter()-start_aug
        for i,r in enumerate(generated):
            np.savez_compressed(out/f"variation-{i:03d}.npz",states=r["s"],actions=r["a"],next_states=r["next"],phase=r["phase"],seed=r["seed"],height=r["height"])
        lo,hi=limits(e);start=time.perf_counter();d=train(rs+generated,lo,hi,epochs,extra_methods=tuple(m for m in methods if m in ("nearest","bc","transformer","act","diffusion")));d["task"]=task;policy=Policy(d)
        torch.save(d,out/"prism.pt")
        provenance=dict(task=task,scope=scope,source=source,approved_segments=len(rs),generated_segments=len(generated),
            training_wall_seconds=time.perf_counter()-start,augmentation_wall_seconds=aug_wall,workers=workers,epochs=epochs,
            phases={p:{k:r[k] for k in ("loss","steps","human_steps","approved_segments","generated_segments")} for p,r in d["bank"].items()})
        (out/"training.json").write_text(json.dumps(provenance,indent=2))
        start_eval=time.perf_counter()
        jobs=[(method,20000+i,height,steps,scope,source if method in ("relative","hybrid","adaptive") else None,condition) for condition in conditions for i in range(trials) for method in methods]
        for row,_ in batches(e,task,rs,d,jobs,workers):record(row,"evaluation")
        results={}
        for method in methods:
            rr=[r for r in rows if r["group"]=="evaluation" and r["method"]==method]
            latency=[r["inference_p95_ms"] for r in rr if r["inference_p95_ms"] is not None]
            results[method]=dict(successes=sum(r["success"] for r in rr),trials=len(rr),
                mean_steps=float(np.mean([r["steps"] for r in rr])),
                mean_trial_wall_seconds=float(np.mean([r["wall_seconds"] for r in rr])),
                mean_trial_p95_inference_ms=float(np.mean(latency)) if latency else None,
                by_condition={c:dict(successes=sum(r["success"] for r in rr if r["condition"]==c),trials=sum(r["condition"]==c for r in rr)) for c in conditions})
        provenance["evaluation_wall_seconds"]=time.perf_counter()-start_eval
        (out/"training.json").write_text(json.dumps(provenance,indent=2))
        (out/"summary.json").write_text(json.dumps(results,indent=2))
        return results
    finally:e.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--session",required=True);p.add_argument("--out",required=True)
    p.add_argument("--source");p.add_argument("--scope");p.add_argument("--height",type=float)
    p.add_argument("--variations",type=int,default=5);p.add_argument("--epochs",type=int,default=40);p.add_argument("--trials",type=int,default=3);p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--methods",nargs="+",choices=COMPARE,default=COMPARE)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--conditions",nargs="+",choices=tuple(SCENARIOS),default=("nominal",))
    a=p.parse_args();print(run(a.session,a.out,a.source,a.scope,a.height,a.variations,a.epochs,a.trials,a.steps,a.methods,a.workers,a.conditions))
if __name__=="__main__":main()
