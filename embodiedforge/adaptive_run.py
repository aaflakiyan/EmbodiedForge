"""Versioned, matched-seed adaptation experiment with live training previews."""
import argparse,json,csv,time
from .evidence import write_report
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .science import AdaptiveEnv, TASKS, control
from .lab import METHODS, train_model, save_model, load_model

PROTOCOL="adaptive-v2"
def emit(kind,**kw):print(json.dumps({"kind":kind,**kw}),flush=True)
def snapshot(env,stage):
    emit("frame",stage=stage,qpos=env.data.qpos.tolist(),qvel=env.data.qvel.tolist(),
         ctrl=env.data.ctrl.tolist(),mocap=env.data.mocap_pos.tolist(),time=float(env.data.time),
         height=env.height,task=env.task,phase=env.stage,error=env.error())

def rollout(env,task,height,seed,method,model,steps,disturbance="none",preview=False,tag=""):
    obs=env.reset_task(task,height,seed)
    if model is not None and hasattr(model,"reset_rng"):model.reset_rng(seed)
    states=[];actions=[];trace=[];choices=Counter();lat=[];collision=False;changed=False
    recovery_step=None;event_step=max(1,steps//3)
    for i in range(steps):
        if disturbance!="none" and i==event_step:
            if disturbance=="height":obs=env.retarget(height=min(.94,height+.10))
            elif disturbance=="target":obs=env.retarget(x=.42,shift=.045) if task=="reach" else env.change_goal(.53,.24)
            elif disturbance=="retask":obs=env.retask("push" if task=="reach" else "reach")
            changed=True
        # Do not terminate before the scheduled intervention; hold the achieved pose.
        if env.failure:break
        if env.done and (disturbance=="none" or changed):break
        t=time.perf_counter()
        action,info=control(env,obs,method,model)
        lat.append((time.perf_counter()-t)*1000)
        states.append(obs["features"]);actions.append(action);choices[info["selected"]]+=1
        obs,contact=env.step_task(action);collision|=contact
        trace.append({'step':i+1,'time_s':float(env.data.time),'task':env.task,'phase':env.stage,'error_m':env.error(),
                      'selected':info['selected'],'vision_valid':bool(obs['valid']),'table_contact':bool(contact),'candidate_scores':info['scores']})
        if changed and env.done and recovery_step is None:recovery_step=i-event_step+1
        if preview and (i%5==0 or env.done or env.failure):snapshot(env,tag)
        if collision:break
    result={"protocol":PROTOCOL,"task":task,"final_task":env.task,"method":method,"height_m":height,
            "seed":seed,"disturbance":disturbance,"intervention_applied":changed,
            "success":int(env.done and not env.failure and (disturbance=="none" or changed)),
            "error_m":env.error(),"table_contact":int(collision),"steps":len(actions),
            "recovery_steps":recovery_step,"p95_ms":float(np.percentile(lat,95)) if lat else None,
            "choices":dict(choices),"failure":env.failure,"events":env.events,"trace":trace}
    return result,(np.asarray(states,np.float32).reshape(-1,47),np.asarray(actions,np.float32).reshape(-1,14))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--task",choices=TASKS,default="reach")
    p.add_argument("--methods",nargs="*",choices=METHODS,default=["act"])
    p.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    p.add_argument("--demos",type=int,default=8)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--steps",type=int,default=160)
    p.add_argument("--trials",type=int,default=2)
    p.add_argument("--train-height",type=float,default=.8)
    p.add_argument("--heights",nargs="+",type=float,default=[.75,.8,.85])
    p.add_argument("--disturbances",nargs="+",choices=["none","height","target","retask"],default=["none","height"])
    p.add_argument("--preview",action="store_true")
    p.add_argument("--evaluate-only",action="store_true")
    p.add_argument("--allow-incomplete",action="store_true")
    a=p.parse_args()
    if min(a.demos,a.epochs,a.steps,a.trials)<1 or any(not .70<=h<=.94 for h in [a.train_height,*a.heights]):p.error("Invalid experiment configuration")
    torch.set_num_threads(2)
    a.out.mkdir(parents=True,exist_ok=False)
    cfg={k:([str(x) for x in v] if k=="checkpoints" else str(v) if isinstance(v,Path) else v) for k,v in vars(a).items()}
    cfg["protocol"]=PROTOCOL
    (a.out/"config.json").write_text(json.dumps(cfg,indent=2))
    env=AdaptiveEnv();models={}
    try:
        for path in a.checkpoints:
            payload=torch.load(path,map_location="cpu",weights_only=True)
            if payload.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Checkpoint is not adaptive-v2")
            method,model=load_model(path);models[method]=model
        if not a.evaluate_only and a.methods:
            demos=[];rows=[]
            for i in range(a.demos):
                row,ep=rollout(env,a.task,a.train_height,i,"classical",None,a.steps,preview=a.preview,tag=f"Expert demo {i+1}/{a.demos}")
                rows.append(row)
                if len(ep[0]) and (row["success"] or a.allow_incomplete):demos.append(ep)
                emit("demo",done=i+1,total=a.demos,accepted=len(demos),successes=sum(r["success"] for r in rows),error=row["error_m"])
            (a.out/"expert_trials.json").write_text(json.dumps(rows,indent=2))
            np.savez_compressed(a.out/"dataset.npz",**{f"{name}_{i}":v for i,ep in enumerate(demos) for name,v in zip(("observations","actions"),ep)})
            if not demos:raise RuntimeError("No successful expert demos. Inspect the expert or choose exploratory incomplete data.")
            for m in a.methods:
                model,losses=train_model(m,demos,a.epochs,.0003,progress=lambda n,l:emit("epoch",method=m,done=n,total=a.epochs,loss=l))
                models[m]=model;path=a.out/(m+".pt");save_model(path,m,model,cfg)
                (a.out/(m+"_loss.json")).write_text(json.dumps(losses));emit("checkpoint",method=m,path=str(path.resolve()))
        methods=[("classical",None),("predictive",None)]+list(models.items())
        if models:
            base=models.get("act",next(iter(models.values())))
            methods.append(("hybrid",base))
            emit("info",message="Hybrid base: "+("act" if "act" in models else next(iter(models))))
        rows=[];total=len(a.heights)*a.trials*len(a.disturbances)*len(methods)
        for h in a.heights:
            for shift in a.disturbances:
                for i in range(a.trials):
                    for method,model in methods:
                        tag=f"Evaluation • {method} • {shift} • {h:.2f}m"
                        row,_=rollout(env,a.task,h,10000+i,method,model,a.steps,shift,a.preview,tag)
                        rows.append(row)
                        with (a.out/"trials.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
                        emit("trial",done=len(rows),total=total,**{k:v for k,v in row.items() if k!="trace"})
        summaries=[]
        for h in a.heights:
            for shift in a.disturbances:
                for m,_ in methods:
                    group=[r for r in rows if r["height_m"]==h and r["disturbance"]==shift and r["method"]==m]
                    recovered=[r["recovery_steps"] for r in group if r["recovery_steps"] is not None]
                    summaries.append({"task":a.task,"height_m":h,"disturbance":shift,"method":m,"n":len(group),
                        "successes":sum(r["success"] for r in group),"mean_error_m":float(np.mean([r["error_m"] for r in group])),
                        "contacts":sum(r["table_contact"] for r in group),"interventions":sum(r["intervention_applied"] for r in group),
                        "mean_recovery_steps":float(np.mean(recovered)) if recovered else None})
        (a.out/"summary.json").write_text(json.dumps(summaries,indent=2))
        write_report(a.out,rows,summaries,cfg)
        emit("summary",rows=summaries,path=str(a.out.resolve()))
    finally:env.close()
if __name__=="__main__":main()
