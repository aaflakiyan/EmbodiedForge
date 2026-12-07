"""Train on a shared task dataset; compare configured controllers on a matched matrix."""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from .plans import PROTOCOL, PRESETS, CONTROLLERS, LEARNED, validate_plan, validate_controller, randomise_plan
from .suite import SuiteEnv, choose_action
from .lab import train_model, save_model, load_model
from .evidence import write_report

def emit(kind,**kw):print(json.dumps({"kind":kind,**kw}),flush=True)

def validate_spec(s):
    plans=[validate_plan(p) for p in s["plans"]]
    if not plans or len({p["name"] for p in plans})!=len(plans):raise ValueError("Select uniquely named tasks")
    controllers={str(k):validate_controller(v) for k,v in s["controllers"].items()}
    if not controllers:raise ValueError("Select controllers")
    methods=list(dict.fromkeys(s.get("train_methods",[])))
    if any(m not in LEARNED for m in methods):raise ValueError("Unknown learner")
    train_plans=[validate_plan(p) for p in s.get("train_plans",plans)]
    heights=[float(h) for h in s.get("heights",[.8])]
    train_height=float(s.get("train_height",.8))
    if not heights or any(not .70<=h<=.94 for h in heights+[train_height]):raise ValueError("Height range 70–94 cm")
    shifts=list(dict.fromkeys(s.get("disturbances",["none","height","target"])))
    if not shifts or any(v not in ("none","height","target") for v in shifts):raise ValueError("Unknown disturbance")
    jitter=float(s.get("jitter",.008))
    if not 0<=jitter<=.025:raise ValueError("Jitter must be 0–.025 m")
    nums={k:int(s.get(k,v)) for k,v in {"demos":5,"epochs":10,"steps":200,"trials":2,"seed":0}.items()}
    if min(nums[k] for k in ("demos","epochs","steps","trials"))<1 or not 0<=nums["seed"]<10000:raise ValueError("Invalid experiment counts or seed")
    if nums["seed"]+nums["demos"]*max(1,len(train_plans))>10000:raise ValueError("Training seeds must precede evaluation seeds")
    return dict(plans=plans,controllers=controllers,train_methods=methods,train_plans=train_plans,heights=heights,train_height=train_height,
        disturbances=shifts,jitter=jitter,**nums,allow_incomplete=bool(s.get("allow_incomplete",False)),checkpoints=list(s.get("checkpoints",[])),protocol=PROTOCOL)

def frame(env,tag):
    emit("frame",stage=tag,qpos=env.data.qpos.tolist(),qvel=env.data.qvel.tolist(),ctrl=env.data.ctrl.tolist(),
         mocap=env.data.mocap_pos.tolist(),time=float(env.data.time),height=env.height,
         task=env.plan["name"],phase=f"{env.index+1}/{len(env.plan['stages'])} {env.stage}",error=env.error())

def rollout(env,plan,height,seed,name,config,models,steps,disturbance="none",preview=False,tag="",jitter=.008):
    actual_plan=randomise_plan(plan,seed,jitter)
    obs=env.reset_plan(actual_plan,height,seed)
    for m in models.values():
        if hasattr(m,"reset_rng"):m.reset_rng(seed)
    states=[];actions=[];trace=[];lat=[];choices=Counter();contact=False;blocked=False;changed=False
    recovery=None;event_step=max(1,steps//4)
    for i in range(steps):
        if disturbance!="none" and i==event_step:
            if disturbance=="height":env.request_height(min(.94,height+.08))
            elif env.task=="reach":obs=env.shift_targets(.025,.015,.015)
            else:obs=env.change_goal(min(.56,env.goal[0]+.025),float(np.clip(env.goal[1]+.025,.1,.28)))
            changed=True
        if env.failure or (env.done and (disturbance=="none" or changed)):break
        # A completed task waits for scheduled disturbance with physics active but no new command.
        obs=env.prepare_step()
        t=time.perf_counter()
        if env.done:a=np.zeros(14);info={"selected":"wait","scores":[],"blocked":False}
        else:a,info=choose_action(env,obs,config,models)
        lat.append((time.perf_counter()-t)*1000);choices[info["selected"]]+=1
        if info["blocked"]:
            blocked=True;env.failure=info["selected"];break
        states.append(obs["features"]);actions.append(a)
        obs,touched=env.step_task(a,prepared=True);contact|=touched
        trace.append({"step":i+1,"time_s":float(env.data.time),"stage":env.index,"completed":env.completed,
                      "phase":env.stage,"error_m":env.error(),"selected":info["selected"],
                      "vision_valid":bool(obs["valid"]),"table_contact":bool(touched),"candidate_scores":info["scores"]})
        if changed and env.done and recovery is None:recovery=i-event_step+1
        if preview and (i%5==0 or env.done or env.failure):frame(env,tag)
        if contact:break
    result=dict(protocol=PROTOCOL,task=plan["name"],method=name,height_m=height,seed=seed,disturbance=disturbance,
        success=int(env.done and not env.failure and (disturbance=="none" or changed)),
        error_m=env.error(),table_contact=int(contact),intervention_applied=changed,
        completed=env.completed,stages=len(plan["stages"]),height_reached=bool(disturbance=="height" and changed and env.requested_height is None),
        blocked=blocked,recovery_steps=recovery,steps=len(actions),p95_ms=float(np.percentile(lat,95)) if lat else None,
        choices=dict(choices),failure=env.failure,events=env.events,trace=trace,actual_plan=actual_plan)
    return result,(np.asarray(states,np.float32).reshape(-1,47),np.asarray(actions,np.float32).reshape(-1,14))

def run(spec,out,preview=False):
    s=validate_spec(spec);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(s,indent=2))
    torch.set_num_threads(2);models={};env=SuiteEnv()
    try:
        for path in s["checkpoints"]:
            payload=torch.load(path,map_location="cpu",weights_only=True)
            if payload.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Checkpoint is not composable-v3")
            m,model=load_model(path);models[m]=model
        if s["train_methods"]:
            episodes=[];expert=[];n=0;total=s["demos"]*len(s["train_plans"])
            for p in s["train_plans"]:
                for i in range(s["demos"]):
                    row,ep=rollout(env,p,s["train_height"],s["seed"]+n,"pose",CONTROLLERS["pose"],{},s["steps"],preview=preview,tag=f"Expert {n+1}/{total}: {p['name']}",jitter=s["jitter"])
                    n+=1;expert.append(row)
                    if len(ep[0]) and (row["success"] or s["allow_incomplete"]):episodes.append(ep)
                    emit("demo",done=n,total=total,accepted=len(episodes),successes=sum(r["success"] for r in expert),task=p["name"],error=row["error_m"])
            (out/"expert_trials.json").write_text(json.dumps(expert,indent=2))
            np.savez_compressed(out/"dataset.npz",**{f"{name}_{i}":v for i,ep in enumerate(episodes) for name,v in zip(("observations","actions"),ep)})
            if not episodes:raise RuntimeError("No accepted expert demonstrations. Inspect the task or evaluate expert alone.")
            # Do not quietly train a task with no successful examples.
            bad=[p["name"] for p in s["train_plans"] if not any(r["task"]==p["name"] and r["success"] for r in expert)]
            if bad and not s["allow_incomplete"]:raise RuntimeError("No successful expert trajectories for: "+", ".join(bad))
            if bad:emit("info",message="Exploratory training: no successful expert demos for "+", ".join(bad))
            for m in s["train_methods"]:
                model,losses=train_model(m,episodes,s["epochs"],.0003,seed=s["seed"],progress=lambda n,l:emit("epoch",method=m,done=n,total=s["epochs"],loss=l))
                models[m]=model;path=out/(m+".pt");save_model(path,m,model,s)
                (out/(m+"_loss.json")).write_text(json.dumps(losses));emit("checkpoint",method=m,path=str(path.resolve()))
        for n,c in s["controllers"].items():
            missing=[m for m in c["sources"] if m in LEARNED and m not in models]
            if missing:raise ValueError(n+" requires: "+", ".join(missing))
        total=len(s["plans"])*len(s["heights"])*len(s["disturbances"])*s["trials"]*len(s["controllers"])
        rows=[]
        for p in s["plans"]:
            for h in s["heights"]:
                for change in s["disturbances"]:
                    for i in range(s["trials"]):
                        for name,c in s["controllers"].items():
                            row,_=rollout(env,p,h,10000+i,name,c,models,s["steps"],change,preview,f"{name} / {p['name']} / {change}",jitter=s["jitter"])
                            rows.append(row)
                            with (out/"trials.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
                            emit("trial",done=len(rows),total=total,**{k:v for k,v in row.items() if k!="trace"})
        summary=[]
        for p in s["plans"]:
            for h in s["heights"]:
                for change in s["disturbances"]:
                    for name in s["controllers"]:
                        g=[r for r in rows if (r["task"],r["height_m"],r["disturbance"],r["method"])==(p["name"],h,change,name)]
                        rec=[r["recovery_steps"] for r in g if r["recovery_steps"] is not None]
                        summary.append(dict(task=p["name"],height_m=h,disturbance=change,method=name,n=len(g),successes=sum(r["success"] for r in g),
                            mean_error_m=float(np.mean([r["error_m"] for r in g])),contacts=sum(r["table_contact"] for r in g),
                            interventions=sum(r["intervention_applied"] for r in g),mean_recovery_steps=float(np.mean(rec)) if rec else None,
                            blocked=sum(r["blocked"] for r in g),stages_completed=sum(r["completed"] for r in g),stages_total=sum(r["stages"] for r in g),
                            height_reached=sum(r["height_reached"] for r in g)))
        (out/"summary.json").write_text(json.dumps(summary,indent=2))
        # Original HTML chart assumes homogeneous error definitions; omit mixed-stage traces.
        homogeneous={p["name"] for p in s["plans"] if len({stage["kind"] for stage in p["stages"]})==1}
        write_report(out,[r for r in rows if r["task"] in homogeneous],summary,s)
        emit("summary",rows=summary,path=str(out.resolve()))
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--spec",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--preview",action="store_true");a=p.parse_args()
    run(json.loads(a.spec.read_text(encoding="utf-8")),a.out,a.preview)
if __name__=="__main__":main()
