"""Actual contact-task training and paired evaluation. Grip schedule is shared."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from .hands import HandEnv as ContactEnv,TASKS
from .suite import choose_action
from .plans import CONTROLLERS,LEARNED
from .lab import train_model,save_model,load_model
PROTOCOL="contact-hands-v2"
def emit(kind,**kw):print(json.dumps(dict(kind=kind,**kw)),flush=True)
def rollout(e,task,height,seed,config,models,steps,preview=False,label=""):
    o=e.reset_task(task,height,seed);states=[];actions=[];trace=[]
    for m in models.values():
        if hasattr(m,"reset_rng"):m.reset_rng(seed)
    for i in range(steps):
        act,info=choose_action(e,o,config,models)
        if info["blocked"]:e.failure=info["selected"];break
        states.append(o["features"].copy());actions.append(act.copy())
        o,hit=e.step_task(act)
        if i%5==0 or e.done or e.failure:
            trace.append(dict(step=e.step_count,phase=e.phase,finger_q=o["finger_q"].tolist(),finger_force_n=o["finger_force"].tolist(),secure_grasp=o["secure_grasp"].tolist(),tips=o["tips"].tolist(),targets=o["targets"].tolist(),object_centres={n:e.position(n).tolist() for n in set(e.objects.values())} if task not in ("button","drawer") else {}))
        if preview and (i%5==0 or e.done or e.failure):
            emit("frame",label=label+" / "+e.phase,body_pos=e.model.body_pos.tolist(),qpos=e.data.qpos.tolist(),
                 qvel=e.data.qvel.tolist(),ctrl=e.data.ctrl.tolist(),mocap=e.data.mocap_pos.tolist())
        if e.done or e.failure:break
    row=dict(task=task,height=height,seed=seed,**e.metrics(),final_tips=o["tips"].tolist(),final_targets=o["targets"].tolist(),final_contact=o["contact"].tolist(),trace=trace)
    return row,(np.asarray(states,np.float32).reshape(-1,47),np.asarray(actions,np.float32).reshape(-1,14))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--methods",nargs="+",choices=CONTROLLERS,default=["pose"])
    p.add_argument("--steps",type=int,default=240);p.add_argument("--height",type=float,default=.8);p.add_argument("--seed",type=int,default=10000)
    p.add_argument("--trials",type=int,default=1);p.add_argument("--demos",type=int,default=5);p.add_argument("--epochs",type=int,default=15)
    p.add_argument("--train",choices=LEARNED);p.add_argument("--train-tasks",nargs="+",choices=TASKS)
    p.add_argument("--checkpoints",nargs="+",type=Path,default=[]);p.add_argument("--hybrid-base",choices=LEARNED,default="act")
    p.add_argument("--preview",action="store_true");a=p.parse_args()
    if min(a.steps,a.trials,a.demos,a.epochs)<1 or not .70<=a.height<=.94:p.error("Invalid counts or height")
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=dict(protocol=PROTOCOL,tasks=a.tasks,train_tasks=a.train_tasks,train=a.train,height=a.height,steps=a.steps,seed=a.seed,methods=a.methods,hybrid_base=a.hybrid_base,demos=a.demos,epochs=a.epochs,trials=a.trials)
    (a.out/"config.json").write_text(json.dumps(cfg,indent=2));torch.set_num_threads(2)
    e=ContactEnv();rows=[];models={}
    try:
        for path in a.checkpoints:
            data=torch.load(path,map_location="cpu",weights_only=True)
            if data.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Incompatible checkpoint")
            m,model=load_model(path);models[m]=model
        if a.train:
            tasks=a.train_tasks or a.tasks;episodes=[];expert=[];total=len(tasks)*a.demos
            for task in tasks:
                for i in range(a.demos):
                    row,ep=rollout(e,task,a.height,i,CONTROLLERS["pose"],{},a.steps,a.preview,"Expert "+task)
                    expert.append(row)
                    if row["success"] and len(ep[0]):episodes.append(ep)
                    emit("demo",done=len(expert),total=total,accepted=len(episodes),task=task)
                (a.out/"expert.json").write_text(json.dumps(expert,indent=2))
                if not any(r["success"] and r["task"]==task for r in expert):raise RuntimeError("No successful expert episodes for "+task)
            np.savez_compressed(a.out/"dataset.npz",**{f"{n}_{i}":v for i,ep in enumerate(episodes) for n,v in zip(("observations","actions"),ep)})
            model,loss=train_model(a.train,episodes,a.epochs,.0003,progress=lambda n,l:emit("epoch",method=a.train,done=n,total=a.epochs,loss=l))
            models[a.train]=model;path=a.out/(a.train+".pt");save_model(path,a.train,model,cfg)
            (a.out/"loss.json").write_text(json.dumps(loss));emit("checkpoint",path=str(path.resolve()))
        total=len(a.tasks)*len(a.methods)*a.trials
        for task in a.tasks:
            for i in range(a.trials):
                for method in a.methods:
                    c=dict(CONTROLLERS[method])
                    if method=="hybrid":c["sources"]=["pose",a.hybrid_base]
                    row,_=rollout(e,task,a.height,a.seed+i,c,models,a.steps,a.preview,task+" / "+method)
                    row["method"]=method;rows.append(row)
                    (a.out/"results.json").write_text(json.dumps(rows,indent=2))
                    emit("trial",done=len(rows),total=total,row={k:v for k,v in row.items() if k!="trace"})
    finally:e.close()
if __name__=="__main__":main()
