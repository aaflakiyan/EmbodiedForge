"""Run matched-seed bimanual reaching experiments and retain raw measurements."""
import argparse
import csv
import json
import time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import mujoco
from .g1 import G1Env, RATE
from .policies import classical, train_act, hybrid

def rollout(env,height,seed,method,model=None,steps=80,viewer=None):
    obs=env.reset(height,seed)
    states,actions=[],[]
    choices=Counter()
    latencies=[]
    stable=0
    contact=False
    missing=0
    error=env.truth_error()
    for t in range(steps):
        begin=time.perf_counter()
        if method=="classical": action=classical(env,obs)
        elif method=="act": action=model.action(obs)
        elif method=="hybrid":
            action,choice=hybrid(env,obs,model)
            choices[choice]+=1
        else: raise ValueError(method)
        latencies.append((time.perf_counter()-begin)*1000)
        states.append(obs["features"])
        actions.append(action)
        obs,contact=env.step(action)
        missing+=not obs["valid"]
        error=env.truth_error()
        stable=stable+1 if np.max(error)<.045 else 0
        if viewer is not None:
            viewer.sync()
            if t%10==0: print("q:",obs["q"].round(2),"dq:",obs["dq"].round(2),"error:",error.round(3))
            time.sleep(1/RATE)
            if not viewer.is_running(): break
        if contact or stable>=3: break
    result={"method":method,"height_m":height,"seed":seed,
            "success":int(stable>=3 and not contact),"table_contact":int(contact),
            "left_error_m":float(error[0]),"right_error_m":float(error[1]),
            "steps":len(actions),"missing_vision_steps":missing,
            "policy_latency_p95_ms":float(np.percentile(latencies,95)),
            "hybrid_choices":dict(choices)}
    return result,(np.asarray(states),np.asarray(actions))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--demos",type=int,default=40)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--trials",type=int,default=10)
    p.add_argument("--steps",type=int,default=80)
    p.add_argument("--heights",type=float,nargs="+",default=[.70,.75,.80,.85,.90])
    p.add_argument("--out",type=Path,default=Path("runs/g1"))
    p.add_argument("--view",choices=["classical","act","hybrid"])
    p.add_argument("--view-height",type=float,default=.85)
    args=p.parse_args()
    if min(args.demos,args.epochs,args.trials,args.steps)<1: p.error("positive counts required")
    args.out.mkdir(parents=True,exist_ok=True)
    env=G1Env()
    try:
        demo_results=[]; episodes=[]
        for seed in range(args.demos):
            result,episode=rollout(env,.80,seed,"classical",steps=args.steps)
            demo_results.append(result)
            episodes.append(episode)
        model,losses=train_act(episodes,args.epochs)
        torch.save(model.state_dict(),args.out/"act.pt")
        np.savez_compressed(args.out/"expert_data.npz", **{
            f"{name}_{i}":value for i,episode in enumerate(episodes)
            for name,value in zip(("observations","actions"),episode)})
        rows=[]
        for height in args.heights:
            for seed in range(10000,10000+args.trials):
                for method in ("classical","act","hybrid"):
                    result,_=rollout(env,height,seed,method,model,args.steps)
                    rows.append(result)
                    print(result,flush=True)
        with (args.out/"trials.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
        summary={"protocol":{"train_height_m":.80,"train_seeds":list(range(args.demos)),
                             "test_seeds":list(range(10000,10000+args.trials)),
                             "rate_hz":RATE,"steps":args.steps,"epochs":args.epochs,
                             "mujoco":mujoco.__version__,"torch":torch.__version__},
                 "demo_success":sum(r["success"] for r in demo_results),
                 "demo_count":len(demo_results),"training_losses":losses,
                 "results":[{"height_m":h,"method":m,
                             "success_rate":float(np.mean([r["success"] for r in rows if r["method"]==m and r["height_m"]==h])),
                             "trials":args.trials} for h in args.heights for m in ("classical","act","hybrid")]}
        (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
        (args.out/"expert_trials.json").write_text(json.dumps(demo_results,indent=2))
        obs=env.reset(.80,10000)
        np.savez_compressed(args.out/"camera_example.npz",rgb=obs["rgb"],depth=obs["depth"],q=obs["q"],dq=obs["dq"])
        if args.view:
            from mujoco import viewer as mjviewer
            with mjviewer.launch_passive(env.model,env.data) as viewer:
                rollout(env,args.view_height,10000,args.view,model,args.steps,viewer)
    finally:
        env.close()

if __name__=="__main__":
    main()
