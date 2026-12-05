"""Run actual matched physical task rollouts; no synthetic successes."""
import argparse,json
from pathlib import Path
import numpy as np
from .manipulation import ContactEnv,TASKS
from .suite import choose_action
from .plans import CONTROLLERS
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--methods",nargs="+",choices=["classical","pose","predictive"],default=["pose"])
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--height",type=float,default=.8)
    p.add_argument("--seed",type=int,default=10000)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    e=ContactEnv();rows=[]
    try:
        for task in a.tasks:
            for method in a.methods:
                o=e.reset_task(task,a.height,a.seed)
                for i in range(a.steps):
                    act,info=choose_action(e,o,CONTROLLERS[method],{})
                    if info["blocked"]:e.failure=info["selected"];break
                    o,hit=e.step_task(act)
                    if e.done or e.failure:break
                row=dict(task=task,method=method,height=a.height,seed=a.seed,**e.metrics(),
                         final_tips=o["tips"].tolist(),final_targets=o["targets"].tolist(),
                         final_contact=o["contact"].tolist())
                rows.append(row);print(json.dumps(row),flush=True)
                (a.out/"results.json").write_text(json.dumps(rows,indent=2))
    finally:e.close()
if __name__=="__main__":main()
