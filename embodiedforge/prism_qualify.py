"""No-demonstration end-to-end qualification, separate from phase replay evidence."""
import argparse,json
from pathlib import Path
from .prism import Trial
from .prism_bench import FastEnv,collect
from .hands import TASKS

def run(out,tasks,steps=300,trials=1):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);rows=[]
    e=FastEnv()
    try:
        for task in tasks:
            for seed in range(20000,20000+trials):
                for method in ("pose","adaptive"):
                    row=collect(Trial(e,task,[],method,seed,.8,steps))
                    row["task"]=task;row["demonstrations"]=0;rows.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k not in ("trace","metrics")}),flush=True)
                    (out/"results.json").write_text(json.dumps(rows,indent=2))
        summary={task:{method:{"successes":sum(r["success"] for r in rows if r["task"]==task and r["method"]==method),"trials":trials}
                    for method in ("pose","adaptive")} for task in tasks}
        (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
        return summary
    finally:e.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--tasks",nargs="+",choices=list(TASKS),default=list(TASKS))
    p.add_argument("--steps",type=int,default=300);p.add_argument("--trials",type=int,default=1)
    a=p.parse_args();run(a.out,a.tasks,a.steps,a.trials)
