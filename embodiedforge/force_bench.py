"""Compare nominal, feedback-only and online adaptive force regulation."""
import argparse,json
from pathlib import Path
import numpy as np
from .force_adapt import ForceEnv,ForceRegulator,STRATEGIES

def run(out,stiffnesses,strategies,steps,trials,height,change_at=None,change_to=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    env=ForceEnv();rows=[]
    try:
        for k in stiffnesses:
            for seed in range(10000,10000+trials):
                for name in strategies:
                    env.reset_force(height,seed,k);r=ForceRegulator(name)
                    changed=False;recovery=None
                    for i in range(steps):
                        if change_at is not None and i==change_at:
                            env.change_stiffness(change_to);changed=True
                        env.force_step(r)
                        if changed and env.done and recovery is None:recovery=i-change_at+1
                        if env.failure or (env.done and (change_at is None or changed)):break
                    trace=env.force_trace
                    row=dict(stiffness_n_m=k,seed=seed,method=name,success=bool(env.done and not env.failure and (change_at is None or changed)),
                        failure=env.failure,steps=env.step_count,contact_steps=env.contact_steps,
                        intervention_applied=changed,change_at=change_at,change_to=change_to,recovery_steps=recovery,
                        peak_force_n=env.peak_force,final_force_n=trace[-1]["force_n"] if trace else None,
                        mean_abs_error_n=float(np.mean([abs(t["force_n"]-r.target) for t in trace])) if trace else None,
                        estimated_stiffness=r.k,samples=r.samples,trace=trace)
                    rows.append(row)
                    print(json.dumps({k:v for k,v in row.items() if k!="trace"}),flush=True)
                    (out/"results.json").write_text(json.dumps(rows,indent=2))
        # Summary excludes no failures; null error explicitly means no regulation phase.
        summary=[]
        for k in stiffnesses:
            for m in strategies:
                group=[r for r in rows if r["stiffness_n_m"]==k and r["method"]==m]
                summary.append(dict(stiffness=k,method=m,successes=sum(r["success"] for r in group),n=len(group),
                    peak_force=max(r["peak_force_n"] for r in group),mean_steps=float(np.mean([r["steps"] for r in group]))))
        (out/"summary.json").write_text(json.dumps(summary,indent=2))
        from .force_report import report
        report(out,rows,summary)
    finally:env.close()
def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True)
    p.add_argument("--stiffness",nargs="+",type=float,default=[90,140,280,420])
    p.add_argument("--methods",nargs="+",choices=STRATEGIES,default=list(STRATEGIES))
    p.add_argument("--steps",type=int,default=220);p.add_argument("--trials",type=int,default=1)
    p.add_argument("--height",type=float,default=.8);p.add_argument("--change-at",type=int);p.add_argument("--change-to",type=float);a=p.parse_args()
    if min(a.steps,a.trials)<1 or any(not 60<=k<=500 for k in a.stiffness):p.error("Invalid trial count or stiffness (60–500 N/m)")
    if (a.change_at is None)!=(a.change_to is None) or (a.change_at is not None and not (0<a.change_at<a.steps and 60<=a.change_to<=500)):p.error('Specify a valid change-at and change-to together')
    run(a.out,a.stiffness,a.methods,a.steps,a.trials,a.height,a.change_at,a.change_to)
if __name__=="__main__":main()
