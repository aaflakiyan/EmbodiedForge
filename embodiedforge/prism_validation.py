"""Paired, predeclared diagnostic benchmark. No selection or promotion on these results."""
import argparse,json,time,hashlib
from pathlib import Path
from dataclasses import replace
from collections import Counter
import numpy as np
from .prism import Trial
from .prism_bench import FastEnv,collect
from .prism_recipe import Recipe
from .prism_program import Rule
from .prism_evolution_metrics import summarize,gate
from .prism_evolve import locked,revision,write
from .hands import TASKS

DEFAULT_METHODS=("pose","adaptive","fast","geometry","geometry_recovery")
METHODS=DEFAULT_METHODS+("preshape",)
CONDITIONS=("nominal","shifted","higher","lower","low_friction")
def recipes(task):
    rules=tuple(Rule(p,"blocked","offset",2,.025) for p in ("approach","engage","close","press"))+tuple(Rule(p,"stalled","pitch",2,12.) for p in ("engage","close"))
    return {"adaptive":Recipe(),"fast":Recipe(fast_clearance=True),
            "geometry":Recipe(geometry_candidates=True),"geometry_recovery":Recipe(geometry_candidates=True,rules=rules),
            "preshape":Recipe(geometry_candidates=True,preshape_candidates=True)}

def run(out,task="pick_left",steps=200,trials=2,seed=410000,scope=None,conditions=CONDITIONS,methods=DEFAULT_METHODS):
    if not 1<=trials<=30 or not 1<=steps<=1000 or len(set(conditions))!=len(conditions) or len(set(methods))!=len(methods):raise ValueError("Invalid benchmark")
    if not set(conditions)<=set(CONDITIONS) or not set(methods)<=set(METHODS) or task not in TASKS or seed<400000:raise ValueError("Unknown condition, method, task or seed outside diagnostic partition")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    hashes=locked();rs=recipes(task)
    write(out/"protocol.json",dict(task=task,scope=scope or "whole task",steps=steps,trials=trials,seeds=list(range(seed,seed+trials)),conditions=conditions,methods=methods,
        recipes={k:r.config() for k,r in rs.items()},source_commit=revision(),source_hashes=hashes,
        data="no demonstrations; untrained physical controllers",purpose="diagnostic development comparison; no holdout or automatic promotion"))
    env=FastEnv();rows=[];clock=time.perf_counter()
    try:
        for cond in conditions:
            for i in range(trials):
                # Alternate ordering to reduce systematic timing bias.
                order=methods if i%2==0 else methods[::-1]
                for method in order:
                    assert locked()==hashes,"Source contract changed"
                    t=Trial(env,task,[],"pose" if method=="pose" else "adaptive",seed+i,.8,steps,scope=scope,condition=cond,recipe=rs.get(method))
                    row=collect(t);row["variant"]=method;rows.append(row)
                    write(out/"results.json",rows)
                    print(json.dumps(dict(task=task,variant=method,condition=cond,seed=seed+i,success=row["success"],phase=row["phase"],reason=row["reason"],steps=row["steps"],diagnostics=row["diagnostics"],collision_links=row["predicted_collision_links"],calls=row["prediction_calls"],wall_seconds=row["wall_seconds"])),flush=True)
        groups={m:[r for r in rows if r["variant"]==m] for m in methods}
        summary={}
        for m,items in groups.items():
            s=summarize(items);s["collision_links"]=dict(sum((Counter(x["predicted_collision_links"]) for x in items),Counter()))
            s["recovery_actions"]=sum(x["recovery_actions"] for x in items)
            s["mean_final_hand_error_m"]=float(np.mean([max(x["diagnostics"]["hand_error_m"]) for x in items]))
            s["phase_success_counts"]=dict(Counter(p for x in items for p in x["verified_segments"]))
            if "adaptive" in groups and m!="adaptive":s["paired_gate_diagnostic"]=gate(groups["adaptive"],items)
            summary[m]=s
        result=dict(task=task,scope=scope or "whole task",summary=summary,rollouts=len(rows),elapsed_seconds=time.perf_counter()-clock,
            caveat="Diagnostic data only; no real human demonstrations, no claims of sample efficiency or qualification")
        write(out/"summary.json",result);print("BENCHMARK_SUMMARY "+json.dumps(result),flush=True);return result
    finally:env.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);p.add_argument("--task",choices=list(TASKS),default="pick_left")
    p.add_argument("--steps",type=int,default=200);p.add_argument("--trials",type=int,default=2);p.add_argument("--seed",type=int,default=410000);p.add_argument("--scope")
    p.add_argument("--conditions",nargs="+",choices=CONDITIONS,default=CONDITIONS);p.add_argument("--methods",nargs="+",choices=METHODS,default=DEFAULT_METHODS)
    run(**vars(p.parse_args()))
if __name__=="__main__":main()
