"""ENPIRE-inspired bounded policy search on actual PRISM simulation trials.

Development selects recipes; untouched holdout evaluates exactly one candidate
against the original adaptive baseline. No automatic edits to the verifier.
"""
import argparse,hashlib,json,time,subprocess
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import numpy as np
import torch
from .prism import Trial,Policy,load_approved,train,limits
from .prism_bench import FastEnv,collect
from .prism_recipe import Recipe,variants
from .prism_evolution_metrics import summarize,gate,rank
from .prism_domains import scenario
from .skills import phases
from .hands import TASKS

# Fixed protocol, disjoint from earlier PRISM benchmark seeds.
DEV=("nominal","shifted")
HOLDOUT=("higher","lower","low_friction")
TRAIN_SEED=100000
DEV_SEED=200000
TEST_SEED=300000
LOCKED=tuple(sorted(p.name for p in Path(__file__).parent.glob("*.py")))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def locked():
    return {p:digest(Path(__file__).parent/p) for p in LOCKED}
def write(path,data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8");tmp.replace(path)
def revision():
    try:return subprocess.check_output(["git","rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):return None

def run(out,task="pick_left",session=None,scope=None,height=.8,trials=2,steps=300,budget=4,variations=0,epochs=20,planner=None,seed_block=0):
    if task not in TASKS or (scope is not None and scope not in phases(task)):raise ValueError("Invalid task or scope")
    if not 1<=trials<=10 or not 1<=steps<=1000 or not 1<=budget<=8 or not 0<=variations<=20 or not 1<=epochs<=100:raise ValueError("Invalid budget")
    if type(seed_block) is not int or not 0<=seed_block<=89:raise ValueError("Choose seed block 0–89")
    train_seed=TRAIN_SEED+1000*seed_block;dev_seed=DEV_SEED+1000*seed_block;test_seed=TEST_SEED+1000*seed_block
    for c in DEV+HOLDOUT:scenario(task,height,c)
    rs=[]
    if session:
        _,rs=load_approved(session,task)
        if not rs:raise ValueError("No approved phases")
        if any(r.get("context") is not None and r["context"][1].get("frame") is not None for r in rs):
            raise ValueError("Use a single-table Teacher session; workshop snapshots have a different model")
    if variations and not rs:raise ValueError("Augmentation requires approved data")
    reserved=set(range(train_seed,train_seed+variations))|set(range(dev_seed,dev_seed+trials))|set(range(test_seed,test_seed+trials))
    if any(r["seed"] in reserved for r in rs):raise ValueError("Recording overlaps reserved experiment seeds")
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    contract=locked();start=time.perf_counter()
    max_rollouts=variations+(1+budget)*len(DEV)*trials+2*len(HOLDOUT)*trials
    write(out/"protocol.json",dict(task=task,scope=scope or "whole task",height=height,steps=steps,trials_per_condition=trials,
        candidate_budget=budget,max_rollouts=max_rollouts,planner=getattr(planner,"mode","recipe-search"),seed_block=seed_block,development=dict(conditions=DEV,seeds=list(range(dev_seed,dev_seed+trials))),
        holdout=dict(conditions=HOLDOUT,seeds=list(range(test_seed,test_seed+trials))),source_commit=revision(),source_hashes=contract,
        training=dict(session=str(session) if session else None,epochs=epochs,approved_segments=len(rs),variation_budget=variations,
                      approved_files={r["source"]:digest(Path(session)/r["source"]) for r in rs} if session else {}),
        selection="development only; paired promotion gate; one holdout candidate; no holdout training",
        simulation="fixed-pelvis privileged-state MuJoCo; not hardware qualification"))
    torch.set_num_threads(1);env=FastEnv();rows=[];history=[];generated=[];policy=None
    def execute(recipe,condition,seed,group,name,records,policy):
        if locked()!=contract:raise RuntimeError("Experiment source contract changed")
        t=Trial(env,task,records,"adaptive",seed,height,steps,scope,policy,condition=condition,recipe=recipe)
        row=collect(t);row.update(group=group,candidate=name)
        rows.append(row);write(out/"results.json",rows)
        print(json.dumps(dict(group=group,candidate=name,condition=condition,seed=seed,success=row["success"],phase=row["phase"],reason=row["reason"],prediction_calls=row["prediction_calls"],wall_seconds=row["wall_seconds"])),flush=True)
        return row,t.generated
    def evaluate(recipe,conditions,seed,group,name):
        return [execute(recipe,c,seed+i,group,name,rs,policy)[0] for c in conditions for i in range(trials)]
    try:
        # MimicGen-inspired augmentation: only physically completed segments of
        # successful training rollouts; never harvest development/holdout.
        for i in range(variations):
            row,segments=execute(Recipe(),"nominal",train_seed+i,"augmentation","training",rs,None)
            if row["success"]:
                for r in segments:
                    if scope is None or r["phase"]==scope:
                        generated.append(r)
                        np.savez_compressed(out/f"variation-{len(generated):03d}.npz",states=r["s"],actions=r["a"],next_states=r["next"],phase=r["phase"],seed=r["seed"],height=r["height"])
        fit_time=0.
        if rs:
            t=time.perf_counter();lo,hi=limits(env)
            checkpoint=train(rs+generated,lo,hi,epochs,seed=0,extra_methods=("nearest",));checkpoint["task"]=task
            torch.save(checkpoint,out/"shared-policy.pt");policy=Policy(checkpoint);fit_time=time.perf_counter()-t
        base=Recipe();base_rows=evaluate(base,DEV,dev_seed,"development","baseline")
        incumbent=base;inc_rows=base_rows;inc_name="baseline";seen={base};best=None;planner_error=None
        for i in range(budget):
            failures=Counter(r["phase"] for r in inc_rows if not r["success"])
            phase=failures.most_common(1)[0][0] if failures else None
            try:
                proposal=planner.propose(task,scope,incumbent,inc_rows,history,seen) if planner is not None else next(((h,r) for h,r in variants(incumbent,phase) if r not in seen),None)
            except Exception as exc:
                # No endpoint URLs, credentials or raw model messages in logs.
                planner_error=type(exc).__name__;write(out/"planner-error.json",dict(iteration=i+1,error=planner_error));break
            if proposal is None:break
            hypothesis,recipe=proposal;
            if not isinstance(recipe,Recipe) or recipe in seen:raise ValueError("Invalid or repeated planner proposal")
            seen.add(recipe);name=f"candidate-{i+1:02d}"
            result=evaluate(recipe,DEV,dev_seed,"development",name)
            passed,reason=gate(base_rows,result)
            row=dict(name=name,parent=inc_name,hypothesis=hypothesis,observed_bottleneck=phase,recipe=recipe.config(),summary=summarize(result),development_gate=passed,reason=reason)
            history.append(row);write(out/"hypotheses.json",history)
            # Evolution follows the best development trace, even if no candidate
            # yet qualifies; a promotion still needs the original-baseline gate.
            if rank(result)>rank(inc_rows):incumbent,inc_rows,inc_name=recipe,result,name
            if passed and (best is None or rank(result)>rank(best[2])):best=(name,recipe,result)
        # No iteration on holdout. If development found no candidate, retain
        # baseline without consuming holdout or claiming an improvement.
        promoted=False;holdout=None
        if best is not None:
            name,recipe,dev=best
            b=evaluate(base,HOLDOUT,test_seed,"holdout","baseline")
            c=evaluate(recipe,HOLDOUT,test_seed,"holdout",name)
            promoted,reason=gate(b,c)
            holdout=dict(candidate=name,recipe=recipe.config(),baseline=summarize(b),candidate_result=summarize(c),passed=promoted,reason=reason)
            if promoted:write(out/"qualified-recipe.json",dict(recipe=recipe.config(),task=task,scope=scope,source_commit=revision(),protocol_hashes=contract,policy_sha256=digest(out/"shared-policy.pt") if policy is not None else None,
                note="Qualified only on this small paired simulation protocol; not automatically deployed"))
        report=dict(task=task,scope=scope or "whole task",baseline_development=summarize(base_rows),hypotheses=history,holdout=holdout,promoted=promoted,
            decision=holdout["reason"] if holdout else "No candidate passed development gate; baseline retained",
            planner=getattr(planner,"mode","recipe-search"),planner_error=planner_error,seed_block=seed_block,
            approved_segments=len(rs),verified_generated_segments=len(generated),training_wall_seconds=fit_time,actual_rollouts=len(rows),max_rollouts=max_rollouts,
            elapsed_wall_seconds=time.perf_counter()-start)
        write(out/"summary.json",report);return report
    finally:env.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);p.add_argument("--task",choices=list(TASKS),default="pick_left")
    p.add_argument("--session");p.add_argument("--scope");p.add_argument("--height",type=float,default=.8)
    p.add_argument("--trials",type=int,default=2);p.add_argument("--steps",type=int,default=300)
    p.add_argument("--seed-block",type=int,default=0);p.add_argument("--budget",type=int,default=4);p.add_argument("--variations",type=int,default=0);p.add_argument("--epochs",type=int,default=20)
    a=p.parse_args();print(json.dumps(run(**vars(a)),indent=2))
if __name__=="__main__":main()
