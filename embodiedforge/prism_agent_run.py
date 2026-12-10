"""Run agentic physical policy synthesis (local planner or optional model)."""
import argparse,json
from .hands import TASKS
from .prism_agent import Agent
from .prism_evolve import run

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True);p.add_argument("--task",choices=list(TASKS),default="pick_left")
    p.add_argument("--session");p.add_argument("--scope");p.add_argument("--height",type=float,default=.8)
    p.add_argument("--trials",type=int,default=2);p.add_argument("--steps",type=int,default=300)
    p.add_argument("--budget",type=int,default=4);p.add_argument("--variations",type=int,default=0);p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--seed-block",type=int,default=1);p.add_argument("--planner",choices=("local","model"),default="local")
    a=vars(p.parse_args());a["planner"]=Agent(a["planner"])
    result=run(**a);print(json.dumps(result,indent=2))
    if result["planner_error"]:raise SystemExit("Planner stopped: "+result["planner_error"])
if __name__=="__main__":main()
