"""Declarative, editable manipulation plans and controller configurations.

All positions in metres. Task stages are explicit commands, not language-model output.
"""
import math
import numpy as np

PROTOCOL="composable-v3"
LEARNED=("bc","act","diffusion")
SOURCES=("dls","pose",*LEARNED)
def reach(left=(.37,.18,.14),right=(.37,-.18,.14)):
    return {"kind":"reach","left":list(left),"right":list(right)}
def push(goal=(.49,.18),start=(.41,.18)):
    return {"kind":"push","goal":list(goal),"start":list(start)}
PRESETS={
    "reach":{"name":"Bimanual reach","stages":[reach()]},
    "asymmetric":{"name":"Asymmetric two-arm coordination","stages":[reach((.35,.16,.18),(.40,-.20,.14)),reach((.41,.22,.14),(.35,-.13,.20)),reach()]},
    "push":{"name":"Physical block push","stages":[push()]},
    "sort":{"name":"Two-stage block routing","stages":[push((.47,.18)),push((.50,.23))]},
    "compose":{"name":"Reach → push → inspect","stages":[reach((.34,.18,.20),(.34,-.18,.20)),push(),reach((.35,.18,.22),(.35,-.18,.22))]},
}
def vec(values,n,lo,hi):
    a=np.asarray(values,dtype=float)
    if a.shape!=(n,) or not np.isfinite(a).all() or np.any(a<lo) or np.any(a>hi):
        raise ValueError(f"Expected {n} finite coordinates between {lo} and {hi}")
    return a.tolist()
def validate_plan(plan):
    if not isinstance(plan,dict):raise ValueError("Expected a task object")
    name=plan.get("name","Custom task")
    if not isinstance(name,str) or not 1<=len(name)<=80:raise ValueError("Task name: 1–80 characters")
    stages=plan.get("stages",[])
    if not isinstance(stages,list) or not 1<=len(stages)<=12:raise ValueError("Use 1–12 stages")
    clean=[]
    for s in stages:
        if s["kind"]=="reach":
            clean.append({"kind":"reach","left":vec(s["left"],3,[.33,.10,.10],[.47,.30,.30]),
                          "right":vec(s["right"],3,[.33,-.30,.10],[.47,-.10,.30])})
        elif s["kind"]=="push":
            clean.append({"kind":"push","goal":vec(s["goal"],2,[.40,.10],[.58,.28]),
                          "start":vec(s.get("start",[.41,.18]),2,[.39,.12],[.46,.24])})
        else:raise ValueError("Supported primitives: reach, push")
    return {"name":name,"stages":clean}

CONTROLLERS={
    "classical":{"sources":["dls"],"strategy":"direct","horizon":1,"guard":False},
    "pose":{"sources":["pose"],"strategy":"direct","horizon":1,"guard":False},
    "bc":{"sources":["bc"],"strategy":"direct","horizon":1,"guard":False},
    "act":{"sources":["act"],"strategy":"direct","horizon":1,"guard":False},
    "diffusion":{"sources":["diffusion"],"strategy":"direct","horizon":1,"guard":False},
    "predictive":{"sources":["pose"],"strategy":"predict","horizon":3,"guard":True},
    "hybrid":{"sources":["pose","act"],"strategy":"predict","horizon":3,"guard":True},
}
def validate_controller(config):
    sources=list(dict.fromkeys(config["sources"]))
    if not sources or any(s not in SOURCES for s in sources):raise ValueError("Select at least one known action source")
    strategy=config["strategy"];h=config["horizon"];guard=config["guard"]
    if strategy not in ("direct","blend","predict"):raise ValueError("Unknown controller strategy")
    if strategy=="direct" and len(sources)!=1:raise ValueError("Direct needs exactly one source")
    if type(h)!=int or not 1<=h<=4 or type(guard)!=bool:raise ValueError("Lookahead must be 1–4 control steps")
    if strategy!="predict" and guard:raise ValueError("Contact rejection requires predictive selection")
    return {"sources":sources,"strategy":strategy,"horizon":h,"guard":guard}
