"""Restricted policy-program language. No generated Python, eval, imports or state writes."""
from dataclasses import dataclass
import math
import numpy as np
from .assist import with_targets

PHASES=("clearance","approach","engage","close","lift","carry","lower","release","retreat","press","pull")
OPS=("offset","pitch","partial_open","slow","hold")
TRIGGERS=("always","stalled","blocked")

@dataclass(frozen=True)
class Rule:
    phase:str
    trigger:str
    op:str
    axis:int=2
    amount:float=0.
    def __post_init__(self):
        if self.phase not in PHASES or self.trigger not in TRIGGERS or self.op not in OPS:raise ValueError("Unknown rule primitive")
        if type(self.axis) is not int or self.axis not in (0,1,2):raise ValueError("Invalid axis")
        if type(self.amount) not in (int,float) or not math.isfinite(self.amount):raise ValueError("Invalid rule amount")
        bounds={"offset":(-.035,.035),"pitch":(-15.,15.),"partial_open":(.05,.5),"slow":(.25,.9),"hold":(0.,0.)}
        lo,hi=bounds[self.op]
        if not lo<=self.amount<=hi:raise ValueError("Rule outside allowed bounds")
        if self.op=="partial_open" and self.phase not in ("approach","engage","close"):raise ValueError("Opening is limited to pre-lift phases")
        if self.op=="offset" and self.axis==2 and self.amount<0:raise ValueError("No downward exploratory offset")
        if self.op=="pitch" and self.phase not in ("approach","engage","close"):raise ValueError("Exploratory wrist rotation is limited to pre-lift phases")

def candidates(env,o,base,rules,stalled,blocked=False):
    """Compose alternatives using observation copies. Only the existing predictor may select one."""
    result=[];active=list(env.active)
    for i,r in enumerate(rules):
        if r.phase!=env.phase:continue
        if blocked!=(r.trigger=="blocked"):continue
        if r.trigger=="stalled" and not stalled:continue
        a=base.copy()
        if r.op=="offset":
            target=o["tips"].copy();target[active,r.axis]+=r.amount
            obs=with_targets(o,target);obs["orientation"]=env.tip_rotations();obs["orientation_arms"]=env.active
            a[:14]=env.pose_action(obs)
        elif r.op=="pitch":
            if env.task=="button":continue
            rot=env.tip_rotations();theta=np.deg2rad(r.amount)
            R=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
            for j in active:rot[j]=R@rot[j]
            obs=with_targets(o,o["tips"].copy());obs["orientation"]=rot;obs["orientation_arms"]=env.active
            a[:14]=env.pose_action(obs)
        elif r.op=="partial_open":
            f=a[14:].reshape(2,7);open_f=env.finger_targets(np.zeros(2))
            f[active]=(1-r.amount)*f[active]+r.amount*open_f[active]
        elif r.op=="slow":a[:14]*=r.amount
        elif r.op=="hold":a[:14]=0.
        if not np.isfinite(a).all():raise ValueError("Nonfinite policy candidate")
        result.append((f"agent rule {i}:{r.trigger}:{r.op}",a))
    return result
