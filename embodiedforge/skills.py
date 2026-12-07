"""Phase-level experience and policies. A transition is not whole-task success."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from .mentor_models import fit,Learner,PROTOCOL

PHASES={
 "button":("clearance","approach","press"),
 "drawer":("clearance","approach","engage","close","pull","release","retreat"),
}
PICK=("clearance","approach","engage","close","lift","carry","lower","release","retreat")
def phases(task):return PHASES.get(task,PICK)

def segments(trace,s,a,nxt):
    """Group contiguous transitions by pre-action phase; never join adjacent episodes."""
    out=[];i=0
    while i<len(trace):
        phase=trace[i]["from_phase"];j=i+1
        while j<len(trace) and trace[j]["from_phase"]==phase:j+=1
        last=trace[j-1]
        out.append(dict(phase=phase,success=bool(last["phase_completed"] and not any(t.get("table_contact",False) for t in trace[i:j])),
             human=any(t["source"]=="human" for t in trace[i:j]),
             s=s[i:j],a=a[i:j],next=nxt[i:j],steps=j-i))
        i=j
    return out

def competency(task,records):
    rows=[]
    for p in phases(task):
        ss=[r for r in records if r["phase"]==p]
        auto=[r for r in ss if not r["human"]]
        assisted=[r for r in ss if r["human"]]
        n=len(auto);k=sum(r["success"] for r in auto)
        # Beta(1,1) posterior mean; a small-sample estimate, not a safety guarantee.
        mean=(k+1)/(n+2)
        status="unattempted" if not ss else "reliable so far" if n>=3 and k==n else "needs practice" if n and k<n else "uncertain"
        rows.append(dict(phase=p,attempts=n,successes=k,assisted_attempts=len(assisted),
             assisted_successes=sum(r["success"] for r in assisted),posterior_mean=mean,status=status))
    return rows

def bottleneck(task,records):
    # Prioritise observed autonomous failures, never treat an unreached phase as failure.
    rows=[r for r in competency(task,records) if r["attempts"]>r["successes"]]
    return min(rows,key=lambda r:(r["posterior_mean"],-r["attempts"]))["phase"] if rows else None

class SkillBank:
    def __init__(self,task,models=None):self.task=task;self.models=models or {}
    def get(self,phase):return self.models.get(phase)
    def save(self,path):
        # Single portable bundle, independent of session data.
        torch.save(dict(protocol=PROTOCOL,kind="phase-bank-v1",task=self.task,
            models={p:dict(nets=[n.state_dict() for n in m.nets],validation=m.validation) for p,m in self.models.items()}),path)
    @classmethod
    def load(cls,path,task):
        from .mentor_models import Net
        d=torch.load(path,map_location="cpu",weights_only=True)
        if d.get("protocol")!=PROTOCOL or d.get("kind")!="phase-bank-v1" or d.get("task")!=task:raise ValueError("Incompatible phase bank or task")
        models={}
        for p,entry in d["models"].items():
            if p not in phases(task):raise ValueError("Unexpected phase")
            nets=[]
            for weights in entry["nets"]:
                n=Net();n.load_state_dict(weights);nets.append(n.eval())
            models[p]=Learner(nets,entry["validation"])
        return cls(task,models)

def fit_bank(task,records,epochs,seed,progress=None):
    bank=SkillBank(task)
    eligible=[]
    for p in phases(task):
        ss=[r for r in records if r["phase"]==p and len(r["a"])]
        if len(ss)>=3 and sum(r["success"] for r in ss)>=2:eligible.append((p,ss))
    for i,(p,ss) in enumerate(eligible):
        def notify(n,total,loss):
            if progress:progress(i*2*epochs+n,len(eligible)*2*epochs,loss)
        bank.models[p]=fit(ss,epochs,seed+i,notify)
    return bank
