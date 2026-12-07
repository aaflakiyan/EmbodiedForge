"""Station-local teaching in the existing floating-base physics.
Explicit retry restores a recorded simulation start; ordinary station selection never does.
"""
import copy,json
from pathlib import Path
from datetime import datetime
import numpy as np
import mujoco

class Teaching:
    def __init__(self,env,out=None):
        self.e=env
        self.out=Path(out or Path("runs/workshop")/datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        self.out.mkdir(parents=True,exist_ok=True)
        self.approved={};self.pending=None;self.rows=[];self.start=None;self.trace=[];self.method="analytical";self.batch=[];self.evaluating=False;self.scope=None;self.cache={}
    def snapshot(self):
        e=self.e;spec=mujoco.mjtState.mjSTATE_INTEGRATION
        x=np.empty(mujoco.mj_stateSize(e.model,spec));mujoco.mj_getState(e.model,e.data,x,spec)
        return dict(x=x,worker=copy.deepcopy({k:v for k,v in vars(e.worker).items() if k not in ("m","d","point")}),last=e.last.copy(),history=copy.deepcopy(e.history),task=e.active_task)
    def restore(self,s):
        e=self.e
        if e.active_task!=s["task"] or e.stage not in ("working","finished","review"):raise ValueError("Practice reset is restricted to the currently docked station")
        mujoco.mj_setState(e.model,e.data,s["x"],mujoco.mjtState.mjSTATE_INTEGRATION)
        e.worker.__dict__.update(copy.deepcopy(s["worker"]));e.last=s["last"].copy();e.history=copy.deepcopy(s["history"])
        mujoco.mj_forward(e.model,e.data);e.stage="working";e.fallen=False;e.work_gains(True);self.trace=[];self.pending=None
        self.phase_entry={};e.path=[];e.status="Explicit same-station practice reset"
    def arrive(self):
        self.trace=[];self.pending=None;self.method="analytical";self.batch=[];self.evaluating=False;self.scope=None;self.phase_entry={};self.start=self.snapshot()
    def state(self):
        e=self.e;w=e.worker;d=e.data
        tips=d.site_xpos[w.sites].copy()
        if w.task=="button":tips[0]=d.site_xpos[w.press]
        rel=np.zeros((2,3));goal=np.zeros((2,3))
        for i in w.active:
            rel[i]=w.R.T@(tips[i]-w.centre(i));goal[i]=w.R.T@(w.goals[i]-tips[i])
        pos=w.R.T@(d.qpos[:3]-np.r_[w.station[:2],.79])
        return np.r_[d.qpos[w.q].ravel(),d.qvel[w.v].ravel()*.1,d.qpos[w.fj].ravel(),rel.ravel(),goal.ravel(),pos,d.qvel[:6]*.1,w.force.ravel()*.02]
    def before(self):
        w=self.e.worker
        if w.phase not in self.phase_entry:self.phase_entry[w.phase]=self.snapshot()
        return self.state(),w.phase,bool(w.manual)
    def action(self,before):
        e=self.e;w=e.worker
        if w.manual or self.method=="analytical":return
        rs=self.approved.get((w.task,w.phase),[])
        if not rs:return # labelled analytical fallback, never claimed as learned action
        s=before[0];key=(w.task,w.phase)
        if key not in self.cache:
            x=np.concatenate([r["s"] for r in rs]);a=np.concatenate([r["a"] for r in rs]);mean=x.mean(0);scale=np.maximum(x.std(0),.05)
            z=(x-mean)/scale;v=np.c_[z,np.ones(len(z))]
            coef=np.linalg.solve(v.T@v+.1*np.eye(v.shape[1]),v.T@a)
            self.cache[key]=(x,a,mean,scale,coef)
        x,a,mean,scale,coef=self.cache[key]
        if self.method=="recorded":
            a=rs[-1]["a"][min(w.phase_ticks,len(rs[-1]["a"])-1)]
        else:
            scale=np.maximum(x.std(0),.05)
            if self.method=="retrieval":
                a=a[np.argmin(np.mean(((x-s)/scale)**2,axis=1))]
            elif self.method=="bc":
                # Small ridge-regression policy, fitted from approved 28-D actions.
                query=np.r_[(s-mean)/scale,1.];a=query@coef
            else:return
        r=e.model.jnt_range[w.j];fr=e.model.jnt_range[w.fj]
        # Use bounded measured-state increments, not joint-state assignment.
        e.data.ctrl[w.a]=np.clip(e.data.qpos[w.q]+np.clip(a[:14].reshape(2,7),-.24,.24),r[:,:,0],r[:,:,1])
        e.data.ctrl[w.fa]=np.clip(a[14:].reshape(2,7),fr[:,:,0],fr[:,:,1])
        self.selected="learned "+self.method
    def after(self,before,a):
        w=self.e.worker;s,phase,human=before
        self.trace.append(dict(s=s,a=a.copy(),phase=phase,human=human,contact=bool(w.table_hit),completed=bool(not w.failure and not w.table_hit and (w.done or w.phase!=phase)),selected="human" if human else getattr(self,"selected","analytical")))
        self.selected="analytical"
    def finish(self,reason=""):
        w=self.e.worker
        if not self.trace:return
        segments=[]
        for i,row in enumerate(self.trace):
            if i==0 or row["phase"]!=self.trace[i-1]["phase"]:segments.append([])
            segments[-1].append(row)
        records=[]
        for seg in segments:
            records.append(dict(phase=seg[0]["phase"],s=np.stack([r["s"] for r in seg]),a=np.stack([r["a"] for r in seg]),
                human=sum(r["human"] for r in seg),eligible=bool(seg[-1]["completed"] and not any(r["contact"] for r in seg)),
                selected=[r["selected"] for r in seg],contacts=sum(r["contact"] for r in seg)))
        row=dict(task=w.task,method=self.method,success=bool(w.done and not w.failure),reason=reason or w.message,phase=w.phase,
            evaluation=self.evaluating,scope=self.scope or "whole task",action_sources={k:sum(r["selected"]==k for r in self.trace) for k in set(r["selected"] for r in self.trace)},skills=[dict(id=i,phase=r["phase"],steps=len(r["s"]),human=r["human"],eligible=r["eligible"],contacts=r["contacts"]) for i,r in enumerate(records)])
        idx=len(self.rows);row["data"]=f"attempt-{idx:04d}.npz"
        np.savez_compressed(self.out/row["data"],states=np.stack([r["s"] for r in self.trace]),actions=np.stack([r["a"] for r in self.trace]),phases=np.array([r["phase"] for r in self.trace]),sources=np.array([r["selected"] for r in self.trace]))
        self.rows.append(row);self.trace=[]
        if self.evaluating:row["review"]="evaluation only"
        elif any(r["human"] for r in records):
            row["review"]="pending";self.pending=(row,records);self.e.stage="review";w.freeze()
        else:
            row["review"]="autonomous verified";self.accept(row,records,[i for i,r in enumerate(records) if r["eligible"]])
        self.save()
    def accept(self,row,records,ids):
        for i in ids:
            r=records[i]
            if not r["eligible"]:raise ValueError("Incomplete/contact-contaminated phase")
            self.approved.setdefault((row["task"],r["phase"]),[]).append(r);self.cache.pop((row["task"],r["phase"]),None)
        row["approved"]=list(ids)
    def review(self,decision,ids=()):
        if self.pending is None:raise ValueError("No pending demonstration")
        row,rs=self.pending
        if decision=="accept":
            if not ids or len(set(ids))!=len(ids) or any(not 0<=i<len(rs) or not rs[i]["eligible"] for i in ids):raise ValueError("Select verified phases")
            self.accept(row,rs,ids)
        elif decision not in ("discard","redo"):raise ValueError("Unknown decision")
        row["review"]=decision;self.pending=None;self.e.stage="finished";self.save()
        if decision=="redo":self.retry("analytical")
    def retry(self,method="analytical",scope=None):
        if self.pending:raise ValueError("Review demonstration first")
        if method not in ("analytical","recorded","retrieval","bc"):raise ValueError("Unknown method")
        if method!="analytical" and not any(k[0]==self.e.active_task for k in self.approved):raise ValueError("Approve at least one verified skill for this task first")
        if self.start is None:raise ValueError("Navigate to a station first")
        snap=self.start
        if scope:
            snap=self.phase_entry.get(scope)
            if snap is None:raise ValueError("No recorded phase entry")
        self.restore(snap);self.method=method;self.scope=scope
    def practice(self,n=3):
        self.batch=[("analytical",i) for i in range(1,n)];self.evaluating=False;self.retry()
    def compare(self):
        if not any(k[0]==self.e.active_task for k in self.approved):raise ValueError("Approve a verified skill first")
        self.batch=[(m,0) for m in ("retrieval","bc","recorded")];self.evaluating=True;self.retry("analytical")
    def next(self):
        if self.pending:return
        if self.batch:
            method,variant=self.batch.pop(0);self.retry(method)
            self.e.worker.variant=variant
        else:self.evaluating=False
    def save(self):
        (self.out/"session.json").write_text(json.dumps(dict(attempts=self.rows,approved_counts={f"{t}:{p}":len(rs) for (t,p),rs in self.approved.items()}),indent=2),encoding="utf-8")
