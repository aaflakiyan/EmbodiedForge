"""PRISM v1: approved demonstration retrieval, object-relative replay and 28-D chunk BC.
No object attachment or state restoration during a rollout. All trials use physics.
"""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch import nn
from .mentor_models import state
from .g1 import MAX_DELTA
from .mentor import MentorEnv,PROFILES
from .assist import with_targets
from .prism_methods import METHODS,COMPARE,LEARNED,Baselines,train_baselines,choose,progress_error,probes
import time
from .prism_domains import scenario
from .prism_context import restore
from .prism_recipe import Recipe
from .prism_program import candidates as program_candidates
from .prism_geometry import geometry_candidates,preshape_candidates,diagnostics

PROTOCOL="prism-v1"
CHUNK=8

def load_approved(folder,task=None):
    folder=Path(folder)
    session=json.loads((folder/"session.json").read_text(encoding="utf-8"))
    actual=session["contract"]["task"]
    if task is not None and task!=actual:raise ValueError("Task mismatch")
    records=[]
    for row in session.get("practice",[]):
        review=row.get("review",{})
        if review.get("status")!="accepted":continue
        file=folder/row["data"]
        if file.parent.resolve()!=folder.resolve():raise ValueError("Invalid recording path")
        with np.load(file,allow_pickle=False) as d:
            s=d["states"];a=d["actions"];n=d["next_states"];f=d["finger_commands"];src=d["sources"]
            rot=d["next_hand_rotation"] if "next_hand_rotation" in d else None
            contexts={}
            if "phase_contexts" in d:
                meta=json.loads(str(d["phase_contexts"]));contexts={int(i):(x.copy(),meta[str(i)]) for i,x in zip(d["context_indices"],d["context_states"])}
            if not (s.shape==n.shape==(len(a),87) and a.shape==f.shape==(len(a),14) and len(src)==len(a)):raise ValueError("Invalid recording shapes")
            if not all(np.isfinite(x).all() for x in (s,a,n,f)):raise ValueError("Nonfinite recording")
            cursor=0;prefix=[]
            for sk in row["skills"]:
                start=sk.get("start_index",cursor);end=sk.get("end_index_exclusive",start+sk["steps"]);cursor=end
                if not (0<=start<=end<=len(a) and end-start==sk["steps"]):raise ValueError("Invalid phase range")
                if not sk["eligible"] or end==start:continue
                trace=row.get("trace",[])[start:end]
                if len(trace)!=end-start or any(t.get("table_contact",False) for t in trace) or not trace[-1]["phase_completed"]:continue
                record=dict(phase=sk["phase"],s=s[start:end].copy(),a=np.concatenate([a[start:end],f[start:end]],axis=1),
                    next=n[start:end].copy(),human=(src[start:end]=="human"),rotation=None if rot is None else rot[start:end].copy(),
                    seed=row["seed"],profile=row["profile"],height=row.get("height",session.get("height")),source=row["data"],start=start,
                    full=bool(review.get("full_training")),origin="approved",context=contexts.get(start))
                if sk["id"] in review["selected"]:
                    records.append(dict(record,replay_prefix=list(prefix)))
                # Only clean, physically completed context from this accepted episode.
                # Never returned as a standalone training record unless selected.
                prefix.append(dict(record,origin="replay-only context"))
    return actual,records

def features(s):
    # Object-relative tip and goal vectors in addition to body configuration.
    x=np.asarray(s,np.float32)
    return np.concatenate([x[...,0:28],x[...,28:34]-x[...,51:57],x[...,34:40]-x[...,28:34],
                           x[...,47:51],x[...,57:87]],axis=-1)

def limits(env):
    r=env.model.jnt_range[env.hand_joint_ids].reshape(14,2)
    return np.concatenate([np.full(14,-MAX_DELTA),r[:,0]]),np.concatenate([np.full(14,MAX_DELTA),r[:,1]])

class ChunkNet(nn.Module):
    def __init__(self,dim):
        super().__init__();self.net=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,CHUNK*28))
    def forward(self,x):return torch.tanh(self.net(x)).reshape(-1,CHUNK,28)

def train(records,lo,hi,epochs=40,seed=0,progress=None,extra_methods=()):
    """Phase-specific masked action chunks. A single episode is training, not validation."""
    torch.set_num_threads(2);torch.manual_seed(seed)
    bank={};groups=defaultdict(list)
    for r in records:groups[r["phase"]].append(r)
    for phase,rs in groups.items():
        xx=[];yy=[];mm=[];ww=[]
        for r in rs:
            x=features(r["s"]);y=np.clip(2*(r["a"]-lo)/(hi-lo)-1,-1,1)
            for i in range(len(x)):
                n=min(CHUNK,len(x)-i);chunk=np.zeros((CHUNK,28),np.float32);chunk[:n]=y[i:i+n]
                mask=np.zeros(CHUNK,np.float32);mask[:n]=1
                weight=np.zeros(CHUNK,np.float32);weight[:n]=np.where(r["human"][i:i+n],4.,1.)
                xx.append(x[i]);yy.append(chunk);mm.append(mask);ww.append(weight)
        x=torch.tensor(np.array(xx),dtype=torch.float32);y=torch.tensor(np.array(yy),dtype=torch.float32)
        mask=torch.tensor(np.array(mm));weight=torch.tensor(np.array(ww))
        mean=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.02)
        net=ChunkNet(x.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.001)
        for ep in range(epochs):
            total=0.
            for idx in torch.randperm(len(x)).split(128):
                pred=net((x[idx]-mean)/scale)
                err=(pred-y[idx]).square().mean(-1);w=mask[idx]*weight[idx]
                loss=(err*w).sum()/w.sum().clamp_min(1)
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
                total+=float(loss.detach())*len(idx)
            if progress:progress(phase,ep+1,epochs,total/len(x))
        bank[phase]=dict(weights=net.state_dict(),mean=mean,scale=scale,loss=total/len(x),segments=len(rs),
            human_steps=sum(int(r["human"].sum()) for r in rs),steps=sum(len(r["a"]) for r in rs),
            approved_segments=sum(r.get("origin")=="approved" for r in rs),generated_segments=sum(r.get("origin")=="generated" for r in rs))
    return dict(protocol=PROTOCOL,lo=torch.tensor(lo,dtype=torch.float32),hi=torch.tensor(hi,dtype=torch.float32),bank=bank,
        baselines=train_baselines(records,features,lo,hi,epochs,seed,progress,extra_methods) if extra_methods else {})

class Policy:
    def __init__(self,d):
        if d["protocol"]!=PROTOCOL:raise ValueError("Incompatible PRISM checkpoint")
        self.lo=d["lo"].numpy();self.hi=d["hi"].numpy();self.nets={};self.baselines=Baselines(d.get("baselines",{}))
        for phase,r in d["bank"].items():
            n=ChunkNet(len(r["mean"]));n.load_state_dict(r["weights"]);self.nets[phase]=(n.eval(),r["mean"],r["scale"])
    @torch.no_grad()
    def chunk(self,phase,s):
        net,mean,scale=self.nets[phase]
        p=net((torch.tensor(features(s))[None]-mean)/scale)[0].numpy()
        return self.lo+(p+1)*.5*(self.hi-self.lo)

def reference(r,env,o,index,offset,relative,terminal=False):
    """Recorded arm increments or feedback tracking of demonstrated hand translations.
    Offset is fixed at phase entry so transport does not chase its own object.
    """
    if not relative:return r["a"][index].copy()
    target=r["next"][index,28:34].reshape(2,3).copy()+offset
    pre=r["s"][index,28:34].reshape(2,3)+offset
    obs=with_targets(o,target)
    J=env.jacobian()
    # Track the demonstration at the measured pace, rather than assuming exact time alignment.
    err=(pre-o["tips"]).ravel()
    if terminal:
        err=(target-o["tips"]).ravel()
        if r["rotation"] is not None and env.phase!="clearance":
            obs["orientation"]=r["rotation"][index];obs["orientation_arms"]=env.active
            arm=env.pose_action(obs)
        else:arm=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(6),.8*err)
    else:
        correction=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(6),.6*err)
        arm=r["a"][index,:14]+correction
    arm=arm*min(1.,MAX_DELTA/max(np.max(np.abs(arm)),1e-9))
    return np.concatenate([arm,r["a"][index,14:]])

def phase_offset(r,env,o):
    old=r["s"][0];now=state(env,o);offset=np.zeros((2,3))
    for i in env.active:
        if env.phase=="clearance":offset[i]=[0,0,env.height-(r["height"] if r["height"] is not None else env.height)]
        elif env.phase in ("carry","lower","release","retreat"):
            offset[i]=(now[34:40]-old[34:40]).reshape(2,3)[i]
        else:
            k=0 if env.task in ("drawer","button") else i
            offset[i]=(now[51:57]-old[51:57]).reshape(2,3)[k]
    return offset

class Trial:
    def __init__(self,env,task,records,method,seed,height,steps,scope=None,policy=None,source=None,condition="nominal",isolated=False,recipe=None):
        if method not in METHODS:raise ValueError("Unknown method")
        self.env=env;self.task=task;self.records=records;self.method=method;self.seed=seed;self.height,self.domain=scenario(task,height,condition);self.condition=condition;self.steps=steps;self.scope=scope
        if recipe is not None and method!="adaptive":raise ValueError("Recipes apply only to adaptive PRISM")
        self.recipe=recipe or Recipe()
        if not isinstance(self.recipe,Recipe):raise TypeError("Expected Recipe")
        self.policy=policy;self.done=False;self.result=None;self.trace=[];self.generated=[];self.segment=[];self.index=0;self.r=None;self.offset=None;self.queue=[];self.reached=False
        self.source=source;self.generator=torch.Generator().manual_seed(int(seed));self.inference=[];self.ref_index=0
        pool=[r for r in records if source is None or r["source"]==source]
        if not pool and method not in ("pose","adaptive"):raise ValueError("No approved records")
        if method=="recorded" and scope is None and (source is None or not all(r["full"] for r in pool)):
            raise ValueError("Exact whole-task replay requires one approved complete recording. Select a phase instead.")
        self.pool=pool
        self.prefix_context=[]
        if method=="recorded" and scope and not isolated:
            match=next((r for r in pool if r["phase"]==scope),None)
            if match is not None:self.prefix_context=match.get("replay_prefix",[])
        self.profile=pool[0]["profile"] if method=="recorded" else 0
        self.isolated=bool(isolated)
        if self.isolated:
            if not scope or condition!="nominal" or source is None:raise ValueError("Isolated replay requires one recorded phase and nominal condition")
            matches=[r for r in pool if r["phase"]==scope and r.get("context") is not None]
            if not matches:raise ValueError("No phase-entry snapshot. Record a new demonstration or use ordinary replay.")
            rec=matches[0];self.profile=rec["profile"]
            if seed!=rec["seed"] or abs(self.height-rec["height"])>1e-8:raise ValueError("Use original seed and height for isolated replay")
        env.profile=PROFILES[self.profile];self.o=env.reset_task(task,self.height,seed,domain=self.domain);self.phase=None
        if self.isolated:self.o=restore(env,*rec["context"])
        self.start_step=env.step_count
    def finish(self,reason,ok=False):
        self.done=True;self.result=dict(method=self.method,seed=self.seed,height=self.height,scope=self.scope or "whole task",success=bool(ok),condition=self.condition,domain=self.domain,
            phase=self.env.phase,steps=self.env.step_count-self.start_step,start_mode="recorded phase reset" if self.isolated else "full scene reset",reason=reason,phase_reached=self.reached,selected_source=self.source,
            verified_segments=[r["phase"] for r in self.generated],trace=self.trace,metrics=self.env.metrics(),
            recipe=self.recipe.config() if self.method=="adaptive" else None,recovery_actions=sum(":blocked:" in t.get("selected","") for t in self.trace),prediction_calls=sum(len(t.get("scores",[])) for t in self.trace),
            diagnostics=diagnostics(self.env,self.o),
            predicted_collision_links=dict(__import__("collections").Counter(link for t in self.trace for s in t.get("scores",[]) for link in s.get("table_links",[]))),
            inference_p95_ms=float(np.percentile(self.inference,95))*1000 if self.inference else None,
            selected_actions=dict(__import__("collections").Counter(t.get("selected",t["method"]) for t in self.trace)))
    def step(self):
        if self.done:return
        e=self.env;p=e.phase;o=self.o
        if p!=self.phase:
            self.phase=p;self.index=0;self.ref_index=0;self.queue=[];self.segment=[];self.best_progress=float("inf");self.stalled=0;self.recovery_actions=0
            if p==self.scope:self.reached=True
            choices=[r for r in self.pool if r["phase"]==p]
            if self.method=="recorded" and self.scope and not self.reached:
                context=[r for r in self.prefix_context if r["phase"]==p]
                if context:choices=context
            # Human-corrected segment preferred; exact replay chooses a single source.
            self.r=max(choices,key=lambda r:(int(r["human"].sum()>0),int(r["human"].sum()))) if choices else None
            self.offset=phase_offset(self.r,e,o) if self.r is not None else None
        prefix=bool(self.scope and not self.reached)
        method=self.method;selected=method;scores=[];clock=time.perf_counter()
        if prefix:method="recorded" if self.method=="recorded" and self.r is not None else "pose"
        selected=method
        lo,hi=limits(e)
        base=None
        if method in ("pose","adaptive"):
            obs=o
            if method=="adaptive":
                # Modify only the controller's transient observation. The live
                # env target/phase verifier remains untouched for every recipe.
                if self.recipe.approach_lift_m and p in ("approach","engage"):
                    t=o["targets"].copy()
                    for i in e.active:
                        distance=float(np.linalg.norm(t[i]-o["tips"][i]))
                        t[i,2]+=self.recipe.approach_lift_m*min(1.,max(0.,(distance-.03)/.10))
                    obs=with_targets(o,t)
                if self.recipe.wrist_pitch_deg and p in ("engage","close","lift") and e.task!="button":
                    obs=dict(obs)
                    theta=np.deg2rad(self.recipe.wrist_pitch_deg)
                    rot=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
                    obs["orientation"]=np.repeat(rot[None],2,axis=0);obs["orientation_arms"]=e.active
            a=e.pose_action(obs)*(self.recipe.arm_scale if method=="adaptive" else 1.)
            base=np.r_[a,e.finger_targets(o["grip"]).ravel()]
        ref=None;target=None;reference_rotation=None
        if self.r is not None and method in ("relative","hybrid","adaptive"):
            j=min(self.ref_index,len(self.r["a"])-1)
            terminal=self.ref_index>=len(self.r["a"])
            ref=reference(self.r,e,o,j,self.offset,True,terminal)
            target=self.r["next"][j,28:34].reshape(2,3)+self.offset
            if self.r["rotation"] is not None:reference_rotation=self.r["rotation"][j]
        if method=="recorded":
            if self.r is None or self.index>=len(self.r["a"]):self.finish("Recorded phase exhausted without verified transition");return
            a=self.r["a"][self.index].copy()
        elif method=="relative":
            if ref is None:self.finish("No approved phase: "+p);return
            a=ref
        elif method=="pose":a=base
        elif method=="adaptive":
            # Prefer analytical geometry when contact-free motion is already solved.
            if p=="clearance":
                candidates=[("analytical",base),("half analytical",np.r_[.5*base[:14],base[14:]])]
            else:
                candidates=[("analytical",base)]
                if ref is not None:candidates.append(("reference",ref))
                if self.policy is not None and p in self.policy.nets:
                    pred=self.policy.chunk(p,state(e,o))[0]
                    candidates.append(("learned",pred))
                    if ref is not None:candidates.append(("residual blend",np.r_[.7*ref[:14]+.3*pred[:14],pred[14:]]))
                if self.policy is not None and self.policy.baselines.available(p,"nearest"):
                    pred=self.policy.baselines.propose(p,"nearest",features(state(e,o)),self.generator)[0]
                    candidates.append(("retrieval",lo+(pred+1)*.5*(hi-lo)))
            progress=progress_error(e,o)
            if progress<self.best_progress-.001:self.best_progress=progress;self.stalled=0
            else:self.stalled+=1
            searching=self.stalled>=self.recipe.stall_intervals and p!="clearance"
            if searching:candidates+=probes(e,o,base,ref)
            candidates+=program_candidates(e,o,base,self.recipe.rules,searching)
            if self.recipe.geometry_candidates:candidates+=geometry_candidates(e,o,base)
            if self.recipe.preshape_candidates:candidates+=preshape_candidates(e,o,base)
            # A fast clearance still checks the identical two-interval physics horizon.
            # Only skip alternative ranking if the primary candidate is predicted safe.
            first=candidates[:1] if p=="clearance" and self.recipe.fast_clearance else candidates
            a,selected,scores=choose(e,o,first,lo,hi,target if p in ("engage","close") else None,reference_rotation,searching,self.recipe.probe_slack,clearance_margin=self.recipe.preshape_candidates)
            if a is None and len(first)<len(candidates):
                a,selected,extra=choose(e,o,candidates[1:],lo,hi,probe_slack=self.recipe.probe_slack);scores+=extra
            if a is None and not searching and p!="clearance":
                alternatives=probes(e,o,base,ref)
                if alternatives:
                    a,selected,extra=choose(e,o,alternatives,lo,hi,target if p in ("engage","close") else None,reference_rotation,True,self.recipe.probe_slack,clearance_margin=self.recipe.preshape_candidates);scores+=extra
            # Failure-conditioned recovery uses the CURRENT physical state.
            # Bounded to four selected recovery actions per phase; no reset.
            if a is None and self.recovery_actions<4:
                recovery=program_candidates(e,o,base,self.recipe.rules,searching,blocked=True)
                if recovery:
                    a,selected,extra=choose(e,o,recovery,lo,hi,probe_slack=self.recipe.probe_slack);scores+=extra
                    if a is not None:self.recovery_actions+=1
            if a is None:
                self.inference.append(time.perf_counter()-clock)
                self.trace.append(dict(step=e.step_count,phase=p,next_phase=p,method=method,selected=selected,scores=scores,prefix=prefix,contact=False,blocked=True,finger_force_n=o["finger_force"].tolist()))
                self.finish(selected);return
        else:
            available=self.policy is not None and (p in self.policy.nets if method in ("chunk","hybrid") else self.policy.baselines.available(p,method))
            if not available:self.finish("No trained "+method+" phase model: "+p);return
            if not self.queue:
                if method in ("chunk","hybrid"):chunk=self.policy.chunk(p,state(e,o))
                else:
                    x=self.policy.baselines.propose(p,method,features(state(e,o)),self.generator)
                    chunk=lo+(x+1)*.5*(hi-lo)
                # Short feedback horizon at contact; two steps in free motion.
                horizon=1 if p in ("engage","close","lift","lower","release","press","pull") else 2
                self.queue=list(chunk[:horizon])
            a=self.queue.pop(0).copy()
            if method=="hybrid" and ref is not None:a[:14]=.5*(a[:14]+ref[:14])
        a=np.clip(a,lo,hi);self.inference.append(time.perf_counter()-clock)
        before=state(e,o)
        e.manual_fingers=a[14:].reshape(2,7).copy()
        self.o,hit=e.step_task(a[:14])
        after=state(e,self.o);self.index+=1
        if self.r is not None:
            # Allow a terminal hold to settle rather than fail at a fixed demo length.
            j=min(self.ref_index,len(self.r["a"])-1)
            target=self.r["next"][j,28:34].reshape(2,3)+self.offset
            if self.ref_index<len(self.r["a"]) and (np.max(np.linalg.norm(self.o["tips"][list(e.active)]-target[list(e.active)],axis=1))<.025 or self.index>2*(self.ref_index+1)):
                self.ref_index+=1
        self.trace.append(dict(step=e.step_count,phase=p,next_phase=e.phase,method=method,selected=selected,scores=scores,prefix=prefix,replay_only_context=bool(prefix and method=="recorded" and self.r is not None and self.r.get("origin")=="replay-only context"),stalled_intervals=self.stalled if method=="adaptive" else None,contact=bool(hit),finger_force_n=self.o["finger_force"].tolist(),finger_motor_targets=e.data.ctrl[e.hand_a].ravel().tolist()))
        self.segment.append((before,a.copy(),after))
        if method=="recorded":
            expected=self.r["next"][self.index-1];self.trace[-1]["replay_tip_error_m"]=float(np.max(np.linalg.norm((after[28:34]-expected[28:34]).reshape(2,3),axis=1)))
            self.trace[-1]["replay_finger_error_rad"]=float(np.max(np.abs(after[59:73]-expected[59:73])))
        completed=bool(not hit and not e.failure and (e.done or e.phase!=p) and (p!="release" or not np.any(self.o["finger_force"]>.04)))
        if completed:
            s,a,n=map(np.array,zip(*self.segment))
            self.generated.append(dict(phase=p,s=s,a=a,next=n,human=np.zeros(len(a),bool),rotation=None,seed=self.seed,profile=self.profile,height=self.height,source="generated",origin="generated"))
        if e.failure or hit:self.finish(e.failure or "Table contact");return
        if self.scope and self.reached and (e.done or e.phase!=p):
            self.finish("Verified phase" if completed else "Phase transition not verified",completed);return
        if e.done:self.finish("Verified physical task",True);return
        if e.step_count-self.start_step>=self.steps:self.finish("Step budget exhausted")
