"""Task-to-practice-to-verification engine. One bounded, auditable state machine."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,re
import numpy as np
import mujoco
from .g1 import MAX_DELTA
from .manipulation import ContactEnv,TASKS
from .policies import classical
from .assist import with_targets
from .mentor_models import state,fit,Learner,PROTOCOL

ALIASES={
 "pick_left":("pick up the orange block","pick and place with the left hand","left hand pick and place","move the orange block to the green goal"),
 "pick_right":("pick up the blue block","right hand pick and place","move the blue block to the green goal"),
 "dual_pick":("pick and place both blocks","move both blocks to their goals","two object pick and place"),
 "tray":("carry the tray with both hands","lift and carry the tray","move the tray with both hands"),
 "button":("press the button","press the spring loaded button","push the red button"),
 "drawer":("open the drawer","pull open the drawer"),
}
def normalize(s):return " ".join(re.sub(r"[^a-z0-9]+"," ",s.lower()).split())
def compile_task(text):
    n=normalize(text)
    for k,aliases in ALIASES.items():
        if n in {normalize(x) for x in (k,TASKS[k],*aliases)}:
            return dict(task=k,instruction=text,objective=TASKS[k])
    raise ValueError("Unsupported instruction. Use a listed task or its supported wording. No arbitrary task is silently substituted.")
PROFILES=(
 dict(name="standard",clearance=.20,approach=.075,scale=1.),
 dict(name="higher clearance",clearance=.25,approach=.095,scale=.8),
 dict(name="slow contact",clearance=.22,approach=.06,scale=.6),
 dict(name="object feedback",clearance=.23,approach=.08,scale=.8),
)
class MentorEnv(ContactEnv):
    def __init__(self,*args,**kw):
        self.profile=PROFILES[0];self.manual_grip=None
        super().__init__(*args,**kw)
    def desired(self):
        t,g=super().desired()
        if self.task not in ("button","drawer"):
            if self.phase=="clearance":
                for i in self.active:t[i,2]=self.height+self.profile["clearance"]
            elif self.phase=="approach":
                for i in self.active:t[i,2]+=self.profile["approach"]-.075
            elif self.phase in ("carry","lower") and self.profile["name"]=="object feedback":
                for i,n in self.objects.items():
                    p=self.position(n);half=.018 if self.task=="tray" else .025
                    goal=self.goals.mean(0) if self.task=="tray" else self.goals[i]
                    wanted=np.array([*goal,self.height+half+(.075 if self.phase=="carry" else .003)])
                    t[i]=self.data.site_xpos[self.sites[i]]+np.clip(wanted-p,-.10,.10)
        if self.manual_grip is not None:g=self.manual_grip.copy()
        return t,g
    def pose_action(self,o):return super().pose_action(o)*self.profile["scale"]

def capabilities(env,o):
    """Local Jacobian and joint bounds from the actual robot, not a language guess."""
    J=env.jacobian();limits=env.model.jnt_range[env.joints]
    q=o["q"];margin=np.minimum(q-limits[:,0],limits[:,1]-q)
    sv=np.linalg.svd(J,compute_uv=False)
    return dict(arms=2,arm_dof=14,tools="simulated contact adhesion pads",fixed_pelvis=True,
                active_arms=[int(i) for i in env.active],joint_margin_rad=float(np.min(margin)),
                jacobian_rank=int(np.linalg.matrix_rank(J)),smallest_singular_value=float(sv[-1]),
                initial_target_distance_m=np.linalg.norm(o["targets"]-o["tips"],axis=1).tolist(),
                limitations=["no locomotion","no dexterous fingers","privileged object geometry","local feasibility is not a reachability guarantee"])

def diagnosis(env,o,reason):
    phase=env.phase
    if "contact" in reason.lower() and "table" in reason.lower():hint="Table collision: start with a higher clearance and slower approach."
    elif phase in ("engage","lift") and not all(o["contact"][i] for i in env.active):hint="Intended pad contact missing or lost. Teach an aligned approach and lift."
    elif phase in ("carry","lower","release"):hint="Object transport or placement incomplete. Correct the hand position near the destination and release only after support."
    elif phase in ("clearance","approach"):hint="Approach stalled. Teach a collision-free route above the table."
    else:hint="Mechanism has not met its measured success criterion. Teach the remaining motion."
    return dict(phase=phase,reason=reason,hint=hint,contact=o["contact"].tolist(),
                error_m=np.linalg.norm(o["tips"]-o["targets"],axis=1).tolist())

def action(env,o,method,model=None):
    if method=="pose":return env.pose_action(o),dict(selected="pose",scores=[],blocked=False)
    z=state(env,o);c=[("pose",env.pose_action(o)),("dls",classical(env,o)),
        ("half pose",.5*env.pose_action(o)),("hold",np.zeros(14))]
    if model is not None and method in ("learned","hybrid"):
        a=model.propose(z)
        if method=="learned":c=[("learned",a)]
        else:c=[("learned",a),("blend",.5*(a+c[0][1]))]+c
    records=[]
    for name,a in c:
        p=env.predict_candidate(a,o,3)
        if model is not None and method in ("learned","hybrid"):
            pred,spread=model.predict(z,a)
            p["learned_tip_error_m"]=float(np.max(np.linalg.norm(pred[:6].reshape(2,3)-o["targets"],axis=1)))
            p["disagreement_m"]=float(np.mean(spread[:6]))
            if model.validation["rank_enabled"]:
                p["score"]+=.2*float(np.sum((pred[:6]-o["targets"].ravel())**2))+.2*float(np.sum(spread[:6]**2))
        records.append(dict(name=name,**p))
    safe=[i for i,r in enumerate(records) if not r["contact"]]
    if not safe:return np.zeros(14),dict(selected="predicted table contact",scores=records,blocked=True)
    i=min(safe,key=lambda i:records[i]["score"])
    return c[i][1],dict(selected=c[i][0],scores=records,blocked=False)

class Mentor:
    def __init__(self,env,out,attempts=5,steps=300,epochs=12,trials=2,library=None):
        if not 3<=attempts<=30 or not 1<=steps<=1000 or not 1<=epochs<=100 or not 1<=trials<=20:raise ValueError("Invalid experiment budget")
        self.env=env;self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.attempts=attempts;self.steps=steps;self.epochs=epochs;self.trials=trials
        self.stage="idle";self.message="Enter a supported instruction";self.model=None
        self.practice=[];self.evaluation=[];self.episodes=[];self.assistance=[];self.info={};self.obs=None
        self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.cycle=0
        self.train_seed=0;self.height=.8;self.manual_target=None;self.jog_steps=0
        self.auto_retry_remaining=1;self.library=Path(library) if library else None
        self.eval_seed_base=10000;self.reused=None;self.fit_progress=None
    def start(self,text,height=.8):
        if self.stage!="idle":raise ValueError("Start a new session for another task")
        self.contract=compile_task(text);self.height=float(height);self.task=self.contract["task"]
        if self.library:
            folder=self.library/self.task
            manifest=folder/"manifest.json"
            if manifest.is_file():
                try:
                    meta=json.loads(manifest.read_text(encoding="utf-8"))
                    if meta["protocol"]!=PROTOCOL or meta["task"]!=self.task:raise ValueError("Incompatible skill manifest")
                    if not meta["verification"]["qualified"]:raise ValueError("Unqualified skill")
                    self.train_seed=int(meta["next_train_seed"]);self.eval_seed_base=int(meta["next_eval_seed"])
                    if not 0<=self.train_seed<9900 or self.eval_seed_base<10000:raise ValueError("Invalid skill seed allocation")
                    self.model=Learner.load(folder/"model.pt")
                    # Previous calibration may not apply to the new scene; recalibrate before learned ranking.
                    self.model.validation["rank_enabled"]=False
                    self.reused=dict(source=meta["source"],prior_verification=meta["verification"])
                except Exception as exc:
                    self.model=None;self.train_seed=0;self.eval_seed_base=10000
                    self.reused=dict(error=str(exc))
        self.begin_practice()
        self.capability=capabilities(self.env,self.obs);self.save()
    def begin(self,seed,profile,method,stage):
        self.seed=int(seed);self.profile=int(profile);self.method=method;self.stage=stage
        self.env.profile=PROFILES[profile];self.env.manual_grip=None
        self.obs=self.env.reset_task(self.task,self.height,seed)
        self.trace=[];self.ss=[];self.aa=[];self.nn=[];self.sources=[];self.grips=[];self.phase_steps=0
        self.manual_target=None;self.jog_steps=0
        self.message=f"{stage}: {self.method} / {self.env.profile['name']} / seed {seed}"
    def begin_practice(self):
        i=len(self.practice)
        # Failure-specific retry: placement failure requests object-centric feedback.
        p=0 if i==0 else 3 if self.practice[-1]["phase"] in ("carry","lower","release") else i%3
        m="hybrid" if self.model is not None and i%2==0 else "pose" if i%3!=2 else "predictive"
        self.begin(self.train_seed,p,m,"practice");self.train_seed+=1
    def finish_episode(self,reason):
        e=self.env;ok=bool(e.done and not e.failure)
        row=dict(cycle=self.cycle,seed=self.seed,profile=self.profile,method=self.method,success=ok,phase=e.phase,
                 reason=reason,steps=e.step_count,metrics=e.metrics(),sources=dict(Counter(self.sources)),
                 diagnosis=diagnosis(e,self.obs,reason))
        group="evaluation" if self.stage=="evaluate" else "practice"
        idx=len(self.evaluation) if group=="evaluation" else len(self.practice)
        filename=f"{group}-{idx:03d}.npz"
        np.savez_compressed(self.out/filename,states=np.asarray(self.ss,np.float32).reshape(-1,59),
                            actions=np.asarray(self.aa,np.float32).reshape(-1,14),
                            next_states=np.asarray(self.nn,np.float32).reshape(-1,59),
                            sources=np.asarray(self.sources,dtype=str),grip_commands=np.asarray(self.grips,np.float32).reshape(-1,2),metadata=json.dumps(row))
        row["data"]=filename;row["trace"]=self.trace
        row["human_steps"]=sum(s=="human" for s in self.sources)
        if group=="practice":
            self.practice.append(row)
            self.episodes.append(dict(s=np.asarray(self.ss,np.float32).reshape(-1,59),a=np.asarray(self.aa,np.float32).reshape(-1,14),
                next=np.asarray(self.nn,np.float32).reshape(-1,59),success=ok))
        else:self.evaluation.append(row)
        self.save()
        if group=="evaluation":
            self.next_evaluation()
        elif len(self.practice)<self.attempts:
            self.begin_practice()
        elif sum(r["success"] for r in self.practice)>=2 and len(self.practice)>=3:
            self.start_fit()
        else:self.request_help(next((r["diagnosis"] for r in reversed(self.practice) if not r["success"]),row["diagnosis"]))
    def start_fit(self):
        self.stage="learning";self.message="Training world/action heads on recorded transitions (no robot movement)"
        self.fit_progress=None
        self.future=self.pool.submit(fit,list(self.episodes),self.epochs,self.cycle,lambda n,total,loss:setattr(self,'fit_progress',(n,total,loss)));self.save()
    def request_help(self,d):
        self.stage="help";self.message=d["hint"];self.help_request=d;self.save()
    def next_evaluation(self):
        n=sum(r.get("cycle")==self.cycle for r in self.evaluation)
        if n<self.trials*4:
            methods=("pose","predictive","learned","hybrid")
            self.begin(self.eval_seed_base+self.cycle*100+n//4,0,methods[n%4],"evaluate")
        else:
            rows=[r for r in self.evaluation if r["cycle"]==self.cycle]
            counts={m:sum(r["success"] for r in rows if r["method"]==m) for m in ("pose","predictive","learned","hybrid")}
            self.verification=dict(cycle=self.cycle,counts=counts,trials=self.trials,
                qualified=bool(counts["hybrid"]==self.trials and counts["hybrid"]>=max(counts["pose"],counts["predictive"])))
            if self.verification["qualified"]:
                self.stage="complete";self.message="Hybrid passed the configured held-out trials; not proof of general superiority"
                self.model.save(self.out/"qualified.pt");self.publish();self.save()
            else:
                bad=next((r for r in rows if r["method"]=="hybrid" and not r["success"]),rows[-1])
                if self.auto_retry_remaining and len(self.practice)<28:
                    self.auto_retry_remaining-=1;self.cycle+=1;self.attempts=len(self.practice)+2
                    self.assistance.append(dict(phase=bad["phase"],reason="Automatic additional practice after evaluation",hint=bad["diagnosis"]["hint"]))
                    self.begin_practice();self.save()
                else:self.request_help(bad["diagnosis"])
    def poll_fit(self):
        if self.stage!="learning" or not self.future.done():return
        try:self.model=self.future.result()
        except Exception as exc:self.request_help(dict(phase="learning",reason=str(exc),hint="Insufficient reliable learning data. Record another successful practice episode."));return
        self.model.save(self.out/f"candidate-{self.cycle}.pt");self.next_evaluation();self.save()
    def record_step(self,a,info,source):
        before=state(self.env,self.obs);self.info=info
        if info["blocked"]:
            self.env.failure=info["selected"];return
        command_grip=self.obs["grip"].copy()
        self.obs,_=self.env.step_task(a)
        # Verify stable supported placement and actual release rather than a transient goal crossing.
        if self.env.done and self.env.task not in ("button","drawer"):
            stable=all(np.linalg.norm(self.env.data.qvel[self.env.free_v[n]:self.env.free_v[n]+3])<.06 for n in set(self.env.objects.values()))
            if not stable or any(self.obs["contact"][i] for i in self.env.active):self.env.done=False
        after=state(self.env,self.obs)
        self.ss.append(before);self.aa.append(np.asarray(a,np.float32));self.nn.append(after);self.sources.append(source);self.grips.append(command_grip)
        self.trace.append(dict(step=self.env.step_count,phase=self.env.phase,source=source,selected=info["selected"],
            force_n=self.obs["force"].tolist(),contact=self.obs["contact"].tolist(),error_m=np.linalg.norm(self.obs["tips"]-self.obs["targets"],axis=1).tolist(),
            scores=info["scores"]))
    def advance(self):
        if self.stage=="learning":self.poll_fit();return
        if self.stage not in ("practice","evaluate","human","assist_replay"):return
        if self.stage=="human":
            if self.jog_steps<=0:return
            o=with_targets(self.obs,self.manual_target)
            a=classical(self.env,o);a*=min(1.,.035/max(np.max(np.abs(a)),1e-9))
            p=self.env.predict_candidate(a,o,3)
            info=dict(selected="human jog",scores=[dict(name="human jog",**p)],blocked=p["contact"])
            self.jog_steps-=1
            if info["blocked"]:
                self.message="Jog rejected by prediction. Choose a different direction.";self.jog_steps=0;return
            self.record_step(a,info,"human")
        else:
            a,info=action(self.env,self.obs,self.method,self.model)
            self.record_step(a,info,self.method)
        if self.stage=="assist_replay" and not self.env.failure and not self.env.done and self.env.phase==self.assist_phase:
            self.stage="human";self.manual_target=self.obs["tips"].copy();self.jog_steps=0
            self.message="Reached requested phase. Correct the motion using teleoperation, then resume.";self.save();return
        if self.env.done or self.env.failure or self.env.step_count>=self.steps:
            reason="verified task outcome" if self.env.done else self.env.failure or "step budget exhausted"
            if self.stage=="evaluate":
                # Set cycle before the next_evaluation call via an explicit row field.
                self.finish_eval(reason)
            else:self.finish_episode(reason)
    def finish_eval(self,reason):
        # The saved row needs cycle before progression.
        self._finishing_cycle=self.cycle
        self.finish_episode(reason)
    def take_human(self):
        if self.stage not in ("help","practice"):raise ValueError("Human correction is available during practice or after a help request")
        if self.stage=="help":
            # Preserve failed data; new training seed, never use evaluation seed as training.
            self.assistance.append(self.help_request);self.cycle+=1
            self.assist_phase=self.help_request.get("phase","")
            self.begin(self.train_seed,3,"pose","assist_replay");self.train_seed+=1
            if self.assist_phase not in ("clearance","approach","engage","lift","carry","lower","release","press","pull") or self.env.phase==self.assist_phase:self.stage="human"
        elif self.env.failure:raise ValueError("Reset through a help request after physical failure")
        else:self.stage="human"
        self.manual_target=self.obs["tips"].copy();self.jog_steps=0
        self.message="Replaying a fresh practice episode to the requested phase" if self.stage=="assist_replay" else "Human correction: jog selected hand; automatic task grip schedule remains active"
        self.save()
    def jog(self,arm,axis,cm):
        if self.stage!="human":raise ValueError("Take human control first")
        t=self.manual_target.copy();t[arm,axis]+=float(cm)/100
        if not np.isfinite(t).all() or np.any(np.abs(t-self.obs["tips"])>.12):raise ValueError("Target too far from current hands")
        if not -.20<=t[arm,0]<=.70 or abs(t[arm,1])>.45 or not .35<=t[arm,2]<=1.40:raise ValueError("Jog outside bounded workspace")
        self.manual_target=t;self.jog_steps=10
    def resume_practice(self):
        if self.stage!="human":raise ValueError("Not in human correction")
        self.stage="practice";self.method="pose";self.jog_steps=0;self.env.manual_grip=None;self.obs=self.env.observe();self.message="Resume the same episode with pose-aware control"
    def grip(self,arm,enabled):
        if self.stage!="human":raise ValueError("Take human control first")
        if self.env.manual_grip is None:self.env.manual_grip=self.obs["grip"].copy()
        self.env.manual_grip[arm]=float(enabled);self.obs=self.env.observe()
        self.jog_steps=1
    def retry(self):
        if self.stage!="help":raise ValueError("No pending help request")
        if len(self.practice)>=30:raise ValueError("Practice budget exhausted; start a new session")
        self.assistance.append(self.help_request);self.attempts=min(30,len(self.practice)+2)
        self.cycle+=1;self.begin_practice();self.save()
    def publish(self):
        if not self.library:return
        folder=self.library/self.task;folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/"model.tmp";self.model.save(tmp);tmp.replace(folder/"model.pt")
        meta=dict(protocol=PROTOCOL,task=self.task,source=str(self.out.resolve()),verification=self.verification,
                  next_train_seed=self.train_seed,next_eval_seed=max(r["seed"] for r in self.evaluation)+100)
        p=folder/"manifest.tmp";p.write_text(json.dumps(meta,indent=2),encoding="utf-8");p.replace(folder/"manifest.json")
    def save(self):
        report=dict(protocol=PROTOCOL,stage=self.stage,message=self.message,contract=getattr(self,"contract",None),
            capability=getattr(self,"capability",None),practice=self.practice,evaluation=self.evaluation,
            help_request=getattr(self,"help_request",None),assistance=self.assistance,
            model_validation=self.model.validation if self.model is not None else None,
            current_step=self.env.step_count,remaining_auto_retries=self.auto_retry_remaining,reused_skill=self.reused,
            verification=getattr(self,"verification",None))
        (self.out/"session.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
