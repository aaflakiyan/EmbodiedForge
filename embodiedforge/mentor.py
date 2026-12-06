"""Task-to-practice-to-verification engine. One bounded, auditable state machine."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json,re
import numpy as np
import mujoco
from .g1 import MAX_DELTA
from .hands import HandEnv,TASKS
from .policies import classical
from .assist import with_targets
from .mentor_models import state,fit,Learner,PROTOCOL
from .skills import SkillBank,segments,competency,bottleneck,fit_bank
from .demo_review import options,select,full_eligible
from .prism_context import capture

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
class MentorEnv(HandEnv):
    pass

def capabilities(env,o):
    """Local Jacobian and joint bounds from the actual robot, not a language guess."""
    J=env.jacobian();limits=env.model.jnt_range[env.joints]
    q=o["q"];margin=np.minimum(q-limits[:,0],limits[:,1]-q)
    sv=np.linalg.svd(J,compute_uv=False)
    return dict(arms=2,arm_dof=14,tools="articulated three-finger hands",finger_dof=14,fixed_pelvis=True,
                active_arms=[int(i) for i in env.active],joint_margin_rad=float(np.min(margin)),
                jacobian_rank=int(np.linalg.matrix_rank(J)),smallest_singular_value=float(sv[-1]),
                initial_target_distance_m=np.linalg.norm(o["targets"]-o["tips"],axis=1).tolist(),
                limitations=["no locomotion","privileged object geometry","local feasibility is not a reachability guarantee"])

def diagnosis(env,o,reason):
    phase=env.phase
    if "contact" in reason.lower() and "table" in reason.lower():hint="Table collision: start with a higher clearance and slower approach."
    elif phase in ("engage","close","lift") and not all(o["contact"][i] for i in env.active):hint="Opposing thumb/finger contact missing or lost. Teach an aligned approach and lift."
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
        self.skill_records=[];self.bank=None;self.focus_phase=None;self.focus_remaining=0;self.focus_used=False;self.fit_kind=None
        self.manual_rotation=None;self.replay_results=[];self.pending_review=None;self.human_attempt=False;self.review_count=0
        self.manual_mode="assisted";self.manual_arm=0;self.manual_joint_target=None;self.manual_contacts=0;self.manual_events=[]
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
                    if (folder/"skills.pt").is_file():
                        self.bank=SkillBank.load(folder/"skills.pt",self.task)
                        for model in self.bank.models.values():model.validation["rank_enabled"]=False
                    # Previous calibration may not apply to the new scene; recalibrate before learned ranking.
                    self.model.validation["rank_enabled"]=False
                    self.reused=dict(source=meta["source"],prior_verification=meta["verification"])
                except Exception as exc:
                    self.model=None;self.bank=None;self.train_seed=0;self.eval_seed_base=10000
                    self.reused=dict(error=str(exc))
        self.begin_practice()
        self.capability=capabilities(self.env,self.obs);self.save()
    def begin(self,seed,profile,method,stage):
        self.seed=int(seed);self.profile=int(profile);self.method=method;self.stage=stage
        self.env.profile=PROFILES[profile];self.env.manual_grip=None
        self.obs=self.env.reset_task(self.task,self.height,seed)
        self.trace=[];self.ss=[];self.aa=[];self.nn=[];self.sources=[];self.grips=[];self.finger_commands=[];self.next_hand_rotation=[];self.phase_contexts={};self.phase_steps=0
        self.manual_target=None;self.manual_rotation=None;self.jog_steps=0
        self.info={};self.human_attempt=False;self.manual_mode="assisted";self.manual_arm=0;self.manual_joint_target=None;self.manual_contacts=0;self.manual_events=[]
        self.manual_command="translate";self.manual_deadline=self.steps;self.episode_deadline=self.steps
        self.message=f"{stage}: {self.method} / {self.env.profile['name']} / seed {seed}"
    def begin_practice(self):
        i=len(self.practice)
        # Failure-specific retry: placement failure requests object-centric feedback.
        p=0 if i==0 else 3 if self.practice[-1]["phase"] in ("carry","lower","release") else i%3
        m="hybrid" if (self.model is not None or (self.bank and self.bank.models)) and i%2==0 else "pose" if i%3!=2 else "predictive"
        self.begin(self.train_seed,p,m,"practice");self.train_seed+=1
        if self.focus_phase:self.message+=" | focus: "+self.focus_phase
    def competency(self):return competency(self.task,self.skill_records)
    def weak_phase(self):return bottleneck(self.task,self.skill_records)
    def finish_episode(self,reason):
        e=self.env;physical_ok=bool(e.done and not e.failure);ok=bool(physical_ok and self.manual_contacts==0)
        row=dict(cycle=self.cycle,seed=self.seed,profile=self.profile,height=self.height,method=self.method,success=ok,phase=e.phase,
                 reason=reason,steps=e.step_count,metrics=e.metrics(),sources=dict(Counter(self.sources)),
                 manual_table_contact_steps=self.manual_contacts,manual_events=self.manual_events.copy(),physical_task_completed=physical_ok,
                 selected_actions=dict(Counter(t["selected"] for t in self.trace)),
                 diagnosis=diagnosis(e,self.obs,reason))
        group="evaluation" if self.stage=="evaluate" else "practice"
        idx=len(self.evaluation) if group=="evaluation" else len(self.practice)
        filename=f"{group}-{idx:03d}.npz"
        np.savez_compressed(self.out/filename,states=np.asarray(self.ss,np.float32).reshape(-1,87),
                            actions=np.asarray(self.aa,np.float64).reshape(-1,14),
                            next_states=np.asarray(self.nn,np.float32).reshape(-1,87),
                            sources=np.asarray(self.sources,dtype=str),grip_commands=np.asarray(self.grips,np.float32).reshape(-1,2),finger_commands=np.asarray(self.finger_commands,np.float64).reshape(-1,14),next_hand_rotation=np.asarray(self.next_hand_rotation,np.float32).reshape(-1,2,3,3),phase_contexts=json.dumps({str(i):meta for i,(_,meta) in self.phase_contexts.items()}),context_indices=np.asarray(list(self.phase_contexts),int),context_states=np.asarray([x for x,_ in self.phase_contexts.values()],dtype=np.float64),metadata=json.dumps(row))
        row["data"]=filename;row["trace"]=self.trace
        row["human_steps"]=sum(s=="human" for s in self.sources)
        row["focus_phase"]=self.focus_phase if group=="practice" else None
        if group=="practice":
            self.practice.append(row)
            ss=np.asarray(self.ss,np.float32).reshape(-1,87);aa=np.asarray(self.aa,np.float32).reshape(-1,14);nn=np.asarray(self.nn,np.float32).reshape(-1,87)
            new=segments(self.trace,ss,aa,nn)
            if self.env.failure and (not new or new[-1]["phase"]!=self.env.phase):
                new.append(dict(phase=self.env.phase,success=False,human=self.stage=="human",s=ss[:0],a=aa[:0],next=nn[:0],steps=0))
            row["skills"]=options(new)
            start=0
            for option in row["skills"]:
                option["start_index"]=start;start+=option["steps"];option["end_index_exclusive"]=start
                part=self.trace[option["start_index"]:start]
                option["human_steps"]=sum(t["source"]=="human" for t in part)
                option["table_contact_steps"]=sum(bool(t.get("table_contact")) for t in part)
                option["exclusion_reason"]="" if option["eligible"] else "Robot-table contact" if option["table_contact_steps"] else "Physical phase completion not verified"
            episode=dict(s=ss,a=aa,next=nn,success=ok)
            if self.human_attempt or row["human_steps"]:
                row["review"]={"status":"pending","selected":[],"full_training":False}
                self.pending_review=(row,new,episode)
                self.stage="review";self.jog_steps=0
                self.message="Review demonstration: select physically successful phases, or discard and redo."
                self.save();return
            row["review"]={"status":"autonomous","selected":[i for i in range(len(new))],"full_training":bool(ok)}
            self.skill_records.extend(new);self.episodes.append(episode)
        else:self.evaluation.append(row)
        self.save()
        if group=="evaluation":
            self.next_evaluation()
        else:self.after_practice()
    def accepted_full_count(self):
        return sum(bool(e["success"] and len(e["a"])) for e in self.episodes)
    def after_practice(self):
        if self.focus_remaining:
            self.focus_remaining-=1
            if self.focus_remaining:self.begin_practice()
            else:
                self.focus_phase=None
                self.start_fit(partial=self.accepted_full_count()<2 or len(self.episodes)<3)
        elif len(self.practice)<self.attempts:
            self.begin_practice()
        elif self.accepted_full_count()>=2 and len(self.episodes)>=3:
            self.start_fit()
        elif not self.focus_used and self.weak_phase() and len(self.practice)<28 and self.steps>=30:
            self.focus_used=True;self.focus_phase=self.weak_phase();self.focus_remaining=2
            self.begin_practice()
        else:self.start_fit(partial=True) if self.steps>=30 else self.help_for_weakness()
    def finish_demonstration(self):
        if self.stage!="human" and not (self.stage=="practice" and self.human_attempt):
            raise ValueError("No active human demonstration")
        self.jog_steps=0;self.finish_episode("Operator ended demonstration for review")
    def review_demo(self,decision,ids=()):
        if self.stage!="review" or self.pending_review is None:raise ValueError("No pending demonstration")
        if decision not in ("accept","discard","redo"):raise ValueError("Unknown review decision")
        row,records,episode=self.pending_review
        selected=list(ids) if decision=="accept" else []
        full=False
        if decision=="accept":
            chosen=select(records,selected)
            self.skill_records.extend(chosen)
            full=full_eligible(row,records,selected)
            if full:self.episodes.append(episode)
        row["review"]=dict(status="accepted" if decision=="accept" else "rejected",
                            selected=selected,full_training=full,decision=decision)
        sidecar=self.out/(Path(row["data"]).stem+".review.json")
        tmp=sidecar.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(recording=row["data"],review=row["review"],skills=row["skills"]),indent=2),encoding="utf-8");tmp.replace(sidecar)
        self.pending_review=None;self.review_count+=1
        self.save()
        if decision=="redo":
            if self.review_count>=30:
                self.request_help(dict(phase=row["phase"],reason="Review retry budget exhausted",hint="Start a new session to collect more demonstrations."));return
            self.assist_phase=getattr(self,"assist_phase",None) or next((s["phase"] for s in row["skills"] if s["human"]),row["phase"])
            self.begin(row["seed"],row["profile"],"pose","assist_replay")
            self.human_attempt=True
            if self.env.phase==self.assist_phase:self.stage="human";self.init_manual()
            self.message="Redo: same initial scene; previous attempt excluded from training."
            self.save();return
        self.after_practice()
    def help_for_weakness(self):
        weak=self.weak_phase()
        autonomous=[r for r in self.practice if r.get("review",{}).get("status")=="autonomous" and not r["success"]]
        bad=next((r for r in reversed(autonomous) if r["phase"]==weak),None)
        if bad is None:bad=autonomous[-1] if autonomous else None
        if bad is None:
            self.request_help(dict(phase=weak or self.env.phase,reason="Insufficient approved demonstrations",hint="Collect a verified demonstration or practise autonomously."));return
        self.request_help(bad["diagnosis"])
    def start_fit(self,partial=False):
        if self.pending_review is not None:raise ValueError("Review human demonstration before training")
        self.stage="learning";self.message="Training verified phase skills and world/action heads (no robot movement)"
        self.fit_progress=None;self.fit_kind="partial" if partial else "full"
        def train():
            progress=lambda n,total,loss:setattr(self,"fit_progress",(n,total,loss))
            bank=fit_bank(self.task,list(self.skill_records),self.epochs,self.cycle,progress)
            model=None if partial else fit(list(self.episodes),self.epochs,self.cycle,progress)
            return bank,model
        self.future=self.pool.submit(train);self.save()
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
                self.model.save(self.out/"qualified.pt")
                if self.bank and self.bank.models:self.bank.save(self.out/"qualified-skills.pt")
                self.publish();self.save()
            else:
                bad=next((r for r in rows if r["method"]=="hybrid" and not r["success"]),rows[-1])
                if self.auto_retry_remaining and len(self.practice)<28:
                    self.auto_retry_remaining-=1;self.cycle+=1;self.attempts=len(self.practice)+2
                    self.assistance.append(dict(phase=bad["phase"],reason="Automatic additional practice after evaluation",hint=bad["diagnosis"]["hint"]))
                    self.begin_practice();self.save()
                else:self.request_help(bad["diagnosis"])
    def poll_fit(self):
        if self.stage!="learning" or not self.future.done():return
        try:self.bank,new_model=self.future.result()
        except Exception as exc:self.request_help(dict(phase="learning",reason=str(exc),hint="Insufficient reliable learning data. Record another successful practice episode."));return
        if self.bank.models:
            self.bank.save(self.out/"skills.pt")
            self.bank.save(self.out/f"candidate-{self.cycle}-skills.pt")
        if new_model is not None:self.model=new_model
        if self.fit_kind=="partial":
            self.help_for_weakness();return
        self.model.save(self.out/f"candidate-{self.cycle}.pt");self.next_evaluation();self.save()
    def record_step(self,a,info,source):
        before=state(self.env,self.obs);self.info=info;old_phase=self.env.phase
        if info["blocked"]:
            self.env.failure=info["selected"];return
        if not self.trace or self.trace[-1]["from_phase"]!=old_phase:self.phase_contexts[len(self.aa)]=capture(self.env)
        command_grip=self.obs["grip"].copy()
        self.obs,hit=self.env.step_task(a,allow_table_contact=source=="human")
        if source=="human" and hit:self.manual_contacts+=1
        # Verify stable supported placement and actual release rather than a transient goal crossing.
        if self.env.done and self.env.task not in ("button","drawer"):
            stable=all(np.linalg.norm(self.env.data.qvel[self.env.free_v[n]:self.env.free_v[n]+3])<.06 for n in set(self.env.objects.values()))
            if not stable or any(self.obs["contact"][i] for i in self.env.active):self.env.done=False
        after=state(self.env,self.obs)
        self.ss.append(before);self.aa.append(np.asarray(a,np.float64));self.nn.append(after);self.sources.append(source);self.grips.append(command_grip);self.finger_commands.append(self.env.data.ctrl[self.env.hand_a].copy().ravel());self.next_hand_rotation.append(self.env.data.site_xmat[self.env.sites].reshape(2,3,3).copy())
        self.trace.append(dict(step=self.env.step_count,from_phase=old_phase,phase=self.env.phase,phase_completed=bool(not hit and not self.env.failure and (self.env.done or self.env.phase!=old_phase) and (old_phase!="release" or not np.any(self.obs["finger_force"]>.04))),source=source,selected=info["selected"],table_contact=bool(hit),manual_mode=self.manual_mode if source=="human" else None,
            force_n=self.obs["force"].tolist(),contact=self.obs["contact"].tolist(),finger_force_n=self.obs["finger_force"].tolist(),error_m=np.linalg.norm(self.obs["tips"]-self.obs["targets"],axis=1).tolist(),
            scores=info["scores"]))
    def advance(self):
        if self.stage=="learning":self.poll_fit();return
        if self.stage not in ("practice","evaluate","human","assist_replay"):return
        if self.stage=="human":
            if self.jog_steps<=0:return
            if self.env.step_count>=self.manual_deadline:
                self.stop_jog();self.message="Teaching budget exhausted. Extend teaching budget or finish demonstration.";return
            o=with_targets(self.obs,self.manual_target)
            o["orientation"]=self.manual_rotation
            o["orientation_arms"]=(self.manual_arm,)
            if self.manual_joint_target is not None:
                a=self.manual_joint_target-self.obs["q"]
            elif self.manual_command=="finger":
                a=np.zeros(14)
            elif self.manual_command=="translate":
                i=self.manual_arm;cols=slice(7*i,7*(i+1))
                J=self.env.jacobian()[3*i:3*(i+1),cols]
                err=self.manual_target[i]-self.obs["tips"][i]
                a=np.zeros(14);a[cols]=J.T@np.linalg.solve(J@J.T+.025**2*np.eye(3),.8*err)
            else:a=self.env.pose_action(o)
            # The other arm receives a hold command, never an unintended IK correction.
            a=np.asarray(a,float).copy()
            a[7*(1-self.manual_arm):7*(2-self.manual_arm)]=0
            a=a*min(1.,.035/max(np.max(np.abs(a)),1e-9))
            scores=[];chosen=None
            if self.manual_mode=="direct":
                chosen=a
            else:
                for factor in (1.,.5,.25):
                    candidate=a*factor
                    p=self.env.predict_candidate(candidate,o,1)
                    scores.append(dict(name=f"jog {factor:g}x",**p))
                    if not p["contact"]:
                        chosen=candidate;break
            if chosen is None:
                self.manual_events.append(dict(step=self.env.step_count,event="jog_rejected",mode=self.manual_mode,arm=self.manual_arm))
                self.stop_jog()
                self.message="Assisted jog blocked. Targets reset. Use Direct or Escape upward in the manual panel to continue."
                self.info=dict(selected="jog rejected",scores=scores,blocked=True);self.save();return
            self.jog_steps-=1
            phase_before=self.env.phase
            info=dict(selected="direct human jog" if self.manual_mode=="direct" else "assisted human jog",scores=scores,blocked=False)
            self.record_step(chosen,info,"human")
            if self.trace[-1]["table_contact"] and self.manual_mode!="direct":
                self.stop_jog()
                self.message="Table contact recorded. Select Direct simulation or Escape upward to continue."
            elif self.env.phase!=phase_before:
                self.stop_jog();self.message="Phase advanced. Return control or continue teaching."
            elif self.jog_steps<=0:
                self.stop_jog();self.message="Jog finished. Ready for another direction."
            elif self.trace[-1]["table_contact"]:
                self.message="Direct jog continuing through measured contact. Stop jog to cancel; contacted phase excluded from training."
        else:
            model=self.model
            if self.method=="hybrid" and self.bank is not None:model=self.bank.get(self.env.phase) or model
            effective="predictive" if self.method=="hybrid" and model is None else self.method
            a,info=action(self.env,self.obs,effective,model)
            self.record_step(a,info,self.method)
        if self.focus_remaining and self.stage=="practice" and self.trace and self.trace[-1]["from_phase"]==self.focus_phase and self.trace[-1]["phase_completed"] and not self.env.done:
            self.finish_episode("Focused phase completed; whole task not evaluated");return
        if self.stage=="assist_replay" and not self.env.failure and not self.env.done and self.env.phase==self.assist_phase:
            self.stage="human";self.init_manual()
            self.message="Reached requested phase. Direct simulation ready. Jog the selected arm, or choose Assisted. Return control when finished.";self.save();return
        deadline=self.manual_deadline if self.stage=="human" else self.episode_deadline
        if self.stage=="human" and self.env.step_count>=deadline and not self.env.done and not self.env.failure:
            self.stop_jog();self.message="Teaching budget exhausted. Extend teaching budget or finish demonstration.";self.save();return
        if self.env.done or self.env.failure or self.env.step_count>=deadline:
            reason=("physical goal reached; contact-contaminated teaching is not qualified" if self.manual_contacts else "verified task outcome") if self.env.done else self.env.failure or "step budget exhausted"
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
            if self.assist_phase not in ("clearance","approach","engage","close","lift","carry","lower","release","retreat","press","pull") or self.env.phase==self.assist_phase:self.stage="human"
        elif self.env.failure:raise ValueError("Reset through a help request after physical failure")
        else:self.stage="human"
        self.human_attempt=True
        if self.stage=="human":
            self.assist_phase=self.env.phase;self.init_manual()
        self.message="Replaying a fresh practice episode to the requested phase" if self.stage=="assist_replay" else "Human correction: Direct simulation ready; arm and finger commands are manual."
        self.save()
    def init_manual(self):
        self.stop_jog()
        self.manual_mode="direct"
        self.manual_deadline=self.env.step_count+1200
        self.manual_events.append(dict(step=self.env.step_count,event="manual_takeover",mode="direct"))
    def extend_manual(self):
        if self.stage!="human":raise ValueError("Take human control first")
        self.manual_deadline=max(self.manual_deadline,self.env.step_count)+600
        self.message="Manual teaching budget extended by 600 control intervals."
        self.save()
    def escape_up(self,arm):
        if self.stage!="human":raise ValueError("Take human control first")
        self.set_manual_mode("direct")
        self.jog(arm,2,2.)
        self.message="Direct upward jog requested; physical dynamics remain active."
    def stop_jog(self):
        if self.stage!="human":raise ValueError("Take human control first")
        self.manual_target=self.obs["tips"].copy();self.jog_steps=0;self.manual_joint_target=None
        self.manual_rotation=self.env.data.site_xmat[self.env.sites].reshape(2,3,3).copy()
        # Cancel any unexecuted finger target as well; preserve the last motor command.
        self.env.manual_fingers=self.env.data.ctrl[self.env.hand_a].copy()
    def set_manual_mode(self,mode):
        if self.stage!="human":raise ValueError("Take human control first")
        if mode not in ("assisted","direct"):raise ValueError("Unknown manual mode")
        self.stop_jog();self.manual_mode=mode
        self.manual_events.append(dict(step=self.env.step_count,event="mode_change",mode=mode))
        self.message="Direct simulation: predictive guard off; physical dynamics and joint limits remain." if mode=="direct" else "Assisted: predictive contact check with smaller-step retries."
        self.save()
    def prepare_jog(self,arm):
        if self.stage!="human":raise ValueError("Take human control first")
        if arm not in (0,1):raise ValueError("Unknown arm")
        self.stop_jog();self.manual_arm=arm;self.manual_command="translate"
    def joint_jog(self,arm,joint,degrees):
        self.prepare_jog(arm)
        if not 0<=joint<7 or not np.isfinite(degrees) or abs(degrees)>10:raise ValueError("Invalid joint jog")
        index=7*arm+joint
        self.manual_command="joint";self.manual_joint_target=self.obs["q"].copy()
        bounds=self.env.model.jnt_range[self.env.joints[index]]
        self.manual_joint_target[index]=np.clip(self.manual_joint_target[index]+np.deg2rad(degrees),*bounds)
        self.jog_steps=10
    def rotate(self,arm,axis,degrees):
        self.prepare_jog(arm)
        if axis not in (0,1,2) or not np.isfinite(degrees) or abs(degrees)>15:raise ValueError("Invalid rotation")
        self.manual_command="rotate"
        t=np.deg2rad(float(degrees));v=np.eye(3)[axis]
        K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
        R=np.eye(3)+np.sin(t)*K+(1-np.cos(t))*(K@K)
        self.manual_rotation[arm]=R@self.manual_rotation[arm];self.jog_steps=10
    def finger(self,arm,joint,radians):
        self.prepare_jog(arm)
        if not 0<=joint<7 or not np.isfinite(radians) or abs(radians)>.2:raise ValueError("Invalid finger jog")
        self.manual_command="finger"
        bounds=self.env.model.jnt_range[self.env.hand_joint_ids[arm,joint]]
        self.env.manual_fingers[arm,joint]=np.clip(self.env.manual_fingers[arm,joint]+radians,*bounds)
        self.jog_steps=10
    def focus(self):
        if self.stage!="help":raise ValueError("Focused practice requires a help request")
        phase=self.weak_phase()
        if not phase or len(self.practice)>=28:raise ValueError("No observed weak phase or budget exhausted")
        self.focus_phase=phase;self.focus_remaining=2;self.cycle+=1;self.begin_practice();self.save()
    def jog(self,arm,axis,cm):
        self.prepare_jog(arm)
        if axis not in (0,1,2) or not np.isfinite(cm) or abs(cm)>5:raise ValueError("Invalid Cartesian increment")
        # Relative to current measurement, not an unachieved or rejected target.
        self.manual_target[arm,axis]+=float(cm)/100
        self.jog_steps=10
    def resume_practice(self):
        if self.stage!="human":raise ValueError("Not in human correction")
        if self.env.table_contact(self.env.data):raise ValueError("Robot is touching the table. Retreat before returning to autonomy.")
        self.stop_jog();self.episode_deadline=self.env.step_count+self.steps;self.stage="practice";self.method="pose";self.manual_mode="assisted";self.env.manual_grip=None;self.env.manual_fingers=None;self.obs=self.env.observe();self.message="Resume the same episode with pose-aware control"
    def grip(self,arm,enabled):
        self.prepare_jog(arm)
        self.manual_command="finger"
        if self.env.manual_grip is None:self.env.manual_grip=self.obs["grip"].copy()
        self.env.manual_grip[arm]=float(enabled)
        self.env.manual_fingers[arm]=self.env.finger_targets(self.env.manual_grip)[arm]
        self.obs=self.env.observe();self.jog_steps=10
    def retry(self):
        if self.stage!="help":raise ValueError("No pending help request")
        if len(self.practice)>=30:raise ValueError("Practice budget exhausted; start a new session")
        self.assistance.append(self.help_request);self.attempts=min(30,len(self.practice)+2)
        self.cycle+=1;self.begin_practice();self.save()
    def publish(self):
        if not self.library:return
        folder=self.library/self.task;folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/"model.tmp";self.model.save(tmp);tmp.replace(folder/"model.pt")
        if self.bank and self.bank.models:
            tmp=folder/"skills.tmp";self.bank.save(tmp);tmp.replace(folder/"skills.pt")
        elif (folder/"skills.pt").exists():(folder/"skills.pt").unlink()
        meta=dict(protocol=PROTOCOL,task=self.task,source=str(self.out.resolve()),verification=self.verification,
                  next_train_seed=self.train_seed,next_eval_seed=max(r["seed"] for r in self.evaluation)+100)
        p=folder/"manifest.tmp";p.write_text(json.dumps(meta,indent=2),encoding="utf-8");p.replace(folder/"manifest.json")
    def save(self):
        report=dict(protocol=PROTOCOL,stage=self.stage,message=self.message,height=self.height,contract=getattr(self,"contract",None),
            capability=getattr(self,"capability",None),practice=self.practice,evaluation=self.evaluation,
            help_request=getattr(self,"help_request",None),assistance=self.assistance,
            model_validation=self.model.validation if self.model is not None else None,
            current_step=self.env.step_count,remaining_auto_retries=self.auto_retry_remaining,reused_skill=self.reused,
            verification=getattr(self,"verification",None),competency=self.competency() if hasattr(self,"task") else [],
            trained_phases=list(self.bank.models) if self.bank else [],focus_phase=self.focus_phase,
            approved_full_demonstrations=self.accepted_full_count(),approved_phase_segments=sum(r["success"] for r in self.skill_records),
            pending_review=self.pending_review[0]["data"] if self.pending_review else None,
            manual_mode=self.manual_mode,manual_table_contact_steps=self.manual_contacts,manual_events=self.manual_events)
        (self.out/"session.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
