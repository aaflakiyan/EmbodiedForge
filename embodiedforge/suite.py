"""Composable tabletop task engine, with shared RGB-D observations and 14 arm actions."""
from copy import deepcopy
import numpy as np
import mujoco
from .g1 import G1Env, SIDES, MAX_DELTA
from .science import AdaptiveEnv, HALF, RADIUS
from .policies import classical
from .plans import validate_plan, validate_controller, PRESETS, LEARNED

class SuiteEnv(AdaptiveEnv):
    def __init__(self,*args,**kwargs):
        self.plan=validate_plan(PRESETS["reach"]);self.index=0;self.completed=0
        self.block_active=False;self.right_park=None;self.plan_live=False
        self.target_offset=np.zeros(3);self.requested_height=None;self.height_blocked=False
        self.recovery_profile=None
        super().__init__(*args,**kwargs)

    def reset_plan(self,plan,height=.8,seed=0):
        self.plan=validate_plan(plan);self.index=self.completed=0
        self.plan_live=False;self.block_active=False;self.target_offset=np.zeros(3)
        self.requested_height=None;self.height_blocked=False
        super().reset_task("reach",height,seed)
        self.plan_live=True
        return self.activate()

    @property
    def current(self):return self.plan["stages"][self.index]

    def markers(self):
        if self.task=="reach":
            for side in SIDES:
                p=np.array(self.current[side])+self.target_offset
                p[2]+=self.height
                self.data.mocap_pos[self.mocap[side+"_target"]]=p
        else:
            for side in SIDES:self.data.mocap_pos[self.mocap[side+"_target"]]=[2.5,2.5,.1]
        self.last_targets=None;self.missing=0
        mujoco.mj_forward(self.model,self.data)

    def spawn_block(self,start):
        self.data.qpos[self.block_q:self.block_q+7]=[*start,self.height+HALF[2]+.002,1,0,0,0]
        self.data.qvel[self.block_v:self.block_v+6]=0.
        self.block_active=True

    def activate(self):
        s=self.current;self.task=s["kind"];self.stage="reach" if self.task=="reach" else "approach_high"
        self.done=False;self.streak=0;self.touched=False;self.block_est=None;self.block_age=999;self.recovery_profile=None
        if self.task=="push":
            if not self.block_active:self.spawn_block(s["start"])
            self.goal=np.array(s["goal"],float)
            self.data.mocap_pos[self.goal_mocap]=[*self.goal,self.height+.003]
            self.right_park=self.data.site_xpos[self.sites[1]].copy()
        else:self.data.mocap_pos[self.goal_mocap]=[2.2,2.2,.003]
        self.markers()
        self.events.append({"step":self.step_count,"event":"stage","index":self.index,"kind":self.task})
        self.obs=self.observe();return self.obs

    def switch_plan(self,plan):
        # New explicit task command, same arm pose and clock. Existing block persists.
        self.plan=validate_plan(plan);self.index=self.completed=0;self.failure=""
        self.target_offset=np.zeros(3);self.requested_height=None;self.height_blocked=False
        self.events.append({"step":self.step_count,"event":"retask","name":self.plan["name"]})
        return self.activate()

    def shift_targets(self,dx=0.,dy=0.,dz=0.):
        offset=np.array([dx,dy,dz],float)
        if not np.isfinite(offset).all() or np.any(np.abs(offset)>.10):raise ValueError("Maximum offset 10 cm")
        if self.task=="push":raise ValueError("Use Change object goal for pushing")
        for side in SIDES:
            p=np.array(self.current[side])+offset
            if not .31<=p[0]<=.52 or abs(p[1])>.34 or not .075<=p[2]<=.38:raise ValueError("Target outside workspace")
        self.target_offset=offset;self.markers();self.done=False;self.streak=0
        if self.completed>self.index:self.completed=self.index
        self.events.append({"step":self.step_count,"event":"target","offset":offset.tolist()})
        self.obs=self.observe();return self.obs

    def change_goal(self,x,y):
        if self.task!="push":raise ValueError("Select a push stage")
        if not .40<=x<=.58 or not .10<=y<=.28:raise ValueError("Goal outside tabletop task bounds")
        self.plan["stages"][self.index]["goal"]=[float(x),float(y)]
        if self.completed>self.index:self.completed=self.index
        self.events.append({"step":self.step_count,"event":"push_goal","xy":[x,y]})
        return self.activate()

    def request_height(self,height):
        h=float(height)
        if not .70<=h<=.94:raise ValueError("Height must be 70–94 cm")
        self.requested_height=h;self.height_blocked=False;self.streak=0;self.done=False
        if self.task=="push" and abs(h-self.height)>1e-7:
            self.stage="approach_high";self.touched=False;self.block_est=None;self.block_age=999
            self.obs=self.observe()
        if self.completed>self.index:self.completed=self.index
        self.events.append({"step":self.step_count,"event":"height_request","height":h})

    def height_tick(self):
        """Prescribed 2 mm increments, reject intersecting increments without changing q/time."""
        if self.requested_height is None:return
        old=self.height;goal=self.requested_height
        delta=float(np.clip(goal-old,-.002,.002))
        if abs(goal-old)<1e-7:
            self.requested_height=None;self.height_blocked=False;return
        # Preview new table geometry in scratch state before committing it.
        mujoco.mj_getState(self.model,self.data,self._state,self._state_spec)
        d=self._planning;mujoco.mj_setState(self.model,d,self._state,self._state_spec)
        d.mocap_pos[self.mocap["table"],2]+=delta
        if self.block_active:d.qpos[self.block_q+2]+=delta
        mujoco.mj_forward(self.model,d)
        if self.table_contact(d):
            self.height_blocked=True;return
        self.height_blocked=False;self.height=old+delta
        self.data.mocap_pos[self.mocap["table"],2]+=delta
        if self.block_active:self.data.qpos[self.block_q+2]+=delta
        if self.task=="push":
            self.data.mocap_pos[self.goal_mocap,2]+=delta
            self.right_park[2]+=delta
            mujoco.mj_forward(self.model,self.data)
        else:self.markers()
        if abs(goal-self.height)<1e-7:
            self.requested_height=None
            self.events.append({"step":self.step_count,"event":"height_complete","height":self.height})

    def table_contact(self,d):
        return any((c.geom1==self.table_geom and c.geom2 in self.robot_geoms) or
                   (c.geom2==self.table_geom and c.geom1 in self.robot_geoms) for c in d.contact[:d.ncon])

    def observe(self):
        if not self.plan_live or self.task=="reach":return super().observe()
        o=super().observe()
        if o["valid"]:
            p=self.block_est;v=self.goal-p[:2];direction=v/max(np.linalg.norm(v),1e-6)
            high,standoff,push_z=self.recovery_profile or (.18,.025,.075)
            behind=p[:2]-direction*(.025+RADIUS+standoff)
            if self.stage=="approach_high":xy=behind;z=high
            elif self.stage=="approach":xy=behind;z=push_z
            else:xy=self.goal-direction*.025;z=push_z
            o["targets"][0]=[*xy,self.height+z]
            o["targets"][1]=self.right_park
            o["features"]=np.concatenate([o["q"],o["dq"],o["tips"].ravel(),o["targets"].ravel(),
                        (o["targets"]-o["tips"]).ravel(),[1.]]).astype(np.float32)
        return o

    def prepare_step(self):
        """Apply external geometry changes before controller prediction."""
        old=self.height
        self.height_tick()
        if old!=self.height:self.obs=self.observe()
        return self.obs

    def step_task(self,action,prepared=False):
        if not prepared:self.prepare_step()
        obs,contact=G1Env.step(self,action);self.step_count+=1
        if contact:self.failure="Robot–table contact"
        if self.task=="reach":
            good=np.max(self.truth_error())<.045
        else:
            close=obs["valid"] and np.linalg.norm(obs["tips"][0]-obs["targets"][0])<.032
            if close and self.stage in ("approach_high","approach") and self.requested_height is None:
                self.stage="approach" if self.stage=="approach_high" else "push"
                self.events.append({"step":self.step_count,"event":"phase","phase":self.stage})
                obs=self.observe()
            p=self.block_position()
            good=bool(self.touched and np.linalg.norm(p[:2]-self.goal)<.038 and self.height+.02<p[2]<self.height+.13)
            if p[2]<self.height-.01:self.failure="Block fell"
        # A stopped table motion is not a successful height recovery.
        if self.requested_height is not None:good=False
        self.streak=self.streak+1 if good else 0
        if self.streak>=3 and not self.failure:
            self.completed=self.index+1
            if self.completed==len(self.plan["stages"]):self.done=True
            else:self.index+=1;obs=self.activate()
        self.obs=obs;return obs,contact

    def pose_action(self,obs):
        """DLS with a tool-axis objective for push; reach preserves the original baseline."""
        if not obs["valid"]:return np.zeros(14)
        if self.task!="push":return classical(self,obs)
        J=self.jacobian()
        error=(obs["targets"]-obs["tips"]).ravel()
        sid=self.sites[0]
        axis=self.data.site_xmat[sid].reshape(3,3)[:,0]
        goal=np.array([.8,0.,-.6])
        jr=np.zeros((3,self.model.nv));mujoco.mj_jacSite(self.model,self.data,None,jr,sid)
        # Axis differential: omega cross axis. Does not unnecessarily constrain wrist roll.
        axJ=np.cross(jr[:,self.vids].T,axis).T
        A=np.vstack([J,.16*axJ]);e=np.concatenate([error,.16*(goal-axis)])
        a=A.T@np.linalg.solve(A@A.T+.035**2*np.eye(9),.60*e)
        # Scale the whole vector rather than clipping individual joints, preserving direction.
        return a*min(1.,MAX_DELTA/max(np.max(np.abs(a)),1e-9))

    def predict_candidate(self,a,obs,horizon):
        d=self._planning;mujoco.mj_getState(self.model,self.data,self._state,self._state_spec)
        mujoco.mj_setState(self.model,d,self._state,self._state_spec);mujoco.mj_forward(self.model,d)
        limits=self.model.jnt_range[self.joints]
        # One command then brake toward current q on later intervals.
        d.ctrl[self.aids]=np.clip(d.qpos[self.qids]+np.clip(a,-MAX_DELTA,MAX_DELTA),limits[:,0],limits[:,1])
        contact=False;score=0.;err=0.
        for i in range(horizon):
            if i==1:d.ctrl[self.aids]=d.qpos[self.qids]
            for _ in range(self.substeps):
                mujoco.mj_step(self.model,d);contact|=self.table_contact(d)
            e=obs["targets"]-d.site_xpos[self.sites];err=float(np.max(np.linalg.norm(e,axis=1)))
            score+=float(np.sum(e*e))/horizon
            if self.task=="push":
                axis=d.site_xmat[self.sites[0]].reshape(3,3)[:,0]
                score+=.012*float(np.sum((axis-[.8,0,-.6])**2))/horizon
                if self.stage=="push":score+=2.*float(np.sum((self.block_position(d)[:2]-self.goal)**2))/horizon
        score+=.001*float(np.sum(a*a))
        return {"score":score,"contact":bool(contact),"predicted_error_m":err}

def choose_action(env,obs,config,models):
    config=validate_controller(config)
    if not obs["valid"]:return np.zeros(14),{"selected":"hold: vision lost","scores":[],"blocked":True}
    proposals={}
    for s in config["sources"]:
        if s=="dls":a=classical(env,obs)
        elif s=="pose":a=env.pose_action(obs)
        else:
            if s not in models:raise ValueError(f"Train/load {s} before selecting it")
            a=models[s].action(obs)
        proposals[s]=np.clip(a,-MAX_DELTA,MAX_DELTA)
    if config["strategy"]=="direct":
        name=next(iter(proposals));return proposals[name],{"selected":name,"scores":[],"blocked":False}
    blend=np.mean(list(proposals.values()),axis=0)
    if config["strategy"]=="blend":return blend,{"selected":"mean blend","scores":[],"blocked":False}
    candidates=list(proposals.items())
    if len(proposals)>1:candidates.append(("mean blend",blend))
    if "pose" in proposals:candidates.append(("half pose",.5*proposals["pose"]))
    elif "dls" in proposals:candidates.append(("half dls",.5*proposals["dls"]))
    candidates.append(("hold",np.zeros(14)))
    scores=[{"name":n,**env.predict_candidate(a,obs,config["horizon"])} for n,a in candidates]
    valid=[i for i,r in enumerate(scores) if not config["guard"] or not r["contact"]]
    if not valid:return np.zeros(14),{"selected":"STOP: all candidates predict table contact","scores":scores,"blocked":True}
    i=min(valid,key=lambda i:scores[i]["score"])
    return candidates[i][1],{"selected":candidates[i][0],"scores":scores,"blocked":False}
