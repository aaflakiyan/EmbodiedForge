"""Research protocol v2: live disturbances and physical push, with predictive arbitration.

The G1 is fixed-pelvis and uses a simulated spherical pusher on each wrist.
This is a simulation-only research experiment, not a real robot safety controller.
"""
import numpy as np
import mujoco
import xml.etree.ElementTree as ET
from .g1 import G1Env, MODEL, SIDES, MAX_DELTA
from .policies import classical

TASKS={"reach":"Reach both targets","push":"Push block into goal"}
RADIUS=.023
HALF=np.array([.025,.028,.055])

def scene(root,world,table):
    for side in SIDES:
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        wrist.find(f"site[@name='{side}_tip']").set("pos",".13 0 0")
        ET.SubElement(wrist,"geom",name=side+"_pusher",type="sphere",pos=".13 0 0",
                      size=str(RADIUS),mass=".035",rgba=".25 .33 .39 1",friction=".6 .01 .001")
    for x in (-.16,.16):
        for y in (-.32,.32):
            ET.SubElement(table,"geom",type="box",pos=f"{x} {y} -.36",size=".018 .018 .34",
                          rgba=".36 .39 .43 1",contype="0",conaffinity="0")
    body=ET.SubElement(world,"body",name="science_block",pos="2.2 2.2 .06")
    ET.SubElement(body,"freejoint",name="science_block_joint")
    ET.SubElement(body,"geom",name="science_block_geom",type="box",size=".025 .028 .055",
                  mass=".075",rgba="1 .28 .015 1",friction=".40 .005 .001")
    goal=ET.SubElement(world,"body",name="science_goal",mocap="true",pos="2.2 2.2 .003")
    ET.SubElement(goal,"geom",type="cylinder",size=".055 .002",rgba=".18 .85 .18 .65",
                  contype="0",conaffinity="0")
    torso=root.find(".//body[@name='torso_link']")
    ET.SubElement(torso,"camera",name="torso_view",pos=".10 0 .32",xyaxes="0 -1 0 .35 0 .93675",fovy="75")
    for side in SIDES:
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(wrist,"camera",name=side+"_wrist_view",pos=".08 .035 .04",xyaxes="0 -1 0 .22 0 .9755",fovy="85")
    # A diagnostic front camera; the policy still uses only the overhead RGB-D sensor.
    ET.SubElement(world,"camera",name="front_view",pos="1.5 0 1.2",xyaxes="0 1 0 -.25 0 .968",fovy="52")

class AdaptiveEnv(G1Env):
    def __init__(self,path=MODEL,size=192):
        super().__init__(path,size,scene_builder=scene)
        j=self.model.joint("science_block_joint").id
        self.block_q=int(self.model.jnt_qposadr[j]);self.block_v=int(self.model.jnt_dofadr[j])
        self.block_geom=self.model.geom("science_block_geom").id
        self.goal_mocap=int(self.model.body("science_goal").mocapid[0])
        self.task="reach";self.stage="reach";self.done=False;self.failure=""
        self.streak=0;self.step_count=0;self.touched=False;self.events=[]
        self.block_est=None;self.block_age=999;self.goal=np.array([.49,.18])
        self.shift=0.;self.target_x=.36;self.z_offset=0.
        self._planning=mujoco.MjData(self.model)
        self._state_spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self._state=np.empty(mujoco.mj_stateSize(self.model,self._state_spec))

    def reset_task(self,task="reach",height=.8,seed=0):
        if task not in TASKS:raise ValueError("Unknown task")
        self.task=task;self.seed=int(seed);self.stage="reach" if task=="reach" else "approach"
        self.done=False;self.failure="";self.streak=0;self.step_count=0;self.touched=False
        self.events=[];self.block_est=None;self.block_age=999;self.shift=0.;self.z_offset=0.
        self.obs=super().reset(height,seed)
        self.target_x=self.x
        # After base reset, initialise the physical task and settle on the actual table.
        self._place_block(task=="push")
        self._set_markers()
        for _ in range(20):mujoco.mj_step(self.model,self.data)
        self.obs=self.observe()
        return self.obs

    def _place_block(self,active):
        x=float(np.clip(self.x+.045,.395,.44));y=float(self.ys[0])
        self.goal=np.array([x+.080,y])
        p=[x,y,self.height+HALF[2]+.002] if active else [2.2,2.2,.06]
        self.data.qpos[self.block_q:self.block_q+7]=[*p,1,0,0,0]
        self.data.qvel[self.block_v:self.block_v+6]=0
        self.data.mocap_pos[self.goal_mocap]=[*self.goal,self.height+.003] if active else [2.2,2.2,.003]
        self.block_est=None;self.block_age=999
        mujoco.mj_forward(self.model,self.data)

    def _set_markers(self):
        # In pushing, markers are parked outside the scene: no hovering reach targets.
        if self.task=="push":
            for side in SIDES:self.data.mocap_pos[self.mocap[side+"_target"]]=[2.5,2.5,.1]
        else:
            for i,side in enumerate(SIDES):
                self.data.mocap_pos[self.mocap[side+"_target"]]=[self.x,self.ys[i],self.height+.12+self.z_offset]
        self.last_targets=None;self.missing=0
        mujoco.mj_forward(self.model,self.data)

    def retarget(self,height=None,x=None,shift=None,z=None):
        """Discrete external intervention; preserve robot q, dq and clock."""
        h=self.height if height is None else float(height)
        xx=self.x if x is None else float(x)
        sy=self.shift if shift is None else float(shift)
        zz=self.z_offset if z is None else float(z)
        if not np.isfinite([h,xx,sy,zz]).all() or not .70<=h<=.94 or not .34<=xx<=.44 or not -.07<=sy<=.07 or not -.04<=zz<=.08:
            raise ValueError("Geometry outside v2 research bounds")
        delta=h-self.height
        self.ys+=sy-self.shift;self.shift=sy;self.x=xx;self.z_offset=zz
        self.height=h;self.data.mocap_pos[self.mocap["table"]]=[.53,0,h-.025]
        if self.task=="push":
            # Translate the supported object with the desk; not a physical moving-table actuator.
            self.data.qpos[self.block_q+2]+=delta
            self.goal[1]+=0. # Goal changes are separate from robot target shifts.
            self.data.mocap_pos[self.goal_mocap]=[*self.goal,h+.003]
            self.block_est=None;self.block_age=999
        self._set_markers()
        self.streak=0;self.done=False;self.failure=""
        if self.task=="push":self.stage="approach";self.touched=False
        self.events.append({"step":self.step_count,"event":"geometry","height":h,"x":xx,"shift":sy,"z":zz})
        self.obs=self.observe()
        return self.obs

    def change_goal(self,x,y):
        if self.task!="push":raise ValueError("Goal zone is only used by pushing")
        x,y=float(x),float(y)
        if not .46<=x<=.58 or not .08<=y<=.28:raise ValueError("Goal outside forward pushing range")
        self.goal=np.array([x,y]);self.data.mocap_pos[self.goal_mocap]=[x,y,self.height+.003]
        mujoco.mj_forward(self.model,self.data)
        self.done=False;self.streak=0;self.stage="approach";self.touched=False
        self.events.append({"step":self.step_count,"event":"push_goal","xy":[x,y]})
        self.obs=self.observe();return self.obs

    def retask(self,task):
        if task not in TASKS:raise ValueError("Unknown task")
        self.task=task;self.stage="reach" if task=="reach" else "approach"
        self.done=False;self.failure="";self.streak=0;self.touched=False
        self._place_block(task=="push");self._set_markers()
        self.events.append({"step":self.step_count,"event":"retask","task":task})
        self.obs=self.observe();return self.obs

    def block_position(self,data=None):
        return (self.data if data is None else data).qpos[self.block_q:self.block_q+3].copy()

    def _locate_block(self,rgb,depth):
        r,g,b=rgb.astype(float).transpose(2,0,1)
        mask=(r>90)&(r>1.7*g)&(g>1.3*b)&(g>18)&(depth>0)&np.isfinite(depth)
        v,u=np.where(mask)
        if len(u)<4:return None
        # Orange top is nearest to the overhead camera. Backproject median visible surface.
        z=np.median(depth[v,u]);f=self.size/(2*np.tan(np.deg2rad(self.model.cam_fovy[self.camera])/2))
        local=np.array([(np.median(u)+.5-self.size/2)*z/f,-(np.median(v)+.5-self.size/2)*z/f,-z])
        p=self.data.cam_xpos[self.camera]+self.data.cam_xmat[self.camera].reshape(3,3)@local
        p[2]-=HALF[2]
        if not .30<p[0]<.76 or not -.40<p[1]<.40:return None
        return p

    def observe(self):
        if self.task=="reach":return super().observe()
        rgb,depth=self.camera_frames()
        p=self._locate_block(rgb,depth)
        if p is not None:self.block_est=p;self.block_age=0
        else:self.block_age+=1
        tips=self.data.site_xpos[self.sites].copy()
        q=self.data.qpos[self.qids].copy();dq=self.data.qvel[self.vids].copy()
        valid=self.block_est is not None and self.block_age<=8
        targets=tips.copy()
        if valid:
            p=self.block_est
            direction=self.goal-p[:2];distance=np.linalg.norm(direction)
            direction=direction/max(distance,1e-6)
            # Aim for the centre of a pusher behind the block, then advance along the goal direction.
            back=.025+RADIUS
            target_xy=p[:2]-direction*(back+.035) if self.stage=="approach" else self.goal+direction*.028
            targets[0]=[*target_xy,self.height+.085]
            # Park right hand near its starting workspace, clear of the block.
            targets[1]=[.33,-.23,self.height+.18]
        return {"rgb":rgb,"depth":depth,"q":q,"dq":dq,"tips":tips,"targets":targets,"valid":valid,
                "features":np.concatenate([q,dq,tips.ravel(),targets.ravel(),(targets-tips).ravel(),[float(valid)]]).astype(np.float32)}

    def after_substep(self):
        if self.task!="push":return
        for c in self.data.contact[:self.data.ncon]:
            if (c.geom1==self.block_geom and c.geom2 in self.robot_geoms) or (c.geom2==self.block_geom and c.geom1 in self.robot_geoms):
                self.touched=True

    def step_task(self,action):
        obs,contact=super().step(action);self.step_count+=1
        if contact:self.failure="Robot–table contact"
        if self.task=="reach":
            good=np.max(self.truth_error())<.045
        else:
            if self.stage=="approach" and obs["valid"] and np.linalg.norm(obs["tips"][0]-obs["targets"][0])<.035:
                self.stage="push";self.events.append({"step":self.step_count,"event":"contact_phase"});obs=self.observe()
            p=self.block_position()
            good=self.touched and np.linalg.norm(p[:2]-self.goal)<.045 and self.height+.025<p[2]<self.height+.12
            if p[2]<self.height-.01:self.failure="Block fell"
        self.streak=self.streak+1 if good else 0
        self.done=self.streak>=3 and not self.failure
        self.obs=obs
        return obs,contact

    def error(self):
        if self.task=="reach":return float(np.max(self.truth_error()))
        return float(np.linalg.norm(self.block_position()[:2]-self.goal))

    def predict(self,action,obs):
        """One real MuJoCo control interval in a private copy of MjData.

        The model uses simulated full state, including object state; this is an oracle
        simulator dynamics assumption, not an observation-only learned world model.
        """
        d=self._planning
        mujoco.mj_getState(self.model,self.data,self._state,self._state_spec)
        mujoco.mj_setState(self.model,d,self._state,self._state_spec)
        mujoco.mj_forward(self.model,d)
        limits=self.model.jnt_range[self.joints]
        d.ctrl[self.aids]=np.clip(d.qpos[self.qids]+np.clip(action,-MAX_DELTA,MAX_DELTA),limits[:,0],limits[:,1])
        collision=False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,d)
            for c in d.contact[:d.ncon]:
                if (c.geom1==self.table_geom and c.geom2 in self.robot_geoms) or (c.geom2==self.table_geom and c.geom1 in self.robot_geoms):
                    collision=True
        e=obs["targets"]-d.site_xpos[self.sites]
        score=float(np.sum(e*e)+.0005*np.sum(action*action)+10*collision)
        return score,collision,float(np.max(np.linalg.norm(e,axis=1)))

def control(env,obs,method,model=None):
    if not obs["valid"]:return np.zeros(14),{"selected":"hold: vision unavailable","scores":[]}
    expert=classical(env,obs)
    if method=="classical":return expert,{"selected":"DLS","scores":[]}
    if method in ("bc","act","diffusion"):
        if model is None:raise ValueError("Train or load a model first")
        return model.action(obs),{"selected":method,"scores":[]}
    if method not in ("predictive","hybrid"):raise ValueError(method)
    candidates=[("DLS",expert),("half DLS",.5*expert),("hold",np.zeros(14))]
    if method=="hybrid":
        if model is None:raise ValueError("Hybrid requires learned model")
        a=model.action(obs)
        candidates=[("learned",a),("blend",.5*(a+expert))]+candidates
    records=[]
    for name,action in candidates:
        score,contact,error=env.predict(action,obs)
        records.append({"name":name,"score":score,"contact":contact,"predicted_error_m":error})
    # Hard rejection of candidates predicted to hit the table; hold if all are unsafe.
    safe=[i for i,r in enumerate(records) if not r["contact"]]
    if not safe:return np.zeros(14),{"selected":"hold: no safe candidate","scores":records}
    i=min(safe,key=lambda i:records[i]["score"])
    return candidates[i][1],{"selected":candidates[i][0],"scores":records}
