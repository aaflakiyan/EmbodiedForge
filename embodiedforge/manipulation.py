"""Contact manipulation bench: G1 with simulated contact-adhesion tools.

All objects have MuJoCo dynamics. No weld, teleport or fake attachment during a trial.
The task supervisor uses oracle object state for this initial mechanics qualification.
"""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
from .g1 import G1Env, MODEL, SIDES, MAX_DELTA
from .science import scene as base_scene
from .policies import classical

TASKS={
    "pick_left":"Left-hand pick and place",
    "pick_right":"Right-hand pick and place",
    "dual_pick":"Two-object simultaneous pick and place",
    "tray":"Two-handed tray lift and carry",
    "button":"Press a spring-loaded button",
    "drawer":"Pull open a sliding drawer",
}
RAD=.022
def add_box(world,name,size,color,mass):
    b=ET.SubElement(world,"body",name=name,pos="2 2 .1")
    ET.SubElement(b,"freejoint",name=name+"_joint")
    ET.SubElement(b,"geom",name=name+"_geom",type="box",size=size,rgba=color,mass=str(mass),
                  friction="1.0 .03 .002",condim="4")
    return b

def scene(root,world,table):
    base_scene(root,world,table)
    # Remove original pusher; mount separate adhesive contact body at each wrist.
    for side in SIDES:
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        wrist.remove(wrist.find(f"geom[@name='{side}_pusher']"))
        wrist.find(f"site[@name='{side}_tip']").set("pos",".18 0 0")
        pad=ET.SubElement(wrist,"body",name=side+"_pad",pos=".18 0 0")
        ET.SubElement(pad,"geom",name=side+"_pad_geom",type="sphere",size=str(RAD),mass=".035",
                      rgba=".10 .18 .24 1",friction="1.5 .05 .005",condim="4",margin=".003",gap=".001")
        ET.SubElement(root.find("actuator"),"adhesion",name=side+"_grip",body=side+"_pad",
                      gain="12",ctrlrange="0 1")
    add_box(world,"orange",".027 .027 .025","1 .30 .04 1",.065)
    add_box(world,"blue",".027 .027 .025",".08 .34 1 1",.065)
    add_box(world,"tray",".045 .125 .018",".8 .65 .12 1",.14)
    # Spring-loaded vertical plunger, fixed base moves only on reset.
    b=ET.SubElement(world,"body",name="button_base",pos="2 2 .1")
    ET.SubElement(b,"geom",name="button_base_geom",type="box",size=".045 .045 .018",pos="0 0 .018",rgba=".25 .25 .28 1")
    p=ET.SubElement(b,"body",name="plunger",pos="0 0 .075")
    ET.SubElement(p,"joint",name="button_joint",type="slide",axis="0 0 -1",range="0 .025",stiffness="140",damping="3",springref="0")
    ET.SubElement(p,"geom",name="button_geom",type="cylinder",size=".027 .012",mass=".035",rgba=".9 .05 .12 1")
    b=ET.SubElement(world,"body",name="drawer_base",pos="2 2 .1")
    ET.SubElement(b,"geom",name="drawer_base_geom",type="box",size=".055 .07 .012",pos="0 0 .012",rgba=".25 .28 .32 1")
    p=ET.SubElement(b,"body",name="drawer",pos="0 0 .045")
    ET.SubElement(p,"joint",name="drawer_joint",type="slide",axis="-1 0 0",range="0 .085",damping="2",frictionloss=".35")
    ET.SubElement(p,"geom",name="drawer_geom",type="box",size=".047 .06 .020",mass=".14",rgba=".43 .49 .58 1")
    ET.SubElement(p,"geom",name="drawer_handle",type="box",pos="-.055 0 .015",size=".015 .035 .015",mass=".025",rgba=".9 .63 .15 1")
    for side,y in zip(SIDES,(.17,-.17)):
        b=ET.SubElement(world,"body",name=side+"_destination",mocap="true",pos="2 2 .01")
        ET.SubElement(b,"geom",type="cylinder",size=".047 .002",rgba=".1 .8 .25 .65",contype="0",conaffinity="0")

class ContactEnv(G1Env):
    def __init__(self,path=MODEL,size=192):
        super().__init__(path,size,scene_builder=scene)
        self.grip_ids=[self.model.actuator(s+"_grip").id for s in SIDES]
        self.pad_ids=[self.model.geom(s+"_pad_geom").id for s in SIDES]
        self.free={n:int(self.model.jnt_qposadr[self.model.joint(n+"_joint").id]) for n in ("orange","blue","tray","science_block")}
        self.free_v={n:int(self.model.jnt_dofadr[self.model.joint(n+"_joint").id]) for n in self.free}
        self.button_id=int(self.model.jnt_qposadr[self.model.joint("button_joint").id])
        self.drawer_id=int(self.model.jnt_qposadr[self.model.joint("drawer_joint").id])
        self.dest_ids=[int(self.model.body(s+"_destination").mocapid[0]) for s in SIDES]
        self.phase="idle";self.task="pick_left";self.step_count=0;self.done=False;self.failure=""
        self._spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self._state=np.empty(mujoco.mj_stateSize(self.model,self._spec))
        self._copy=mujoco.MjData(self.model)

    def tip_positions(self,data=None):
        d=self.data if data is None else data
        return d.site_xpos[self.sites].copy()
    def tip_rotations(self,data=None):
        d=self.data if data is None else data
        return d.site_xmat[self.sites].reshape(2,3,3).copy()
    def world_points(self,points):return np.asarray(points)
    def rotation_jacobian(self,jr):return jr[:,self.vids]
    def position(self,name,data=None):
        d=self.data if data is None else data
        return d.xpos[self.model.body(name).id].copy()

    def spawn(self,name,pos):
        q=self.free[name];v=self.free_v[name]
        self.data.qpos[q:q+7]=[*pos,1,0,0,0]
        self.data.qvel[v:v+6]=0

    def reset_task(self,task="pick_left",height=.80,seed=0):
        if task not in TASKS or not .70<=height<=.94:raise ValueError("Unknown task or height")
        self.task=task;self.height=float(height);self.seed=int(seed);self.step_count=0;self.done=False;self.failure=""
        self.phase="clearance" if task in ("pick_left","pick_right","dual_pick","tray") else "approach";self.phase_steps=0;self.events=[];self.contact_seen=np.zeros(2,bool)
        self.lifted=np.zeros(2,bool);self.dual_lift=False;self.max_press=0.;self.max_drawer=0.;self.grip=np.zeros(2)
        self.park=None;self.start={};self.last_targets=None;self.missing=0
        self.active=(0,1) if task in ("dual_pick","tray") else (1,) if task=="pick_right" else (0,)
        self.objects={i:"tray" if task=="tray" else ("orange" if i==0 else "blue") for i in self.active}
        self.goals=np.array([[.39,.25],[.39,-.25]])
        rng=np.random.default_rng(seed);dx,dy=rng.uniform(-.004,.004,2)
        mujoco.mj_resetData(self.model,self.data)
        # Extra free bodies and mechanism joints are after the original G1 joints.
        self.data.qpos[:len(self.stand)]=self.stand
        self.data.ctrl[:len(self.stand)]=self.stand
        self.x=.37;self.ys=np.array([.18,-.18]);self.set_height(height)
        for side in SIDES:self.data.mocap_pos[self.mocap[side+"_target"]]=[2.5,2.5,.1]
        self.data.mocap_pos[self.model.body("science_goal").mocapid[0]]=[2.5,2.5,.1]
        for j,n in enumerate(self.free):self.spawn(n,[1.8+.22*j,2.,.12])
        for i,n in self.objects.items():
            if n=="tray":self.spawn(n,[.40+dx,dy,height+.020])
            elif task.startswith("pick") or task=="dual_pick":self.spawn(n,[.40+dx,(.16 if i==0 else -.16)+dy,height+.027])
        for i,n in enumerate(("button_base","drawer_base")):
            pos=[.39+dx,.18+dy,height] if task==("button" if i==0 else "drawer") else [2.3,2.3,.10]
            self.model.body_pos[self.model.body(n).id]=pos
        for i,m in enumerate(self.dest_ids):
            self.data.mocap_pos[m]=[*self.goals[i],height+.003] if i in self.active and task in ("pick_left","pick_right","dual_pick") else [2.4,2.4,.01]
        if task=="tray":
            self.goals[:]=[[.47,.085],[.47,-.085]]
            for i,m in enumerate(self.dest_ids):self.data.mocap_pos[m]=[*self.goals[i],height+.003]
        mujoco.mj_forward(self.model,self.data)
        for _ in range(25):mujoco.mj_step(self.model,self.data)
        self.park=self.data.site_xpos[self.sites].copy()
        self.start={n:self.position(n) for n in set(self.objects.values())}
        self.obs=self.observe()
        return self.obs

    def contacts(self,data=None):
        d=self.data if data is None else data
        seen=np.zeros(2,bool);force=np.zeros(2)
        for k,c in enumerate(d.contact[:d.ncon]):
            for i in self.active:
                name="button_geom" if self.task=="button" else "drawer_handle" if self.task=="drawer" else self.objects[i]+"_geom"
                gid=self.model.geom(name).id
                if {int(c.geom1),int(c.geom2)}=={gid,self.pad_ids[i]}:
                    seen[i]=True
                    f=np.zeros(6);mujoco.mj_contactForce(self.model,d,k,f);force[i]+=abs(f[0])
        return seen,force

    def desired(self):
        t=self.park.copy();grip=np.zeros(2)
        if self.task in ("button","drawer"):
            if self.task=="button":
                p=self.position("plunger");top=p[2]+.012
                t[0]=[p[0],p[1],top+RAD+(.075 if self.phase=="approach" else -.023)]
            else:
                p=self.data.geom_xpos[self.model.geom("drawer_handle").id].copy()
                t[0]=p+[-RAD-.015-(.06 if self.phase=="pull" else .035 if self.phase in ("approach","release") else 0),0,.045 if self.phase=="release" else 0]
                if self.phase in ("engage","pull"):grip[0]=1.
            return t,grip
        for i,n in self.objects.items():
            if self.phase=="clearance":
                t[i]=[.18,.18 if i==0 else -.18,self.height+.20]
                continue
            p=self.position(n)
            off=np.array([0,.085 if i==0 else -.085,0]) if self.task=="tray" else np.zeros(3)
            half=.018 if self.task=="tray" else .025
            contact=p+off+[0,0,half+RAD-.003]
            if self.phase=="approach":t[i]=contact+[0,0,.075]
            elif self.phase=="engage":t[i]=contact;grip[i]=1.
            elif self.phase=="lift":
                t[i]=self.start[n]+off+[0,0,half+RAD+.075];grip[i]=1.
            elif self.phase=="carry":
                t[i]=[*self.goals[i],self.height+half*2+RAD+.075];grip[i]=1.
            elif self.phase=="lower":
                t[i]=[*self.goals[i],self.height+half*2+RAD-.001];grip[i]=1.
            else:t[i]=[*self.goals[i],self.height+half*2+RAD+.07]
        return t,grip

    def observe(self):
        # State-based manipulation does not consume pixels. The docked UI requests real frames on demand.
        rgb,depth=self.camera_frames() if getattr(self,"capture_observation_frames",True) else (None,None)
        targets,grip=self.desired()
        q=self.data.qpos[self.qids].copy();dq=self.data.qvel[self.vids].copy()
        tips=self.tip_positions()
        seen,force=self.contacts()
        return dict(rgb=rgb,depth=depth,q=q,dq=dq,tips=tips,targets=targets,valid=True,
                    grip=grip,contact=seen,force=force,features=np.concatenate([q,dq,tips.ravel(),targets.ravel(),(targets-tips).ravel(),[1.]]).astype(np.float32))

    def pose_action(self,obs):
        # Downward tool axis for top pickup; horizontal forward for drawer handle.
        if self.phase=="clearance":return classical(self,obs)
        J=self.jacobian();error=(obs["targets"]-obs["tips"]).ravel()
        blocks=[J];errors=[error]
        for i in self.active:
            axis=self.data.site_xmat[self.sites[i]].reshape(3,3)[:,0]
            desired=np.array([1.,0.,0.]) if self.task=="drawer" else np.array([0.,0.,-1.])
            jr=np.zeros((3,self.model.nv));mujoco.mj_jacSite(self.model,self.data,None,jr,self.sites[i])
            blocks.append(.14*np.cross(jr[:,self.vids].T,axis).T);errors.append(.14*(desired-axis))
        A=np.vstack(blocks);e=np.concatenate(errors)
        a=A.T@np.linalg.solve(A@A.T+.035**2*np.eye(len(e)),.55*e)
        return a*min(1.,.055/max(np.max(np.abs(a)),1e-9))

    def table_contact(self,d):
        return any((c.geom1==self.table_geom and c.geom2 in self.robot_geoms) or (c.geom2==self.table_geom and c.geom1 in self.robot_geoms) for c in d.contact[:d.ncon])

    def command(self,d,a,grip):
        limits=self.model.jnt_range[self.joints]
        d.ctrl[self.aids]=np.clip(d.qpos[self.qids]+np.clip(a,-MAX_DELTA,MAX_DELTA),limits[:,0],limits[:,1])
        # Adhesion may only be activated on the intended object; no attaching to table.
        contact,_=self.contacts(d)
        d.ctrl[self.grip_ids]=np.asarray(grip)*contact

    def predict_candidate(self,a,obs,horizon):
        mujoco.mj_getState(self.model,self.data,self._state,self._spec)
        d=self._copy;mujoco.mj_setState(self.model,d,self._state,self._spec);mujoco.mj_forward(self.model,d)
        self.command(d,a,obs["grip"]);hit=False;cost=0.
        for i in range(horizon):
            if i:d.ctrl[self.aids]=d.qpos[self.qids]
            for _ in range(self.substeps):
                mujoco.mj_step(self.model,d);hit|=self.table_contact(d)
            e=obs["targets"]-d.site_xpos[self.sites]
            cost+=float(np.sum(e*e))/horizon
            for j in self.active:
                axis=d.site_xmat[self.sites[j]].reshape(3,3)[:,0]
                desired=[1,0,0] if self.task=="drawer" else [0,0,-1]
                cost+=.012*float(np.sum((axis-desired)**2))/horizon
        return dict(score=cost+.001*float(np.sum(a*a)),contact=bool(hit),predicted_error_m=float(np.max(np.linalg.norm(e,axis=1))))

    def transition(self,phase):
        self.phase=phase;self.phase_steps=0;self.events.append({"step":self.step_count,"phase":phase})

    def step_task(self,action):
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError("Invalid action")
        _,grip=self.desired();self.grip=grip.copy()
        hit=False
        for k in range(self.substeps):
            if k==0:self.command(self.data,a,grip)
            else:self.data.ctrl[self.grip_ids]=grip*self.contacts()[0]
            mujoco.mj_step(self.model,self.data)
            hit|=self.table_contact(self.data)
            seen,_=self.contacts();self.contact_seen|=seen
        self.step_count+=1;self.phase_steps+=1
        o=self.observe();close=all(np.linalg.norm(o["tips"][i]-o["targets"][i])<.025 for i in self.active)
        if hit:self.failure="Robot-table contact"
        if self.task=="button":
            self.max_press=max(self.max_press,float(self.data.qpos[self.button_id]))
            if self.phase=="approach" and close:self.transition("press")
            elif self.phase=="press" and self.max_press>=.016 and self.contact_seen[0]:self.done=True
        elif self.task=="drawer":
            self.max_drawer=max(self.max_drawer,float(self.data.qpos[self.drawer_id]))
            if self.phase=="approach" and close:self.transition("engage")
            elif self.phase=="engage" and o["contact"][0]:self.transition("pull")
            elif self.phase=="pull" and self.max_drawer>=.055 and self.contact_seen[0]:self.transition("release")
            elif self.phase=="release" and self.phase_steps>=8:self.done=bool(float(self.data.qpos[self.drawer_id])>=.05 and not o["contact"][0])
        else:
            for i,n in self.objects.items():
                self.lifted[i]|=self.position(n)[2]-self.start[n][2]>.045 and self.contact_seen[i]
            if self.task=="tray":
                self.dual_lift|=bool(np.all(o["contact"]) and self.position("tray")[2]-self.start["tray"][2]>.045)
            if self.phase=="clearance" and close:self.transition("approach")
            elif self.phase=="approach" and close:self.transition("engage")
            elif self.phase=="engage" and all(o["contact"][i] for i in self.active):self.transition("lift")
            elif self.phase=="lift" and all(self.lifted[i] for i in self.active) and (self.task!="tray" or self.dual_lift):self.transition("carry")
            elif self.phase=="carry" and close:self.transition("lower")
            elif self.phase=="lower" and (close or self.phase_steps>=35):self.transition("release")
            elif self.phase=="release" and self.phase_steps>=15:
                if self.task=="tray":
                    p=self.position("tray");goal=self.goals.mean(axis=0)
                    self.done=bool(self.dual_lift and np.linalg.norm(p[:2]-goal)<.05 and abs(p[2]-self.height-.018)<.025)
                else:self.done=all(self.lifted[i] and np.linalg.norm(self.position(n)[:2]-self.goals[i])<.045 and abs(self.position(n)[2]-self.height-.025)<.025 for i,n in self.objects.items())
            if any(self.position(n)[2]<self.height-.03 for n in self.objects.values()):self.failure="Object dropped off table"
        if self.failure:self.done=False
        self.obs=self.observe() if self.phase_steps==0 else o
        return self.obs,hit

    def metrics(self):
        return dict(success=bool(self.done and not self.failure),phase=self.phase,steps=self.step_count,failure=self.failure,
                    pad_contact=self.contact_seen.tolist(),lifted=self.lifted.tolist(),dual_lift=bool(self.dual_lift),
                    button_travel_m=self.max_press,drawer_travel_m=self.max_drawer,events=self.events)
