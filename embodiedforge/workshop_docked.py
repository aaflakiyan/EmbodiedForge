"""Original HandEnv mechanics on the workshop's single live model and data.

All observations/actions use a station-local coordinate frame. The pelvis is
supported by an explicit MuJoCo equality constraint ONLY after measured docking.
Training resets are labelled experiments; station navigation never resets.
"""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .hands import HandEnv,HAND_MODEL,FINGERS,HALF
from .g1 import SIDES,JOINTS,RATE
from .workshop import STATIONS,dock,rotation

class DockedEnv(HandEnv):
    support_label="simulated stationary pelvis support while docked; no unsupported whole-body claim"
    library_path="runs/workshop-mentor-library"
    def __init__(self,workshop,size=192,render=True):
        self.workshop=workshop;self.model=workshop.model;self.data=workshop.data;self.size=size
        self.capture_observation_frames=False
        m=self.model
        self.renderer=mujoco.Renderer(m,height=size,width=size) if render else None
        self.camera=m.camera("overhead").id
        self.joints=[m.joint(f"{s}_{n}_joint").id for s in SIDES for n in JOINTS]
        self.qids=m.jnt_qposadr[self.joints];self.vids=m.jnt_dofadr[self.joints]
        self.aids=[m.actuator(f"{s}_{n}_joint").id for s in SIDES for n in JOINTS]
        self.sites=[m.site(s+"_work_tip").id for s in SIDES]
        self.hand_joint_ids=np.array([[m.joint(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.hand_q=m.jnt_qposadr[self.hand_joint_ids];self.hand_v=m.jnt_dofadr[self.hand_joint_ids]
        self.hand_a=np.array([[m.actuator(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.hand_geom=[]
        for i,s in enumerate(SIDES):
            self.hand_geom.append({k:set(workshop.worker.groups[i][j]) for j,k in enumerate(("thumb","middle","index"))})
        self.robot_geoms=workshop.worker.robot
        self.button_id=int(m.jnt_qposadr[m.joint("workshop_button_joint").id]);self.drawer_id=int(m.jnt_qposadr[m.joint("workshop_drawer_joint").id])
        self.substeps=round(1/(RATE*m.opt.timestep))
        self._spec=mujoco.mjtState.mjSTATE_INTEGRATION;self._state=np.empty(mujoco.mj_stateSize(m,self._spec));self._copy=mujoco.MjData(m)
        self._dock_state=np.empty_like(self._state);self.task=None;self.phase="idle";self.obs=None
        self.frame_id=None;self.visit=0;self.profile=dict(clearance=.20,approach=.075,scale=1.)
        self._domain_friction=m.geom_friction.copy();self._domain_mass=m.body_mass.copy();self._domain_inertia=m.body_inertia.copy()
        self.stand=np.fromstring(ET.parse(HAND_MODEL).getroot().find("./keyframe/key[@name='stand']").get("qpos"),sep=" ")
    def activate(self,task):
        e=self.workshop;m=self.model;d=self.data
        if e.stage!="docked" or e.arrived!=task or not d.eq_active[e.support_id]:raise ValueError("Actual docking and stationary support required")
        self.visit+=1;self.task=task;self.frame_id=f"{task}:{self.visit}:{d.time:.6f}"
        self.origin=np.r_[dock(task),0.];yaw=STATIONS[task][2]
        self.R=np.eye(3);self.R[:2,:2]=rotation(yaw)
        self.table_geom=m.geom("top_"+task).id;self.table_body=m.body("station_"+task).id
        self.active=(0,1) if task in ("dual_pick","tray") else (1,) if task=="pick_right" else (0,)
        self.objects={} if task in ("button","drawer") else {i:"tray" if task=="tray" else ("orange" if i==0 else "blue") for i in self.active}
        self.names={"plunger":"button_plunger","drawer":"drawer_prop","tray":"tray_prop","orange":task+"_orange","blue":task+"_blue"}
        self.free={};self.free_v={}
        for n in set(self.objects.values()):
            j=m.joint("tray_prop_free" if n=="tray" else self.names[n]+"_free").id
            self.free[n]=int(m.jnt_qposadr[j]);self.free_v[n]=int(m.jnt_dofadr[j])
        # Settle to the original arm posture through motor commands, not pose writes.
        d.ctrl[self.aids]=self.stand[self.qids]
        d.ctrl[self.hand_a]=self.finger_targets([0,0])
        for _ in range(150):mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        mujoco.mj_getState(m,d,self._dock_state,self._spec)
        self._cameras()
    def _cameras(self):
        m=self.model
        for name,pos,axes in (("overhead",[.50,0,2.],[[0,1,0],[-1,0,0]]),("front_view",[1.6,-1.8,1.5],[[.75,.66,0],[-.25,.28,.93]])):
            cid=m.camera(name).id;m.cam_pos[cid]=self.world_points(pos)
            x,y=np.array(axes)@self.R.T;x=x/np.linalg.norm(x);z=np.cross(x,y);z=z/np.linalg.norm(z);y=np.cross(z,x)
            q=np.empty(4);mujoco.mju_mat2Quat(q,np.column_stack([x,y,z]).ravel());m.cam_quat[cid]=q
        mujoco.mj_forward(m,self.data)
    def local_points(self,points):return (np.asarray(points)-self.origin)@self.R
    def world_points(self,points):return np.asarray(points)@self.R.T+self.origin
    def tip_positions(self,data=None):
        d=self.data if data is None else data
        return self.local_points(d.site_xpos[self.sites])
    def tip_rotations(self,data=None):
        d=self.data if data is None else data
        return self.R.T@d.site_xmat[self.sites].reshape(2,3,3)
    def jacobian(self):
        blocks=[]
        for site in self.sites:
            j=np.zeros((3,self.model.nv));mujoco.mj_jacSite(self.model,self.data,j,None,site)
            blocks.append(self.R.T@j[:,self.vids])
        return np.vstack(blocks)
    def rotation_jacobian(self,jr):return self.R.T@jr[:,self.vids]
    def position(self,name,data=None):
        d=self.data if data is None else data
        return self.local_points(d.xpos[self.model.body(self.names[name]).id])
    def centre(self,i):
        if self.task=="button":return self.position("plunger")
        if self.task=="drawer":return self.local_points(self.data.geom_xpos[self.model.geom("drawer_handle").id])
        n=self.objects[i]
        return self.local_points(self.data.geom_xpos[self.model.geom(f"tray_handle_{i}").id]) if n=="tray" else self.position(n)
    def object_geoms(self,i):
        n="button_cap" if self.task=="button" else "drawer_handle" if self.task=="drawer" else f"tray_handle_{i}" if self.task=="tray" else self.names[self.objects[i]]+"_geom"
        return {self.model.geom(n).id}
    def spawn(self,name,pos):
        q=self.free[name];v=self.free_v[name];yaw=STATIONS[self.task][2]
        self.data.qpos[q:q+7]=[*self.world_points(pos),np.cos(yaw/2),0,0,np.sin(yaw/2)]
        self.data.qvel[v:v+6]=0
    def camera_frames(self):
        if self.renderer is None:return np.zeros((self.size,self.size,3),np.uint8),np.zeros((self.size,self.size),np.float32)
        return super().camera_frames()
    def reset_task(self,task="pick_left",height=.8,seed=0,domain=None):
        e=self.workshop;m=self.model;d=self.data
        if task!=self.task or e.stage!="docked" or not d.eq_active[e.support_id]:raise ValueError("Navigate to the selected station before practice")
        if not .70<=height<=.94:raise ValueError("Table height outside experiment bounds")
        domain=domain or {};xy=np.asarray(domain.get("xy",(0.,0.)),float);friction=float(domain.get("friction",1.));payload=float(domain.get("payload",1.))
        if xy.shape!=(2,) or not np.isfinite(xy).all() or np.max(np.abs(xy))>.05 or not .25<=friction<=2 or not .5<=payload<=2:raise ValueError("Invalid domain")
        # An explicit episode reset at the same dock, never used to move between stations.
        mujoco.mj_setState(m,d,self._dock_state,self._spec)
        m.body_pos[self.table_body,2]=height-.8
        self.height=float(height);self.seed=int(seed);self.step_count=0;self.phase_steps=0;self.phase="clearance";self.events=[];self.done=False;self.failure=""
        self.manual_grip=None;self.manual_fingers=None;self.closure=np.zeros(2);self.grasp_streak=0;self.secure_seen=np.zeros(2,bool);self.hold_steps=0;self.release_steps=0
        self.contact_seen=np.zeros(2,bool);self.lifted=np.zeros(2,bool);self.dual_lift=False;self.max_press=0.;self.max_drawer=0.;self.grip=np.zeros(2)
        self.park=None;self.start={};self.pick_centres=None;self.release_targets=None
        self.goals=np.array([[.39,.25],[.39,-.25]]) if task!="tray" else np.array([[.47,.085],[.47,-.085]])
        dx,dy=np.random.default_rng(seed).uniform(-.004,.004,2)+xy
        # Only active task props are repositioned; explicitly labelled experimental reset.
        for i,n in self.objects.items():
            if n=="tray":self.spawn(n,[.405+dx,dy,height+.020])
            else:self.spawn(n,[.405+dx,(.16 if i==0 else -.16)+dy,height+HALF+.002])
        if task=="button":
            m.body_pos[m.body("button_plunger").id,:2]=[-.31+dx,.18+dy]
            m.geom_pos[m.geom("button_base").id,:2]=[-.31+dx,.18+dy]
            d.qpos[self.button_id]=0.;d.qvel[m.jnt_dofadr[m.joint("workshop_button_joint").id]]=0.
        if task=="drawer":
            m.body_pos[m.body("drawer_prop").id,:2]=[-.31+dx,.18+dy]
            m.geom_pos[m.geom("drawer_base").id,:2]=[-.31+dx,.18+dy]
            d.qpos[self.drawer_id]=0.;d.qvel[m.jnt_dofadr[m.joint("workshop_drawer_joint").id]]=0.
        if task in ("pick_left","pick_right","dual_pick"):
            for j,i in enumerate(self.active):m.geom_pos[m.geom(f"goal_{task}_{j}").id,:2]=self.goals[i]-[.70,0.]
        elif task=="tray":m.geom_pos[m.geom("goal_tray").id,:2]=self.goals.mean(0)-[.70,0.]
        gids=set().union(*(v for h in self.hand_geom for v in h.values()))
        for i in self.active:gids.update(self.object_geoms(i))
        for g in gids:m.geom_friction[g]=self._domain_friction[g];m.geom_friction[g,0]*=friction
        old_mass=m.body_mass.copy()
        for n in set(self.objects.values()):
            bid=m.body(self.names[n]).id;m.body_mass[bid]=self._domain_mass[bid]*payload;m.body_inertia[bid]=self._domain_inertia[bid]*payload
        if not np.array_equal(m.body_mass,old_mass):mujoco.mj_setConst(m,d)
        # Keep actual supported stance and native arm/finger actuators.
        d.ctrl[self.hand_a]=self.finger_targets([0,0])
        mujoco.mj_forward(m,d)
        for _ in range(25):mujoco.mj_step(m,d)
        self.park=self.tip_positions();self.start={n:self.position(n) for n in set(self.objects.values())}
        self.obs=self.observe();return self.obs
    def table_contact(self,d):
        return any((int(c.geom1)==self.table_geom and int(c.geom2) in self.robot_geoms) or (int(c.geom2)==self.table_geom and int(c.geom1) in self.robot_geoms) for c in d.contact[:d.ncon])
