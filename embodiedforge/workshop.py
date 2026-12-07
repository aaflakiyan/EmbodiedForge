"""One continuous floating-base workshop with policy-driven navigation and manipulation."""
from pathlib import Path
from collections import deque
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .hands import HAND_MODEL,FINGERS,OPEN,CLOSED
from .workshop_tasks import WorkTask
from .workshop_teaching import Teaching
from .manipulation import TASKS
from .g1 import JOINTS

ASSETS=Path(__file__).resolve().parents[1]/"vendor"/"g1-walk"
NAMES=tuple(s+"_"+j+"_joint" for s in ("left","right") for j in ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"))+("waist_yaw_joint","waist_roll_joint","waist_pitch_joint")+tuple(s+"_"+j+"_joint" for s in ("left","right") for j in JOINTS)
MAP=np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])
DEFAULT=np.array([-.1,-.1,0,0,0,0,0,0,0,.3,.3,.3,.3,-.2,-.2,.25,-.25,0,0,0,0,.97,.97,.15,-.15,0,0,0,0])
KP=np.array([100,100,100,150,40,40]*2+[200]*3+[40]*14)
KD=np.array([2,2,2,4,2,2]*2+[5]*3+[10]*14)
# Fixed, intentionally irregular layout. Task choice never rebuilds the scene.
# x,y, yaw of the local table frame: robot approaches along local +X.
STATIONS=dict(pick_left=(1.34,-2.7,0.),pick_right=(-1.47,-1.65,np.pi),
              dual_pick=(1.50,-.52,0.),tray=(-1.38,.50,np.pi),
              button=(1.32,1.76,0.),drawer=(-1.53,2.85,np.pi))
HEIGHT=.80
DOCK_DISTANCE=.70

def rotation(yaw):
    return np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
def point(task,x,y):
    cx,cy,yaw=STATIONS[task]
    return np.array([cx,cy])+rotation(yaw)@np.array([x,y])
def dock(task):return point(task,-DOCK_DISTANCE,0)
def angle(x):return float(np.arctan2(np.sin(x),np.cos(x)))

def add_geom(parent,name,typ,size,pos,rgba,**kw):
    return ET.SubElement(parent,"geom",name=name,type=typ,size=size,pos=pos,rgba=rgba,**kw)

def workshop_model():
    root=ET.parse(HAND_MODEL).getroot()
    root.find("compiler").set("meshdir",str(HAND_MODEL.parent/"assets"))
    root.find("option").set("timestep",".002")
    root.remove(root.find("keyframe"))
    for side in ("left","right"):
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(wrist,"site",name=side+"_work_tip",pos=f".145 {-.047 if side=='left' else .047} 0",size=".005",rgba=".1 .8 .8 0")
        ET.SubElement(wrist,"site",name=side+"_press_tip",pos=".205 .004 .0285",size=".005",rgba=".1 .8 .8 0")
        for f in FINGERS:
            act=root.find(f"./actuator/position[@name='{side}_hand_{f}_joint']")
            act.set("kp","35");act.set("dampratio","1")
            for g in wrist.findall(f".//body[@name='{side}_hand_{f}_link']/geom"):
                if g.get("class")=="collision":g.set("friction","1.2 .015 .001");g.set("condim","4")
    world=root.find("worldbody")
    # Explicit simulated stationary support, disabled throughout walking.
    ET.SubElement(world,"body",name="dock_support",mocap="true",pos="0 0 .79")
    eq=root.find("equality")
    if eq is None:eq=ET.SubElement(root,"equality")
    ET.SubElement(eq,"weld",name="station_support",body1="pelvis",body2="dock_support",active="false",relpose="0 0 0 1 0 0 0",solref=".01 1")
    ET.SubElement(world,"camera",name="overhead",pos="0 0 2",xyaxes="0 1 0 -1 0 0",fovy="58")
    ET.SubElement(world,"camera",name="front_view",pos="1.6 -1.8 1.5",xyaxes=".75 .66 0 -.25 .28 .93",fovy="55")
    pelvis=world.find("body[@name='pelvis']")
    ET.SubElement(pelvis,"camera",name="torso_view",pos=".14 0 .36",xyaxes="0 -1 0 -.8 0 .6",fovy="78")
    for side in ("left","right"):
        wrist=pelvis.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(wrist,"camera",name=side+"_wrist_view",pos=".08 0 .045",xyaxes="0 -1 0 -.94 0 .34",fovy="82")
    ET.SubElement(world,"light",pos="0 0 5",diffuse=".9 .9 .9",ambient=".55 .55 .55")
    ET.SubElement(world,"light",pos="-3 2 4",diffuse=".45 .45 .5")
    add_geom(world,"floor","plane","6 6 .1","0 0 0",".27 .30 .33 1",friction="1 .01 .001")
    for i,(task,(x,y,yaw)) in enumerate(STATIONS.items()):
        table=ET.SubElement(world,"body",name="station_"+task,pos=f"{x} {y} 0",euler=f"0 0 {yaw}")
        # Low-profile warm grey work surfaces, dark powder-coated frames, no headboards.
        add_geom(table,"top_"+task,"box",".35 .47 .030",f"0 0 {HEIGHT-.030}",".66 .65 .61 1",friction="1 .01 .001")
        for j,(dx,dy) in enumerate(((-.25,-.40),(-.25,.40),(.25,-.40),(.25,.40))):
            add_geom(table,f"leg_{task}_{j}","box",".025 .025 .38",f"{dx} {dy} .38",".12 .15 .18 1")
        add_geom(table,"brace_"+task,"box",".23 .025 .025","0 .40 .13",".12 .15 .18 1")
        add_geom(table,"brace2_"+task,"box",".23 .025 .025","0 -.40 .13",".12 .15 .18 1")
        def obj(n,dx,dy,typ,size,rgba,mass):
            px,py=point(task,dx,dy)
            body=ET.SubElement(world,"body",name=task+"_"+n,pos=f"{px} {py} {HEIGHT+(.019 if typ=='box' else .048)}",euler=f"0 0 {yaw}")
            ET.SubElement(body,"freejoint",name=task+"_"+n+"_free")
            add_geom(body,task+"_"+n+"_geom",typ,size,"0 0 0",rgba,mass=str(mass),friction="1 .01 .001",condim="4")
        if task in ("pick_left","pick_right","dual_pick"):
            if task!="pick_right":obj("orange",-.20,.15,"cylinder",".020 .047","1 .30 .04 1",.065)
            if task!="pick_left":obj("blue",-.20,-.15,"cylinder",".020 .047",".08 .34 1 1",.065)
            for j,dy in enumerate((.28,-.28) if task=="dual_pick" else (.28,) if task=="pick_left" else (-.28,)):
                add_geom(table,f"goal_{task}_{j}","cylinder",".055 .002",f"-.16 {dy} {HEIGHT+.002}",".15 .62 .35 .8",contype="0",conaffinity="0")
        elif task=="tray":
            px,py=point(task,-.18,0)
            body=ET.SubElement(world,"body",name="tray_prop",pos=f"{px} {py} {HEIGHT+.019}",euler=f"0 0 {yaw}")
            ET.SubElement(body,"freejoint",name="tray_prop_free");add_geom(body,"tray_surface","box",".055 .125 .018","0 0 0",".62 .60 .54 1",mass=".14")
            for j,dy in enumerate((.085,-.085)):add_geom(body,f"tray_handle_{j}","cylinder",".018 .042",f"0 {dy} .060",".75 .65 .34 1",mass=".025",condim="4")
            add_geom(table,"goal_tray","box",".067 .14 .002",f".02 0 {HEIGHT+.002}",".15 .62 .35 .65",contype="0",conaffinity="0")
        elif task=="button":
            add_geom(table,"button_base","box",".055 .055 .018",f"-.21 .15 {HEIGHT+.018}",".20 .25 .30 1")
            p=ET.SubElement(table,"body",name="button_plunger",pos=f"-.21 .15 {HEIGHT+.075}")
            ET.SubElement(p,"joint",type="slide",axis="0 0 -1",range="0 .025",stiffness="140",damping="3",name="workshop_button_joint")
            add_geom(p,"button_cap","cylinder",".042 .014","0 0 0",".9 .05 .12 1",mass=".04")
        else:
            add_geom(table,"drawer_base","box",".085 .11 .022",f"-.10 .13 {HEIGHT+.022}",".24 .28 .32 1")
            p=ET.SubElement(table,"body",name="drawer_prop",pos=f"-.10 .13 {HEIGHT+.075}")
            ET.SubElement(p,"joint",type="slide",axis="-1 0 0",range="0 .085",damping="2",frictionloss=".35",name="workshop_drawer_joint")
            add_geom(p,"drawer_case","box",".08 .09 .035","0 0 0",".43 .49 .58 1",mass=".14")
            add_geom(p,"drawer_handle","cylinder",".017 .038","-.11 0 .02",".75 .65 .34 1",mass=".025",condim="4")
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

class Workshop:
    def __init__(self,policy_path=None,teaching_out=None,supported=False):
        import onnxruntime as ort
        path=Path(policy_path or ASSETS/"policy.onnx")
        if not path.is_file():raise FileNotFoundError("Run python scripts/fetch_walk_policy.py first")
        self.model=workshop_model();self.data=mujoco.MjData(self.model);self.supported=supported
        self.support_id=self.model.equality("station_support").id;self.support_mocap=int(self.model.body("dock_support").mocapid[0])
        self.native_gain=self.model.actuator_gainprm.copy();self.native_bias=self.model.actuator_biasprm.copy()
        self.pelvis=self.model.body("pelvis").id
        self.joints=np.array([self.model.joint(n).id for n in NAMES])[MAP]
        self.q=self.model.jnt_qposadr[self.joints];self.v=self.model.jnt_dofadr[self.joints]
        self.a=np.array([self.model.actuator(NAMES[i]).id for i in MAP])
        self.root_q=int(self.model.jnt_qposadr[0])
        if self.model.jnt_type[0]!=mujoco.mjtJoint.mjJNT_FREE:raise RuntimeError("Expected free-floating pelvis")
        for k,i in enumerate(self.a):
            kp,kd=KP[MAP[k]],KD[MAP[k]]
            self.model.actuator_gainprm[i,0]=kp
            self.model.actuator_biasprm[i,1]=-kp;self.model.actuator_biasprm[i,2]=-kd
        opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
        self.net=ort.InferenceSession(str(path),sess_options=opt,providers=["CPUExecutionProvider"])
        self.input=self.net.get_inputs()[0].name
        if self.net.get_inputs()[0].shape[-1]!=480 or self.net.get_outputs()[0].shape[-1]!=29:raise ValueError("Unexpected locomotion policy dimensions")
        self.worker=WorkTask(self.model,self.data)
        self.walk_gain=self.model.actuator_gainprm.copy();self.walk_bias=self.model.actuator_biasprm.copy()
        self.teaching=Teaching(self,teaching_out)
        self.reset()
    def reset(self):
        self.model.actuator_gainprm[:]=self.walk_gain;self.model.actuator_biasprm[:]=self.walk_bias
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:7]=[0,STATIONS["pick_left"][1],.79,np.sqrt(.5),0,0,np.sqrt(.5)]
        self.data.qpos[self.q]=DEFAULT;self.data.ctrl[self.a]=DEFAULT
        self.last=np.zeros(29,np.float32);self.history=None;self.goal=None;self.arrived=None;self.status="Standing";self.ticks=0;self.goal_ticks=0;self.settle=0;self.path=[];self.travelled=0.;self.fallen=False;self.diagnostics=[];self.route=[];self.waypoint_ticks=0;self.stage="idle";self.active_task=None;self.requested=None;self.completed=[];self.stow_ticks=0;self.worker.reset()
        mujoco.mj_forward(self.model,self.data)
        self.teaching.pending=None;self.teaching.start=None;self.teaching.trace=[];self.teaching.batch=[];self.teaching.evaluating=False
    def select(self,task):
        if task not in STATIONS:raise ValueError("Unknown station")
        if self.fallen:raise ValueError("Robot fell. Reset before navigating.")
        if self.supported:
            self.requested=task
            if self.stage in ("docked","undock"):
                self.stage="undock";self.stow_ticks=0;self.status="Stowing arms before releasing stationary support";self.model.actuator_gainprm[:]=self.walk_gain;self.model.actuator_biasprm[:]=self.walk_bias
            else:self.plan(task)
            return
        if self.teaching.pending:raise ValueError("Review the current demonstration before changing station")
        if self.stage=="working" and self.teaching.trace:
            self.teaching.finish("Task switch requested")
            if self.teaching.pending:raise ValueError("Review current demonstration first, then select next task")
        self.teaching.batch=[];self.teaching.evaluating=False
        self.requested=task
        if self.stage in ("working","finished","stow"):
            # Never walk away with an extended hand or an intentional grasp.
            self.stage="stow";self.stow_ticks=0;self.status="Release and withdraw before moving";self.worker.begin_withdraw();self.work_gains(True)
        else:self.plan(task)
    def plan(self,task):
        self.goal=task;self.arrived=None;self.goal_ticks=0;self.waypoint_ticks=0;self.settle=0
        pos=self.data.qpos[:2];yaw=self.yaw()
        cx,cy,face=STATIONS[task]
        route=[]
        if abs(pos[0])>.16:
            # Retreat along the approach direction before rotating in the aisle.
            route.append((np.array([0.,pos[1]]),0. if pos[0]>0 else np.pi,"retreat"))
        route.append((np.array([0.,cy]),np.pi/2,"aisle"))
        route.append((np.array([0.,cy]),face,"turn"))
        route.append((dock(task),face,"dock"))
        self.route=route;self.stage="navigate";self.status="Navigating to "+TASKS[task]
    def yaw(self):
        R=self.data.xmat[self.pelvis].reshape(3,3)
        return float(np.arctan2(R[1,0],R[0,0]))
    def navigation_command(self):
        target,heading,kind=self.route[0];pos=self.data.qpos[:2]
        err=target-pos;distance=float(np.linalg.norm(err));yaw=self.yaw();turn=angle(heading-yaw)
        threshold=.11 if kind=="dock" else .15
        cmd=np.zeros(3)
        # Turn on the spot before commanding translation. No prescribed base motion.
        if kind!="turn" and abs(turn)<.38 and distance>threshold:
            v=rotation(yaw).T@(err*1.5)
            cmd[:2]=np.clip(v,[-.45,-.22],[.55,.22])
            if abs(cmd[0])<.17 and abs(v[0])>.045:cmd[0]=np.sign(v[0])*.17
        cmd[2]=np.clip(turn*1.6,-.55,.55)
        if abs(turn)>.09 and abs(cmd[2])<.32:cmd[2]=np.sign(turn)*.32
        if abs(turn)<.08:cmd[2]=0
        self.status=f"{TASKS[self.goal]} | {kind} | {distance:.2f} m | heading error {np.rad2deg(turn):.0f}°"
        return cmd
    def after_navigation(self):
        target,heading,kind=self.route[0]
        dist=float(np.linalg.norm(target-self.data.qpos[:2]))
        velocity=float(np.linalg.norm(self.data.qvel[:2]))
        aligned=abs(angle(heading-self.yaw()))<(.14 if kind=="dock" else .18)
        self.settle=self.settle+1 if (kind=="turn" or dist<(.145 if kind=="dock" else .19)) and velocity<.18 and aligned else 0
        if self.settle>=12:
            self.route.pop(0);self.settle=0;self.waypoint_ticks=0
            if not self.route:
                self.arrived=self.goal;self.goal=None;self.active_task=self.arrived
                if self.supported:
                    self.engage_support();self.stage="docked";self.status="Docked — stationary support active: "+TASKS[self.active_task]
                else:
                    self.stage="working";self.worker.start(self.active_task,STATIONS[self.active_task],point)
                    self.work_gains(True);self.teaching.arrive()
                    self.status="Working at "+TASKS[self.active_task]
        if self.waypoint_ticks>=3500 and self.goal is not None:
            self.status="Navigation timed out — station not reached";self.goal=None;self.route=[];self.stage="idle"
    def engage_support(self):
        # Anchor at measured pose, not a target or prescribed base trajectory.
        self.data.mocap_pos[self.support_mocap]=self.data.qpos[:3]
        self.data.mocap_quat[self.support_mocap]=self.data.qpos[3:7]
        self.data.eq_active[self.support_id]=1
        self.model.actuator_gainprm[:]=self.native_gain;self.model.actuator_biasprm[:]=self.native_bias
        self.data.ctrl[self.a]=self.data.qpos[self.q]
        mujoco.mj_forward(self.model,self.data)
    def work_gains(self,enabled):
        if enabled:
            for a in self.worker.a.ravel():
                self.model.actuator_gainprm[a,0]=85.;self.model.actuator_biasprm[a,1]=-85.;self.model.actuator_biasprm[a,2]=-4.
        else:
            self.model.actuator_gainprm[:]=self.walk_gain;self.model.actuator_biasprm[:]=self.walk_bias
    def take_human(self):
        if self.stage not in ("working","finished") or self.fallen:raise ValueError("Arrive at a station first")
        self.teaching.batch=[];self.teaching.evaluating=False;self.worker.take_human();self.stage="working";self.work_gains(True)
    def resume_work(self):
        if self.stage!="working" or not self.worker.manual:raise ValueError("No manual work active")
        self.worker.manual=False;self.worker.manual_rotation=None;self.worker.manual_joint=None;self.worker.manual_fingers=None;self.worker.phase_ticks=0
    def terms(self,cmd):
        R=self.data.xmat[self.pelvis].reshape(3,3)
        velocity=np.empty(6);mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,self.pelvis,velocity,1)
        return [velocity[:3]*.2,R.T@np.array([0,0,-1.]),np.asarray(cmd),self.data.qpos[self.q]-DEFAULT,self.data.qvel[self.v]*.05,self.last]
    def observation(self,cmd):
        terms=self.terms(cmd)
        if self.history is None:self.history=[deque([v.copy() for _ in range(5)],maxlen=5) for v in terms]
        else:
            for buf,v in zip(self.history,terms):buf.append(v.copy())
        return np.concatenate([v for buf in self.history for v in buf]).astype(np.float32)[None]
    def step(self):
        if self.fallen or self.stage in ("review","docked"):return
        cmd=np.zeros(3)
        if self.stage=="navigate":
            cmd=self.navigation_command();self.goal_ticks+=1;self.waypoint_ticks+=1
        self.last=self.net.run(None,{self.input:self.observation(cmd)})[0].reshape(29)
        if not np.isfinite(self.last).all():raise RuntimeError("Nonfinite walking action")
        bounds=self.model.jnt_range[self.joints]
        self.data.ctrl[self.a]=np.clip(DEFAULT+.25*self.last,bounds[:,0],bounds[:,1])
        before=None
        if self.stage=="undock":
            self.data.ctrl[self.worker.fa]=self.worker.finger_targets()
        if self.stage=="working":
            before=self.teaching.before();self.worker.command();self.teaching.action(before)
            action=np.r_[(self.data.ctrl[self.worker.a]-self.data.qpos[self.worker.q]).ravel(),self.data.ctrl[self.worker.fa].ravel()]
        elif self.stage=="stow":
            if self.stow_ticks<100:self.worker.withdraw()
            else:self.worker.command_stow(self.data.ctrl[self.a].copy(),self.a)
        elif self.stage=="finished":self.worker.hold()
        for _ in range(10):
            mujoco.mj_step(self.model,self.data)
            if self.stage=="working":self.worker.sample_contacts()
        self.ticks+=1
        position=self.data.qpos[:3].copy()
        if self.path:self.travelled+=float(np.linalg.norm(position-self.path[-1]))
        self.path.append(position)
        if self.ticks%100==0:self.diagnostics.append(dict(tick=self.ticks,stage=self.stage,command=cmd.tolist(),base=self.data.qpos[:7].tolist(),phase=self.worker.phase))
        R=self.data.xmat[self.pelvis].reshape(3,3)
        if self.data.qpos[2]<.48 or R[2,2]<.5:
            self.fallen=True;self.status="Fall detected — physical execution failed"
            if before is not None:
                self.worker.failure="fall";self.teaching.after(before,action);self.teaching.finish("Fall detected")
            return
        if self.stage=="navigate":self.after_navigation()
        elif self.stage=="working":
            self.worker.update();self.teaching.after(before,action)
            self.status=f"{TASKS[self.active_task]} | {self.worker.phase} | {self.worker.message}"
            if self.worker.done or self.worker.failure:
                self.completed.append(self.worker.report());self.stage="finished";self.worker.freeze()
                self.teaching.finish()
                self.status=("Completed: " if self.worker.done else "Needs help: ")+TASKS[self.active_task]+" | "+self.worker.message
                if self.stage!="review":self.teaching.next()
        elif self.stage=="undock":
            self.stow_ticks+=1
            if self.stow_ticks>=120:
                self.data.eq_active[self.support_id]=0;self.plan(self.requested)
        elif self.stage=="stow":
            self.stow_ticks+=1
            if self.stow_ticks>=200:
                self.work_gains(False);self.plan(self.requested)
    def report(self):
        return dict(status=self.status,arrived=self.arrived,fallen=self.fallen,stage=self.stage,yaw=self.yaw(),task=self.active_task,work=self.worker.report(),completed=self.completed,steps=self.ticks,position=self.data.qpos[:3].tolist(),
            travelled_m=self.travelled,diagnostics=self.diagnostics)
