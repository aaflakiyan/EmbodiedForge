"""Floating-base G1 station navigation, using the published Unitree RL Lab policy.

Navigation is actual MuJoCo physics. Separate fixed-pelvis manipulation lab
is opened by the UI only on user request; this is NOT integrated loco-manipulation.
"""
from pathlib import Path
from collections import deque
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .hands import HAND_MODEL
from .manipulation import TASKS
from .g1 import JOINTS

ASSETS=Path(__file__).resolve().parents[1]/"vendor"/"g1-walk"
NAMES=tuple(s+"_"+j+"_joint" for s in ("left","right") for j in ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll"))+("waist_yaw_joint","waist_roll_joint","waist_pitch_joint")+tuple(s+"_"+j+"_joint" for s in ("left","right") for j in JOINTS)
MAP=np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])
DEFAULT=np.array([-.1,-.1,0,0,0,0,0,0,0,.3,.3,.3,.3,-.2,-.2,.25,-.25,0,0,0,0,.97,.97,.15,-.15,0,0,0,0])
KP=np.array([100,100,100,150,40,40]*2+[200]*3+[40]*14)
KD=np.array([2,2,2,4,2,2]*2+[5]*3+[10]*14)
STATIONS={k:float((i-2.5)*1.45) for i,k in enumerate(TASKS)}
COLORS=(".92 .37 .12 1",".12 .49 .86 1",".55 .28 .75 1",".88 .72 .20 1",".80 .13 .18 1",".14 .65 .52 1")
TABLE_X=.94
HEIGHT=.80

def add_geom(parent,name,typ,size,pos,rgba,**kw):
    return ET.SubElement(parent,"geom",name=name,type=typ,size=size,pos=pos,rgba=rgba,**kw)
def workshop_model():
    root=ET.parse(HAND_MODEL).getroot()
    root.find("compiler").set("meshdir",str(HAND_MODEL.parent/"assets"))
    root.find("option").set("timestep",".002")
    root.remove(root.find("keyframe"))
    world=root.find("worldbody")
    ET.SubElement(world,"light",pos="0 0 5",diffuse=".85 .85 .85",ambient=".55 .55 .55")
    ET.SubElement(world,"light",pos="2 -4 3",diffuse=".4 .4 .45")
    add_geom(world,"floor","plane","7 7 .1","0 0 0",".20 .24 .29 1",friction="1 .01 .001")
    for i,(task,y) in enumerate(STATIONS.items()):
        table=ET.SubElement(world,"body",name="station_"+task,pos=f"{TABLE_X} {y} 0")
        col=COLORS[i]
        add_geom(table,"top_"+task,"box",".27 .49 .035",f"0 0 {HEIGHT-.035}",".47 .39 .30 1",friction="1 .01 .001")
        for j,(x,dy) in enumerate(((-.22,-.43),(-.22,.43),(.22,-.43),(.22,.43))):
            add_geom(table,f"leg_{task}_{j}","box",".035 .035 .37",f"{x} {dy} .37",".14 .18 .22 1")
        add_geom(table,"trim_"+task,"box",".015 .49 .045",f"-.28 0 {HEIGHT-.045}",col)
        # Raised coloured station header and floor target, both visible and labelled in the UI.
        add_geom(table,"header_"+task,"box",".03 .34 .10"," .25 0 1.04",col,contype="0",conaffinity="0")
        add_geom(world,"parking_"+task,"box",".25 .27 .002",f"0 {y} .002",col,contype="0",conaffinity="0")
        def obj(n,x,dy,typ,size,rgba,mass):
            body=ET.SubElement(world,"body",name=task+"_"+n,pos=f"{TABLE_X+x} {y+dy} {HEIGHT+(.019 if typ=='box' else .048)}")
            ET.SubElement(body,"freejoint",name=task+"_"+n+"_free")
            add_geom(body,task+"_"+n+"_geom",typ,size,"0 0 0",rgba,mass=str(mass),friction="1 .01 .001")
        if task in ("pick_left","pick_right","dual_pick"):
            if task!="pick_right":obj("orange",-.12,.13,"cylinder",".020 .047","1 .30 .04 1",.065)
            if task!="pick_left":obj("blue",-.12,-.13,"cylinder",".020 .047",".08 .34 1 1",.065)
            for j,dy in enumerate((.29,-.29) if task=="dual_pick" else (.29,) if task=="pick_left" else (-.29,)):
                add_geom(table,f"goal_{task}_{j}","cylinder",".055 .002",f"-.08 {dy} {HEIGHT+.002}",".1 .9 .30 .8",contype="0",conaffinity="0")
        elif task=="tray":
            body=ET.SubElement(world,"body",name="tray_prop",pos=f"{TABLE_X-.10} {y} {HEIGHT+.019}")
            ET.SubElement(body,"freejoint");add_geom(body,"tray_surface","box",".055 .17 .018","0 0 0",".8 .65 .12 1",mass=".14")
            for j,dy in enumerate((-.12,.12)):add_geom(body,f"tray_handle_{j}","cylinder",".018 .042",f"0 {dy} .060",".88 .78 .28 1",mass=".025")
        elif task=="button":
            add_geom(table,"button_base","box",".075 .075 .018",f"-.10 0 {HEIGHT+.018}",".20 .25 .30 1")
            b=ET.SubElement(table,"body",name="button_plunger",pos=f"-.10 0 {HEIGHT+.075}")
            ET.SubElement(b,"joint",type="slide",axis="0 0 -1",range="0 .025",stiffness="140",damping="3",name="workshop_button_joint")
            add_geom(b,"button_cap","cylinder",".042 .014","0 0 0",".9 .05 .12 1",mass=".04")
        else:
            add_geom(table,"drawer_base","box",".11 .12 .022",f"-.04 0 {HEIGHT+.022}",".24 .28 .32 1")
            b=ET.SubElement(table,"body",name="drawer_prop",pos=f"-.04 0 {HEIGHT+.075}")
            ET.SubElement(b,"joint",type="slide",axis="-1 0 0",range="0 .085",damping="2",frictionloss=".35",name="workshop_drawer_joint")
            add_geom(b,"drawer_case","box",".10 .10 .035","0 0 0",".43 .49 .58 1",mass=".14")
            add_geom(b,"drawer_handle","cylinder",".017 .038","-.13 0 .02",".9 .63 .15 1",mass=".025")
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding="unicode"))

class Workshop:
    def __init__(self,policy_path=None):
        import onnxruntime as ort
        path=Path(policy_path or ASSETS/"policy.onnx")
        if not path.is_file():raise FileNotFoundError("Run python scripts/fetch_walk_policy.py first")
        self.model=workshop_model();self.data=mujoco.MjData(self.model)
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
        self.reset()
    def reset(self):
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:7]=[0,STATIONS["pick_left"],.79,np.sqrt(.5),0,0,np.sqrt(.5)]
        self.data.qpos[self.q]=DEFAULT;self.data.ctrl[self.a]=DEFAULT
        self.last=np.zeros(29,np.float32);self.history=None;self.goal=None;self.arrived=None;self.status="Standing";self.ticks=0;self.goal_ticks=0;self.settle=0;self.path=[];self.fallen=False;self.diagnostics=[]
        mujoco.mj_forward(self.model,self.data)
    def select(self,task):
        if task not in STATIONS:raise ValueError("Unknown station")
        if self.fallen:raise ValueError("Robot fell. Reset before navigating.")
        self.goal=task;self.arrived=None;self.goal_ticks=0;self.settle=0;self.status="Navigating to "+TASKS[task]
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
        if self.fallen:return
        R=self.data.xmat[self.pelvis].reshape(3,3);yaw=float(np.arctan2(R[1,0],R[0,0]))
        pos=self.data.qpos[:2].copy();cmd=np.zeros(3)
        distance=None
        if self.goal is not None:
            target=np.array([0.,STATIONS[self.goal]])
            err=target-pos;distance=float(np.linalg.norm(err))
            # Face along the aisle and use the forward/backward gait rather than pure sidestepping.
            vel=np.clip(1.0*err,[-.20,-.45],[.20,.55])
            if distance<.16:vel[:]=0
            cmd[:2]=(np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])@vel)
            cmd[:2]=np.clip(cmd[:2],[-.5,-.30],[.7,.30])
            yaw_error=np.arctan2(np.sin(np.pi/2-yaw),np.cos(np.pi/2-yaw))
            cmd[2]=np.clip(.8*yaw_error,-.2,.2)
            self.goal_ticks+=1
        self.last=self.net.run(None,{self.input:self.observation(cmd)})[0].reshape(29)
        if not np.isfinite(self.last).all():raise RuntimeError("Nonfinite walking action")
        bounds=self.model.jnt_range[self.joints]
        self.data.ctrl[self.a]=np.clip(DEFAULT+.25*self.last,bounds[:,0],bounds[:,1])
        for _ in range(10):mujoco.mj_step(self.model,self.data)
        self.ticks+=1;self.path.append(self.data.qpos[:3].copy())
        if self.ticks%50==0:self.diagnostics.append(dict(tick=self.ticks,command=cmd.tolist(),action_norm=float(np.linalg.norm(self.last)),leg_q=self.data.qpos[self.q].tolist(),base=self.data.qpos[:7].tolist()))
        R=self.data.xmat[self.pelvis].reshape(3,3)
        if self.data.qpos[2]<.48 or R[2,2]<.5:
            self.fallen=True;self.status="Fall detected — locomotion failed";return
        if self.goal is not None:
            target=np.array([0.,STATIONS[self.goal]])
            dist=float(np.linalg.norm(target-self.data.qpos[:2]))
            velocity=float(np.linalg.norm(self.data.qvel[:2]))
            self.settle=self.settle+1 if dist<.20 and velocity<.18 else 0
            if self.settle>=15:
                self.arrived=self.goal;self.goal=None;self.status="Arrived at "+TASKS[self.arrived]
            elif self.goal_ticks>=2500:
                self.status="Navigation budget exhausted — station not reached";self.goal=None
    def report(self):
        return dict(status=self.status,arrived=self.arrived,fallen=self.fallen,steps=self.ticks,position=self.data.qpos[:3].tolist(),
            travelled_m=float(np.linalg.norm(np.diff(np.asarray(self.path),axis=0),axis=1).sum()) if len(self.path)>1 else 0.,diagnostics=self.diagnostics)
