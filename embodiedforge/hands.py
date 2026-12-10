"""Articulated Unitree G1 three-finger manipulation.

All grasps use native hand collision geometry and position-actuated finger joints.
No adhesion actuators, welds, object pose assignment after reset, or attachment logic.
The geometric task supervisor is privileged; this is simulation mechanics research.
"""
import numpy as np
import mujoco
import xml.etree.ElementTree as ET
from .g1 import G1Env,MODEL,SIDES,MAX_DELTA
from .manipulation import ContactEnv,TASKS,scene as old_scene
from .policies import classical

HAND_MODEL=MODEL.with_name("g1_with_hands.xml")
FINGERS=("thumb_0","thumb_1","thumb_2","middle_0","middle_1","index_0","index_1")
# Mirrored hand flexion. Commands are joint positions, not object attachment.
OPEN=np.array([0.,.22,.05,-.08,-.08,-.08,-.08])
CLOSED=np.array([0.,.90,.75,-1.10,-.95,-1.10,-.95])
HALF=.047
def scene(root,world,table):
    old_scene(root,world,table)
    for side in SIDES:
        wrist=root.find(f".//body[@name='{side}_wrist_yaw_link']")
        wrist.remove(wrist.find(f"body[@name='{side}_pad']"))
        root.find("actuator").remove(root.find(f"./actuator/adhesion[@name='{side}_grip']"))
        wrist.find(f"site[@name='{side}_tip']").set("pos",f".145 {-.047 if side=='left' else .047} 0")
        for name in FINGERS:
            body=wrist.find(f".//body[@name='{side}_hand_{name}_link']")
            for g in body.findall("geom"):
                if g.get("class")=="collision":
                    g.set("friction","1.2 .015 .001")
                    g.set("condim","4")
            # Keep original actuator effort range; lower finger stiffness for compliant closure.
            a=root.find(f"./actuator/position[@name='{side}_hand_{name}_joint']")
            a.set("kp","35");a.set("dampratio","1")
    for n in ("orange","blue"):
        g=world.find(f"./body[@name='{n}']/geom")
        g.set("type","cylinder");g.set("size",f".020 {HALF}")
        g.set("friction","1.0 .01 .001")
    # A rigid tray with two upright grasp handles attached to its own body.
    tray=world.find("./body[@name='tray']")
    for i,y in enumerate((.085,-.085)):
        ET.SubElement(tray,"geom",name=f"tray_handle_{i}",type="cylinder",pos=f"0 {y} .060",
                      size=".018 .042",mass=".025",rgba=".85 .75 .28 1",friction="1.0 .01 .001",condim="4")
    drawer=world.find("./body[@name='drawer_base']/body[@name='drawer']")
    handle=drawer.find("geom[@name='drawer_handle']")
    handle.set("type","cylinder");handle.set("pos","-.065 0 .040");handle.set("size",".017 .038")
    handle.set("friction","1.0 .01 .001");handle.set("condim","4")

class HandEnv(ContactEnv):
    def __init__(self,path=HAND_MODEL,size=192,render=True):
        G1Env.__init__(self,path,size,scene_builder=scene,render=render)
        self.hand_joint_ids=np.array([[self.model.joint(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.hand_q=self.model.jnt_qposadr[self.hand_joint_ids]
        self.hand_v=self.model.jnt_dofadr[self.hand_joint_ids]
        self.hand_a=np.array([[self.model.actuator(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.hand_geom=[]
        for side in SIDES:
            groups={}
            for kind in ("thumb","middle","index"):
                bodies={self.model.body(f"{side}_hand_{n}_link").id for n in FINGERS if n.startswith(kind)}
                groups[kind]={g for g in self.robot_geoms if int(self.model.geom_bodyid[g]) in bodies and self.model.geom_contype[g]}
            self.hand_geom.append(groups)
        self.free={n:int(self.model.jnt_qposadr[self.model.joint(n+"_joint").id]) for n in ("orange","blue","tray","science_block")}
        self.free_v={n:int(self.model.jnt_dofadr[self.model.joint(n+"_joint").id]) for n in self.free}
        self.button_id=int(self.model.jnt_qposadr[self.model.joint("button_joint").id])
        self.drawer_id=int(self.model.jnt_qposadr[self.model.joint("drawer_joint").id])
        self.dest_ids=[int(self.model.body(s+"_destination").mocapid[0]) for s in SIDES]
        self.phase="idle";self.task="pick_left";self.step_count=0;self.done=False;self.failure=""
        self._spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self._state=np.empty(mujoco.mj_stateSize(self.model,self._spec))
        self._copy=mujoco.MjData(self.model)
        self.manual_grip=None;self.manual_fingers=None;self.profile={"clearance":.23,"approach":.075,"scale":1.,"name":"standard"}
        self.grasp_streak=0;self.secure_seen=np.zeros(2,bool);self.hold_steps=0;self.release_steps=0
        self.closure=np.zeros(2)
        self._domain_friction=self.model.geom_friction.copy();self._domain_mass=self.model.body_mass.copy();self._domain_inertia=self.model.body_inertia.copy()

    def finger_targets(self,grip):
        grip=np.clip(np.asarray(grip,float),0.,1.)
        a=OPEN+(CLOSED-OPEN)*grip[:,None]
        a[1,1:]*=-1
        ranges=self.model.jnt_range[self.hand_joint_ids]
        return np.clip(a,ranges[:,:,0],ranges[:,:,1])

    def reset_task(self,task="pick_left",height=.8,seed=0,domain=None):
        domain=domain or {};xy=np.asarray(domain.get("xy",(0.,0.)),float);friction=float(domain.get("friction",1.));payload=float(domain.get("payload",1.))
        if xy.shape!=(2,) or not np.isfinite(xy).all() or np.max(np.abs(xy))>.05 or not .25<=friction<=2 or not .5<=payload<=2:raise ValueError("Invalid domain parameters")
        # All perturbations applied before the first recorded action, restored every reset.
        self.model.geom_friction[:]=self._domain_friction
        contact_geoms=set().union(*(g for hand in self.hand_geom for g in hand.values()))
        for name in ("orange_geom","blue_geom","tray_handle_0","tray_handle_1","drawer_handle","button_geom"):
            contact_geoms.add(self.model.geom(name).id)
        self.model.geom_friction[list(contact_geoms),0]*=friction
        target_mass=self._domain_mass.copy();target_inertia=self._domain_inertia.copy()
        for name in ("orange","blue","tray"):
            bid=self.model.body(name).id;target_mass[bid]*=payload;target_inertia[bid]*=payload
        if not np.array_equal(self.model.body_mass,target_mass):
            self.model.body_mass[:]=target_mass;self.model.body_inertia[:]=target_inertia;mujoco.mj_setConst(self.model,self.data)
        # Explicit reset is the only place free-body poses are assigned.
        self.manual_grip=None;self.manual_fingers=None;self.closure=np.zeros(2);self.grasp_streak=0
        self.secure_seen=np.zeros(2,bool);self.hold_steps=0;self.release_steps=0
        # Parent reset calls observe, which uses the hand-specific goals.
        super().reset_task(task,height,seed)
        self.data.qpos[self.hand_q]=self.finger_targets([0,0])
        self.data.ctrl[self.hand_a]=self.finger_targets([0,0])
        self.data.qvel[self.hand_v]=0
        rng=np.random.default_rng(seed);dx,dy=rng.uniform(-.004,.004,2)+xy
        if task in ("button","drawer"):
            bid=self.model.body(task+"_base").id;self.model.body_pos[bid,:2]+=xy
        for i,n in self.objects.items():
            if n in ("orange","blue") and task not in ("button","drawer"):
                self.spawn(n,[.405+dx,(.16 if i==0 else -.16)+dy,height+HALF+.002])
        if task=="tray":self.spawn("tray",[.405+dx,dy,height+.020])
        self.phase="clearance";self.phase_steps=0
        mujoco.mj_forward(self.model,self.data)
        for _ in range(25):mujoco.mj_step(self.model,self.data)
        self.park=self.data.site_xpos[self.sites].copy()
        self.start={n:self.position(n) for n in set(self.objects.values())}
        self.obs=self.observe();return self.obs

    def object_geoms(self,i):
        if self.task=="button":return {self.model.geom("button_geom").id}
        if self.task=="drawer":return {self.model.geom("drawer_handle").id}
        n=self.objects[i]
        return {self.model.geom(f"tray_handle_{i}" if n=="tray" else n+"_geom").id}

    def finger_contacts(self,d=None):
        d=self.data if d is None else d
        # Each column reports normal force from thumb, middle and index respectively.
        force=np.zeros((2,3));normals=[[[] for _ in range(3)] for _ in range(2)]
        for k,c in enumerate(d.contact[:d.ncon]):
            for i in self.active:
                object_geoms=self.object_geoms(i)
                for j,kind in enumerate(("thumb","middle","index")):
                    hand=self.hand_geom[i][kind]
                    g1,g2=int(c.geom1),int(c.geom2)
                    if not ((g1 in hand and g2 in object_geoms) or (g2 in hand and g1 in object_geoms)):continue
                    f=np.zeros(6);mujoco.mj_contactForce(self.model,d,k,f)
                    if f[0]<=.04:continue
                    force[i,j]+=f[0]
                    normals[i][j].append(np.asarray(c.frame[:3]).copy()*(1 if g1 in hand else -1))
        secure=np.zeros(2,bool)
        for i in self.active:
            secure[i]=any(np.dot(a,b)<-.25 for a in normals[i][0] for b in normals[i][1]+normals[i][2])
        return force,secure

    def contacts(self,data=None):
        f,secure=self.finger_contacts(data)
        return ((f.sum(1)>.04) if self.task=="button" else secure),f.sum(1)

    def centre(self,i):
        if self.task=="button":return self.position("plunger")
        if self.task=="drawer":return self.data.geom_xpos[self.model.geom("drawer_handle").id].copy()
        n=self.objects[i]
        if n=="tray":return self.data.geom_xpos[self.model.geom(f"tray_handle_{i}").id].copy()
        return self.position(n)

    def desired(self):
        t=self.park.copy() if self.park is not None else self.tip_positions()
        g=np.zeros(2);p=self.profile
        for i in self.active:
            centre=self.centre(i)
            if self.phase=="clearance":
                t[i]=[.18,.18 if i==0 else -.18,self.height+p["clearance"]]
            elif self.task=="button":
                t[i]=centre+[0,0,.075 if self.phase=="approach" else .005]
                g[i]=1.
            elif self.phase=="approach":
                t[i]=centre+[-p["approach"],0,.035]
            elif self.phase=="engage":
                t[i]=centre
            elif self.phase=="close":
                t[i]=centre;g[i]=1.
            elif self.phase=="lift":
                t[i]=self.pick_centres[i]+[0,0,.085];g[i]=1.
            elif self.phase=="pull":
                t[i]=self.pick_centres[i]+[-.065,0,0];g[i]=1.
            elif self.phase in ("carry","lower"):
                g[i]=1.
                # Use object feedback so small in-hand offsets are not mistaken for placement.
                if self.task=="tray":
                    xy=self.goals.mean(0)+[0,.085 if i==0 else -.085];z=self.height+.078
                else:xy=self.goals[i];z=self.height+HALF
                target=np.array([*xy,z+(.085 if self.phase=="carry" else .003)])
                t[i]=self.tip_positions()[i]+np.clip(target-centre,-.12,.12)
            elif self.phase=="release":
                t[i]=self.release_targets[i];g[i]=0.
            else:
                t[i]=self.release_targets[i]+[-.07,0,.05];g[i]=0.
        if self.manual_grip is not None:g=self.manual_grip.copy()
        return t,g

    def observe(self):
        o=super().observe()
        f,secure=self.finger_contacts()
        o.update(finger_q=self.data.qpos[self.hand_q].copy(),finger_dq=self.data.qvel[self.hand_v].copy(),
                 finger_force=f,secure_grasp=secure)
        return o

    def pose_action(self,o):
        if self.phase=="clearance" and o.get("orientation") is None:return classical(self,o)*self.profile["scale"]
        J=self.jacobian();err=(o["targets"]-o["tips"]).ravel()
        blocks=[J];errors=[err]
        for i in o.get("orientation_arms",self.active):
            sid=self.sites[i]
            rot=self.tip_rotations()[i]
            # Approach horizontally with vertical finger spacing.
            want=np.array([[1,0,0],[0,1,0],[0,0,1]],float)
            if self.task=="button":want=np.array([[0,0,1],[0,1,0],[-1,0,0]],float)
            if o.get("orientation") is not None:want=o["orientation"][i]
            jr=np.zeros((3,self.model.nv));mujoco.mj_jacSite(self.model,self.data,None,jr,sid)
            for k in (0,2):
                axis=rot[:,k]
                blocks.append(.12*np.cross(self.rotation_jacobian(jr).T,axis).T)
                errors.append(.12*(want[:,k]-axis))
        A=np.vstack(blocks);e=np.concatenate(errors)
        a=A.T@np.linalg.solve(A@A.T+.035**2*np.eye(len(e)),.50*e)
        return a*min(1.,.045/max(np.max(np.abs(a)),1e-9))*self.profile["scale"]

    def command(self,d,a,grip):
        limits=self.model.jnt_range[self.joints]
        d.ctrl[self.aids]=np.clip(d.qpos[self.qids]+np.clip(a,-MAX_DELTA,MAX_DELTA),limits[:,0],limits[:,1])
        # Actual motor targets; contact is a consequence of closing fingers.
        d.ctrl[self.hand_a]=self.finger_targets(grip) if self.manual_fingers is None else self.manual_fingers

    def predict_candidate(self,a,o,horizon):
        mujoco.mj_getState(self.model,self.data,self._state,self._spec)
        d=self._copy;mujoco.mj_setState(self.model,d,self._state,self._spec);mujoco.mj_forward(self.model,d)
        self.command(d,a,o["grip"]);hit=False;score=0.;table_links=set()
        for i in range(horizon):
            if i:d.ctrl[self.aids]=d.qpos[self.qids]
            for _ in range(self.substeps):
                mujoco.mj_step(self.model,d)
                contact=self.table_contact(d);hit|=contact
                if contact and not table_links:
                    for c in d.contact[:d.ncon]:
                        g1,g2=int(c.geom1),int(c.geom2)
                        if g1==self.table_geom and g2 in self.robot_geoms:g=g2
                        elif g2==self.table_geom and g1 in self.robot_geoms:g=g1
                        else:continue
                        table_links.add(self.model.body(int(self.model.geom_bodyid[g])).name)
            e=o["targets"]-self.tip_positions(d)
            score+=float(np.sum(e*e))/horizon
            if self.phase!="clearance":
                for j in self.active:
                    rot=self.tip_rotations(d)[j]
                    want=np.eye(3) if self.task!="button" else np.array([[0,0,1],[0,1,0],[-1,0,0]])
                    score+=.012*float(np.sum((rot[:,[0,2]]-want[:,[0,2]])**2))/horizon
        return dict(score=score+.001*float(np.sum(a*a)),contact=bool(hit),predicted_error_m=float(np.max(np.linalg.norm(e,axis=1))),table_links=sorted(table_links))

    def step_task(self,action,allow_table_contact=False):
        a=np.asarray(action,float)
        if a.shape!=(14,) or not np.isfinite(a).all():raise ValueError("Invalid action")
        _,g=self.desired();self.grip=g.copy()
        # Predictor and executor use the same finger motor targets.
        self.command(self.data,a,g)
        hit=False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data);hit|=self.table_contact(self.data)
        self.step_count+=1;self.phase_steps+=1
        o=self.observe()
        secure=o["secure_grasp"];self.secure_seen|=secure;self.contact_seen|=o["contact"]
        good=all(secure[i] for i in self.active)
        self.grasp_streak=self.grasp_streak+1 if good else 0
        close=all(np.linalg.norm(o["tips"][i]-o["targets"][i])<(.018 if self.phase in ("engage","close") else .028) for i in self.active)
        if hit and allow_table_contact:
            # During human teaching allow physical retreat, not phase advancement through collision.
            self.grasp_streak=0;self.hold_steps=0;self.release_steps=0;self.done=False
            if self.task not in ("button","drawer") and any(self.position(n)[2]<self.height-.03 for n in self.objects.values()):self.failure="Object dropped off table"
            if not np.isfinite(self.data.qpos).all():raise RuntimeError("Nonfinite physics state")
            self.obs=o;return o,True
        if hit:self.failure="Robot-table contact"
        if self.phase=="clearance" and close:self.transition("approach")
        elif self.task=="button":
            self.max_press=max(self.max_press,float(self.data.qpos[self.button_id]))
            if self.phase=="approach" and close:self.transition("press")
            elif self.phase=="press" and self.max_press>=.016 and self.contact_seen[0]:self.done=True
        elif self.phase=="approach" and close:self.transition("engage")
        elif self.phase=="engage" and close:self.transition("close")
        elif self.phase=="close" and self.grasp_streak>=4:
            self.pick_centres=np.array([self.centre(i) if i in self.active else self.park[i] for i in range(2)])
            self.transition("pull" if self.task=="drawer" else "lift")
        elif self.task=="drawer":
            self.max_drawer=max(self.max_drawer,float(self.data.qpos[self.drawer_id]))
            if self.phase=="pull" and self.max_drawer>=.055 and good:
                self.release_targets=o["tips"].copy();self.transition("release")
            elif self.phase=="release" and self.phase_steps>=12:
                self.transition("retreat")
            elif self.phase=="retreat" and self.phase_steps>=10:
                self.done=bool(float(self.data.qpos[self.drawer_id])>=.05 and not o["contact"][0])
        elif self.phase in ("lift","carry","lower","release","retreat"):
            for i,n in self.objects.items():
                if secure[i] and self.position(n)[2]-self.start[n][2]>.045:self.lifted[i]=True
            if self.task=="tray" and good and self.position("tray")[2]-self.start["tray"][2]>.045:self.dual_lift=True
            if self.phase=="lift":
                self.hold_steps=self.hold_steps+1 if good and all(self.lifted[i] for i in self.active) else 0
                if self.hold_steps>=8:self.transition("carry")
            elif self.phase=="carry" and close and good:self.transition("lower")
            elif self.phase=="lower" and close and good:
                self.release_targets=o["tips"].copy();self.transition("release")
            elif self.phase=="release" and self.phase_steps>=12:self.transition("retreat")
            elif self.phase=="retreat":
                placed=True
                for i,n in self.objects.items():
                    p=self.position(n);goal=self.goals.mean(0) if n=="tray" else self.goals[i]
                    h=.018 if n=="tray" else HALF
                    placed &= bool(self.lifted[i] and np.linalg.norm(p[:2]-goal)<.045 and abs(p[2]-self.height-h)<.025
                        and np.linalg.norm(self.data.qvel[self.free_v[n]:self.free_v[n]+3])<.05)
                clear=not any(o["finger_force"][i].sum()>.04 for i in self.active)
                self.release_steps=self.release_steps+1 if placed and clear else 0
                self.done=bool(self.release_steps>=8 and (self.task!="tray" or self.dual_lift))
            if any(self.position(n)[2]<self.height-.03 for n in self.objects.values()):self.failure="Object dropped off table"
        if self.failure:self.done=False
        if not np.isfinite(self.data.qpos).all():raise RuntimeError("Nonfinite physics state")
        self.obs=self.observe() if self.phase_steps==0 else o
        return self.obs,hit

    def metrics(self):
        r=super().metrics()
        r.update(finger_contact_seen=self.contact_seen.tolist(),grasp_type="articulated friction contact",opposing_contact=self.secure_seen.tolist(),
                 sustained_lift_steps=self.hold_steps,settled_release_steps=self.release_steps,
                 finger_force_n=self.obs["finger_force"].tolist(),finger_q_rad=self.obs["finger_q"].tolist())
        return r
