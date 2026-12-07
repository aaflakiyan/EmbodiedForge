"""Actual hand/finger work in the SAME floating-base data as locomotion.
No free-body assignments, attachments or task success from commanded positions.
"""
import numpy as np
import mujoco
from .g1 import JOINTS,SIDES
from .hands import OPEN,CLOSED,FINGERS

class WorkTask:
    def __init__(self,model,data):
        self.m=model;self.d=data
        self.j=np.array([[model.joint(f"{s}_{n}_joint").id for n in JOINTS] for s in SIDES])
        self.q=model.jnt_qposadr[self.j];self.v=model.jnt_dofadr[self.j]
        self.a=np.array([[model.actuator(f"{s}_{n}_joint").id for n in JOINTS] for s in SIDES])
        self.fj=np.array([[model.joint(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.fa=np.array([[model.actuator(f"{s}_hand_{n}_joint").id for n in FINGERS] for s in SIDES])
        self.sites=np.array([model.site(s+"_work_tip").id for s in SIDES]);self.press=model.site("left_press_tip").id
        self.groups=[]
        for s in SIDES:
            hand=[]
            for kind in ("thumb","middle","index"):
                bodies={model.body(f"{s}_hand_{n}_link").id for n in FINGERS if n.startswith(kind)}
                hand.append({g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies and model.geom_contype[g]})
            self.groups.append(hand)
        pelvis=model.body("pelvis").id;robot={pelvis}
        for b in range(1,model.nbody):
            if model.body_parentid[b] in robot:robot.add(b)
        self.robot={g for g in range(model.ngeom) if model.geom_bodyid[g] in robot and model.geom_contype[g]}
        self.tables={model.geom("top_"+k).id for k in ("pick_left","pick_right","dual_pick","tray","button","drawer")}
        self.reset()
    def reset(self):
        self.task=None;self.phase="idle";self.ticks=0;self.phase_ticks=0;self.done=False;self.failure=None;self.message="";self.secure=np.zeros(2,bool);self.force=np.zeros((2,3));self.streak=0;self.contacts=0;self.max_mechanism=0.;self.lift_height=0.;self.events=[];self.manual=False;self.manual_rotation=None;self.manual_joint=None;self.manual_fingers=None;self.selected_arm=0;self.mode="direct";self.grip=np.zeros(2);self.variant=0
    def start(self,task,station,point):
        self.reset();self.task=task;self.station=station;self.point=point;self.phase="approach"
        self.active=(0,1) if task in ("dual_pick","tray") else (1,) if task=="pick_right" else (0,)
        self.body={i:"tray_prop" if task=="tray" else "button_plunger" if task=="button" else "drawer_prop" if task=="drawer" else task+("_orange" if i==0 else "_blue") for i in self.active}
        self.geom={i:self.m.geom("tray_handle_"+str(i) if task=="tray" else "button_cap" if task=="button" else "drawer_handle" if task=="drawer" else self.body[i]+"_geom").id for i in self.active}
        yaw=station[2];self.R=np.array([[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1.]])
        self.initial={i:self.d.xpos[self.m.body(self.body[i]).id].copy() for i in self.active}
        self.start_centres={i:self.centre(i) for i in self.active}
        self.goals={i:np.r_[point(task,.02 if task=="tray" else -.16, (.085 if i==0 else -.085) if task=="tray" else (.28 if i==0 else -.28)),.80+(.078 if task=="tray" else .047)] for i in self.active}
        self.target=self.d.site_xpos[self.sites].copy();self.arm_targets=self.d.qpos[self.q].copy();self.grip=np.zeros(2)
        self.message="Raise hands above work surface";self.phase="clearance"
    def centre(self,i):
        return self.d.geom_xpos[self.geom[i]].copy()
    def change(self,p):
        self.events.append(dict(step=self.ticks,phase=self.phase,next=p));self.phase=p;self.phase_ticks=0;self.streak=0
    def finger_targets(self):
        a=OPEN+(CLOSED-OPEN)*self.grip[:,None];a[1,1:]*=-1
        r=self.m.jnt_range[self.fj];return np.clip(a,r[:,:,0],r[:,:,1])
    def stow(self):
        self.manual=False;self.grip=np.zeros(2)
    def freeze(self):
        self.hold_arm=self.d.qpos[self.q].copy();self.hold_fingers=self.d.ctrl[self.fa].copy()
    def hold(self):
        self.d.ctrl[self.a]=self.hold_arm;self.d.ctrl[self.fa]=self.hold_fingers
    def begin_withdraw(self):
        self.stow();self.manual_fingers=None;self.withdraw_target=self.d.site_xpos[self.sites].copy()
        for i in self.active:self.withdraw_target[i]+=self.R@np.array([-.12,0,.15])
    def withdraw(self):
        for i in self.active:self.ik(i,self.sites[i],self.withdraw_target[i],None)
        self.d.ctrl[self.fa]=self.finger_targets()
    def command_stow(self,policy_targets,policy_act):
        self.stow()
        self.d.ctrl[self.fa]=self.finger_targets()
        # Gradually return to policy's arm commands, without rewriting joint state.
        want=self.d.ctrl[self.a].copy()
        self.d.ctrl[self.a]=self.d.qpos[self.q]+np.clip(want-self.d.qpos[self.q],-.06,.06)
    def command(self):
        self.force[:]=0;self.secure[:]=False;self.table_hit=False;self.button_hit=False
        for i in self.active:
            centre=self.centre(i);sid=self.press if self.task=="button" else self.sites[i]
            if self.manual:
                target=self.target[i];want=None if self.manual_rotation is None else self.manual_rotation[i]
            elif self.phase=="clearance":
                target=centre+self.R@np.array([-.16,0,.19+.02*(self.variant%3)]);want=None;self.grip[i]=0.
            elif self.task=="button":
                target=centre+[0,0,.09 if self.phase=="approach" else -.005]
                want=self.R@np.array([[0,0,1],[0,1,0],[-1,0,0]])
                self.grip[i]=0.
            elif self.phase=="approach":
                target=centre+self.R@np.array([-.10,0,.065+.015*(self.variant%3)]);want=self.R;self.grip[i]=0.
            elif self.phase=="engage":
                target=centre;want=self.R;self.grip[i]=0.
            elif self.phase=="close":
                target=centre;want=self.R;self.grip[i]=1.
            elif self.phase=="lift":
                target=self.start_centres[i]+[0,0,.085];want=self.R;self.grip[i]=1.
            elif self.phase=="pull":
                target=self.start_centres[i]+self.R@np.array([-.07,0,0]);want=self.R;self.grip[i]=1.
            elif self.phase in ("carry","lower"):
                target=self.d.site_xpos[sid]+np.clip(self.goals[i]+[0,0,.075 if self.phase=="carry" else .003]-centre,-.10,.10);want=self.R;self.grip[i]=1.
            elif self.phase=="release":
                target=self.target[i];want=self.R;self.grip[i]=0.
            else:
                target=self.target[i]+self.R@np.array([-.08,0,.07]);want=self.R;self.grip[i]=0.
            if not self.manual and self.phase not in ("release","retreat"):self.target[i]=target
            if self.manual and self.manual_joint is not None and i==self.selected_arm:
                self.d.ctrl[self.a[i]]=self.manual_joint
            else:self.ik(i,sid,target,want)
        self.d.ctrl[self.fa]=self.finger_targets() if self.manual_fingers is None else self.manual_fingers
    def ik(self,i,sid,target,want):
            jac=np.zeros((3,self.m.nv));jr=jac.copy()
            mujoco.mj_jacSite(self.m,self.d,jac,jr,int(sid))
            J=jac[:,self.v[i]];err=target-self.d.site_xpos[sid]
            if want is not None:
                rot=self.d.site_xmat[sid].reshape(3,3)
                J=np.vstack([J,.07*np.cross(jr[:,self.v[i]].T,rot[:,0]).T,.07*np.cross(jr[:,self.v[i]].T,rot[:,2]).T])
                err=np.r_[err,.07*(want[:,0]-rot[:,0]),.07*(want[:,2]-rot[:,2])]
            delta=J.T@np.linalg.solve(J@J.T+.035**2*np.eye(len(err)),.65*err)
            r=self.m.jnt_range[self.j[i]]
            # Gravity/bias compensation via commanded motor position; no external wrench or pose write.
            kp=np.maximum(self.m.actuator_gainprm[self.a[i],0],1.)
            bias=np.clip((self.d.qfrc_bias[self.v[i]]-self.d.qfrc_passive[self.v[i]])/kp,-.12,.12)
            self.d.ctrl[self.a[i]]=np.clip(self.d.qpos[self.q[i]]+np.clip(delta,-.12,.12)+bias,r[:,0],r[:,1])
    def sample_contacts(self):
        normals=[[[] for _ in range(3)] for _ in range(2)]
        for k,c in enumerate(self.d.contact[:self.d.ncon]):
            a,b=int(c.geom1),int(c.geom2)
            if (a in self.robot and b in self.tables) or (b in self.robot and a in self.tables):self.table_hit=True
            for i in self.active:
                if self.geom[i] not in (a,b):continue
                other=b if a==self.geom[i] else a
                f=np.zeros(6);mujoco.mj_contactForce(self.m,self.d,k,f)
                if f[0]<.04:continue
                if self.task=="button" and other in self.robot:self.button_hit=True
                for j,g in enumerate(self.groups[i]):
                    if other in g:
                        self.force[i,j]=max(self.force[i,j],float(f[0]))
                        normals[i][j].append(np.array(c.frame[:3])*(1 if other==a else -1))
        for i in self.active:
            self.secure[i]=any(np.dot(a,b)<-.25 for a in normals[i][0] for b in normals[i][1]+normals[i][2])
    def update(self):
        self.ticks+=1;self.phase_ticks+=1
        if self.table_hit:self.contacts+=1
        if self.table_hit and not self.manual:self.failure="table contact";self.message="Robot contacted table";return
        good=all(self.secure[i] for i in self.active)
        close=all(np.linalg.norm(self.d.site_xpos[self.press if self.task=="button" else self.sites[i]]-self.target[i])<.025 for i in self.active)
        if self.manual and self.phase in ("clearance","approach","engage"):
            # Manual targets alone are not evidence of reaching the semantic phase goal.
            targets=[]
            for i in self.active:
                off=np.array([-.16,0,.19]) if self.phase=="clearance" else (np.array([0,0,.09]) if self.task=="button" else np.array([-.10,0,.065])) if self.phase=="approach" else np.zeros(3)
                targets.append(np.linalg.norm(self.d.site_xpos[self.press if self.task=="button" else self.sites[i]]-(self.centre(i)+self.R@off))<.04)
            close=all(targets)
        if self.phase=="clearance":
            if close:self.change("approach")
        elif self.task=="button":
            q=float(self.d.joint("workshop_button_joint").qpos[0]);self.max_mechanism=max(self.max_mechanism,q)
            if self.phase=="approach" and close:self.change("press")
            if self.phase=="press" and q>=.016 and self.button_hit:self.done=True;self.message="Physical button travel verified";return
        elif self.phase=="approach" and close:self.change("engage")
        elif self.phase=="engage" and close:self.change("close")
        elif self.phase=="close":
            self.streak=self.streak+1 if good else 0
            if self.streak>=5:
                self.start_centres={i:self.centre(i) for i in self.active};self.change("pull" if self.task=="drawer" else "lift")
        elif self.task=="drawer" and self.phase=="pull":
            q=float(self.d.joint("workshop_drawer_joint").qpos[0]);self.max_mechanism=max(self.max_mechanism,q)
            if q>=.055 and good:self.change("release")
        elif self.phase=="lift":
            h=min(float(self.d.xpos[self.m.body(self.body[i]).id,2]-self.initial[i][2]) for i in self.active);self.lift_height=max(self.lift_height,h)
            self.streak=self.streak+1 if good and h>.045 else 0
            if self.streak>=8:self.change("carry")
        elif self.phase=="carry" and good and all(np.linalg.norm(self.centre(i)-(self.goals[i]+[0,0,.075]))<.035 for i in self.active):self.change("lower")
        elif self.phase=="lower" and good and all(np.linalg.norm(self.centre(i)-self.goals[i])<.025 for i in self.active):self.change("release")
        elif self.phase=="release" and self.phase_ticks>=30:self.change("retreat")
        elif self.phase=="retreat":
            if self.task=="drawer":ok=float(self.d.joint("workshop_drawer_joint").qpos[0])>=.05 and not np.any(self.force>.04)
            else:
                ok=self.lift_height>.045 and not np.any(self.force>.04)
                for i in self.active:
                    bid=self.m.body(self.body[i]).id;p=self.d.xpos[bid]
                    goal=self.goals[i] if self.task!="tray" else np.r_[self.point(self.task,.02,0),.818]
                    velocity=np.empty(6);mujoco.mj_objectVelocity(self.m,self.d,mujoco.mjtObj.mjOBJ_BODY,bid,velocity,0)
                    ok &= np.linalg.norm(p-goal)<.045 and np.linalg.norm(velocity[3:])<.05
            self.streak=self.streak+1 if ok else 0
            if self.streak>=15:self.done=True;self.message="Physical outcome verified";return
        if self.task not in ("drawer","button") and any(self.d.xpos[self.m.body(self.body[i]).id,2]<.76 for i in self.active):self.failure="object fell";self.message="Object dropped";return
        if not self.manual and (self.phase_ticks>300 or self.ticks>1800):self.failure="phase timeout";self.message="No verified progress — human correction needed";return
        self.message=f"{self.phase} | force {float(self.force.sum()):.2f} N | error {1000*self.position_error():.0f} mm"+(" | manual" if self.manual else "")
    def take_human(self):
        if self.task is None:raise ValueError("Navigate to a station first")
        self.manual=True;self.failure=None;self.done=False;self.phase_ticks=0;self.manual_rotation=None;self.manual_joint=None;self.manual_fingers=self.d.ctrl[self.fa].copy()
        self.target=self.d.site_xpos[self.sites].copy()
        if self.task=="button":self.target[0]=self.d.site_xpos[self.press]
    def jog(self,arm,axis,cm):
        if not self.manual or arm not in self.active:raise ValueError("Select an active hand and take manual control")
        sid=self.press if self.task=="button" else self.sites[arm]
        self.stop_jog();self.selected_arm=arm;self.target[arm]=self.d.site_xpos[sid]+self.R[:,axis]*(cm/100)
        self.phase_ticks=0
    def stop_jog(self):
        if not self.manual:raise ValueError("Take control first")
        self.target=self.d.site_xpos[self.sites].copy()
        if self.task=="button":self.target[0]=self.d.site_xpos[self.press]
        self.manual_rotation=None;self.manual_joint=None
    def rotate(self,arm,axis,degrees):
        self.stop_jog()
        if arm not in self.active:raise ValueError("Select active hand")
        self.selected_arm=arm
        self.manual_rotation=self.d.site_xmat[self.sites].reshape(2,3,3).copy()
        sid=self.press if self.task=="button" else self.sites[arm]
        v=self.R[:,axis];m=np.zeros(9);mujoco.mju_axisAngle2Quat(q:=np.zeros(4),v,np.deg2rad(degrees));mujoco.mju_quat2Mat(m,q)
        self.manual_rotation[arm]=m.reshape(3,3)@self.d.site_xmat[sid].reshape(3,3)
    def joint_jog(self,arm,joint,degrees):
        self.stop_jog()
        if arm not in self.active:raise ValueError("Select active hand")
        self.selected_arm=arm;self.manual_joint=self.d.qpos[self.q[arm]].copy()
        r=self.m.jnt_range[self.j[arm,joint]]
        self.manual_joint[joint]=np.clip(self.manual_joint[joint]+np.deg2rad(degrees),*r)
    def finger(self,arm,joint,delta):
        if not self.manual or arm not in self.active:raise ValueError("Take control and select active hand")
        self.manual_fingers=self.d.ctrl[self.fa].copy()
        r=self.m.jnt_range[self.fj[arm,joint]]
        self.manual_fingers[arm,joint]=np.clip(self.manual_fingers[arm,joint]+delta,*r)
    def set_grip(self,arm,value):
        if not self.manual or arm not in self.active:raise ValueError("Take control and select active hand")
        self.grip[arm]=value
        self.manual_fingers=self.d.ctrl[self.fa].copy()
        self.manual_fingers[arm]=self.finger_targets()[arm]
    def position_error(self):
        if self.task is None:return 0.
        return float(max(np.linalg.norm(self.d.site_xpos[self.press if self.task=="button" else self.sites[i]]-self.target[i]) for i in self.active))
    def report(self):
        return dict(task=self.task,phase=self.phase,success=self.done,failure=self.failure,steps=self.ticks,
            contacts=self.contacts,max_mechanism=self.max_mechanism,lift_height=self.lift_height,position_error_m=self.position_error(),
            tip_positions=self.d.site_xpos[self.sites].tolist(),targets=self.target.tolist() if self.task else None,events=self.events.copy())
