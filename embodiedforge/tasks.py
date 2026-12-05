"""Interactive task catalogue; deliberately separate from the original training benchmark.

Task transitions may use observed marker geometry; ground truth is used only for scoring.
Object scenes are experimental and not used by the existing learned-model trainer.
"""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .g1 import G1Env, MODEL, SIDES

CATALOG = {
    "reach": ("Bimanual reach", "Reach both coloured targets; identical reaching objective to the benchmark."),
    "sequence": ("Sequential reach", "Complete an editable series of bimanual target pairs without resetting the arms."),
    "clutter": ("Reach through clutter", "Reach both targets while avoiding contact with movable tabletop obstacles."),
    "push": ("Push a block", "Approach the orange block, then push it forward into the green goal zone. Experimental; not a validated grasp policy."),
    "custom": ("Custom workbench", "Place physical props and define your own ordered bimanual waypoints. No automatic grasp or object-manipulation objective.")
}
# name, shape, MuJoCo half sizes, vertical half size, mass, colour
PROPS = (
    ("box", "box", ".028 .028 .040", .040, .10, ".94 .40 .08 1"),
    ("cylinder", "cylinder", ".028 .040", .040, .14, ".70 .36 .14 1"),
    ("obstacle", "box", ".035 .055 .075", .075, .28, ".33 .42 .55 1"),
)
DEFAULT_PROPS = {"box": (True,.48,.18),"cylinder": (True,.52,-.18),"obstacle": (True,.59,0.)}
DEFAULT_WAYPOINTS = ((0.,0.,0.),(.055,-.035,.025),(.015,.045,.060))

def add_workbench(root,world,table):
    # Decorative legs are noncolliding: preserve original reaching physics.
    for x in (-.16,.16):
        for y in (-.32,.32):
            ET.SubElement(table,"geom",type="box",name=f"leg_{x}_{y}",pos=f"{x} {y} -.36",
                          size=".018 .018 .34",rgba=".36 .39 .43 1",contype="0",conaffinity="0")
    for i,(name,shape,size,half,mass,color) in enumerate(PROPS):
        body=ET.SubElement(world,"body",name="prop_"+name,pos=f"{2.4+i*.25} 2.4 {half+.003}")
        ET.SubElement(body,"freejoint",name="prop_"+name+"_joint")
        ET.SubElement(body,"geom",name="prop_"+name+"_geom",type=shape,size=size,mass=str(mass),
                      rgba=color,friction=".65 .01 .001",condim="3")
    goal=ET.SubElement(world,"body",name="push_goal",mocap="true",pos="2.4 2.4 .005")
    ET.SubElement(goal,"geom",name="push_goal_zone",type="cylinder",size=".057 .002",
                  rgba=".12 .85 .24 .5",contype="0",conaffinity="0")
    torso=root.find(".//body[@name='torso_link']")
    # Optical axis looks forward (+X) and slightly down; diagnostic camera, not policy input.
    ET.SubElement(torso,"camera",name="torso_view",pos=".10 0 .32",xyaxes="0 -1 0 .35 0 .93675",fovy="75")

def validate_props(config):
    out={}
    for name,_,_,_,_,_ in PROPS:
        active,x,y=config[name]
        x,y=float(x),float(y)
        if not np.isfinite([x,y]).all() or not .39<=x<=.65 or not -.28<=y<=.28:
            raise ValueError(f"{name}: use x .39–.65 m and y -.28–.28 m")
        out[name]=(bool(active),x,y)
    # Conservative separation prevents props spawning inside one another.
    active=[(n,x,y) for n,(enabled,x,y) in out.items() if enabled]
    for i,(n,x,y) in enumerate(active):
        for m,xx,yy in active[i+1:]:
            if np.hypot(x-xx,y-yy)<.13:raise ValueError(f"{n} and {m} are too close (minimum 13 cm)")
    return out

def validate_waypoints(values):
    """Symmetric bimanual offsets relative to the seeded target pair, in metres."""
    points=tuple(tuple(float(v) for v in p) for p in values)
    if not 1<=len(points)<=12:raise ValueError("Use 1–12 waypoint pairs")
    for i,p in enumerate(points):
        if len(p)!=3 or not np.isfinite(p).all():raise ValueError(f"Waypoint {i+1}: enter dx, dy, dz")
        dx,dy,dz=p
        if not -.03<=dx<=.14 or not -.08<=dy<=.08 or not -.04<=dz<=.12:
            raise ValueError(f"Waypoint {i+1}: dx -.03–.14, dy -.08–.08, dz -.04–.12 m")
    return points

def parse_waypoints(text):
    return validate_waypoints([row.strip().split(",") for row in text.split(";") if row.strip()])

def format_waypoints(points):
    return "; ".join(",".join(f"{v:.3g}" for v in p) for p in points)

def validate_scene(data):
    """Portable declarative scene configuration, not executable code."""
    if not isinstance(data,dict) or data.get("schema")!=1:raise ValueError("Expected scene schema version 1")
    task=data["task"]
    if task not in CATALOG:raise ValueError("Unknown task")
    seed=data["seed"];limit=data["step_limit"]
    if type(seed)!=int or not 0<=seed<2**63:raise ValueError("Invalid scene seed")
    if type(limit)!=int or not 1<=limit<=100000:raise ValueError("Invalid step limit")
    h,x,s=map(float,(data["height_m"],data["target_x_m"],data["target_y_shift_m"]))
    if not np.isfinite([h,x,s]).all() or not .60<=h<=1.02 or not .33<=x<=.48 or not -.10<=s<=.10:
        raise ValueError("Scene geometry outside supported ranges")
    props=validate_props(data["props"])
    points=validate_waypoints(data["waypoints"])
    avoid=data.get("avoid_prop_contacts",True)
    if not isinstance(avoid,bool):raise ValueError("avoid_prop_contacts must be true/false")
    return {"schema":1,"task":task,"seed":seed,"step_limit":limit,"height_m":h,
            "target_x_m":x,"target_y_shift_m":s,"props":props,"waypoints":points,
            "avoid_prop_contacts":avoid}

class WorkbenchEnv(G1Env):
    def __init__(self,path=MODEL,size=192):
        self.task="reach";self.stage=0;self.streak=0;self.task_done=False
        self.failure="";self.object_touched=False;self.contact_names=set()
        self.custom=dict(DEFAULT_PROPS)
        self.waypoints=DEFAULT_WAYPOINTS;self.avoid_prop_contacts=True
        self._resetting=False;self._override_x=None;self._shift=0.
        super().__init__(path,size,scene_builder=add_workbench)
        self.prop_geoms={self.model.geom("prop_"+p[0]+"_geom").id:p[0] for p in PROPS}
        self.prop_qids={p[0]:int(self.model.jnt_qposadr[self.model.joint("prop_"+p[0]+"_joint").id]) for p in PROPS}
        self.prop_vids={p[0]:int(self.model.jnt_dofadr[self.model.joint("prop_"+p[0]+"_joint").id]) for p in PROPS}
        self.goal_id=int(self.model.body("push_goal").mocapid[0])
        self.push_start=.46
        self.leg_ids=[i for i in range(self.model.ngeom) if (mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,i) or "").startswith("leg_")]

    def choose(self,task,config=None,waypoints=None,avoid_prop_contacts=True):
        if task not in CATALOG:raise ValueError("Unknown task")
        props=self.custom if config is None else validate_props(config)
        points=validate_waypoints(waypoints if waypoints is not None else DEFAULT_WAYPOINTS)
        self.custom=props;self.waypoints=points
        self.avoid_prop_contacts=bool(avoid_prop_contacts);self.task=task

    def reset(self,height=.80,seed=0,x=None,yshift=0.):
        self.stage=self.streak=0;self.task_done=False;self.failure=""
        self.object_touched=False;self.contact_names=set()
        self._resetting=True;self._override_x=x;self._shift=yshift
        try:return super().reset(height,seed)
        finally:self._resetting=False

    def _layout(self):
        if self.task=="push":
            self.push_start=float(np.clip(self.x+.095,.43,.56))
            return {"box":(True,self.push_start,float(self.ys[0])),
                    "cylinder":(False,.52,-.18),"obstacle":(False,.59,0.)}
        if self.task=="clutter":
            return {"box":(True,.51,.04),"cylinder":(True,.56,-.23),"obstacle":(True,.64,.24)}
        if self.task=="custom":return self.custom
        return {p[0]:(False,.5,0.) for p in PROPS}

    def _place_props(self):
        layout=self._layout()
        for i,(name,_,_,half,_,_) in enumerate(PROPS):
            active,x,y=layout[name]
            qid=self.prop_qids[name];vid=self.prop_vids[name]
            pos=[x,y,self.height+half+.002] if active else [2.4+i*.25,2.4,half+.003]
            self.data.qpos[qid:qid+7]=[*pos,1.,0.,0.,0.]
            self.data.qvel[vid:vid+6]=0.
        if self.task=="push":
            self.data.mocap_pos[self.goal_id]=[self.push_start+.075,self.ys[0],self.height+.003]
        else:self.data.mocap_pos[self.goal_id]=[2.4,2.4,.005]

    def _markers(self):
        positions=np.array([[self.x,self.ys[0],self.height+.12],
                            [self.x,self.ys[1],self.height+.12]])
        if self.task in ("sequence","custom"):
            dx,dy,dz=self.waypoints[min(self.stage,len(self.waypoints)-1)]
            positions[:,0]+=dx;positions[0,1]+=dy;positions[1,1]-=dy;positions[:,2]+=dz
        elif self.task=="push":
            positions[0]=[self.push_start+(-.075 if self.stage==0 else .135),self.ys[0],self.height+.065]
        for i,side in enumerate(SIDES):self.data.mocap_pos[self.mocap[side+"_target"]]=positions[i]
        self.last_targets=None;self.missing=0
        mujoco.mj_forward(self.model,self.data)

    def set_height(self,height):
        if not self._resetting and self.task in ("clutter","push","custom"):
            raise ValueError("Physical prop scenes must reset when geometry changes")
        if self._resetting:
            if self._override_x is not None:self.x=float(self._override_x)
            self.ys=self.ys+float(self._shift)
        self.stage=self.streak=0;self.task_done=False;self.failure=""
        super().set_height(height)
        # Keep the decorative legs on the floor as the tabletop changes height.
        for gid in self.leg_ids:
            half=(self.height-.05)/2
            self.model.geom_size[gid,2]=half
            self.model.geom_pos[gid,2]=-half-.025
        if self._resetting:self._place_props()
        self._markers()

    def after_substep(self):
        for c in self.data.contact[:self.data.ncon]:
            a,b=int(c.geom1),int(c.geom2)
            prop=self.prop_geoms.get(a) if b in self.robot_geoms else self.prop_geoms.get(b) if a in self.robot_geoms else None
            if prop:
                self.contact_names.add(prop)
                if self.task=="push" and prop=="box":self.object_touched=True
                if self.task=="clutter" or (self.task=="custom" and self.avoid_prop_contacts):
                    self.failure="Robot touched a tabletop obstacle"

    def object_position(self,name):
        return self.data.qpos[self.prop_qids[name]:self.prop_qids[name]+3].copy()

    def step(self,action):
        obs,table_contact=super().step(action)
        if table_contact:self.failure="Robot touched table"
        if self.failure:return obs,table_contact
        # Use measured camera errors to trigger intermediate stages, not privileged positions.
        measured=bool(obs["valid"] and np.max(np.linalg.norm(obs["targets"]-obs["tips"],axis=1))<.04)
        if ((self.task in ("sequence","custom") and self.stage<len(self.waypoints)-1)
                or (self.task=="push" and self.stage==0)):
            self.streak=self.streak+1 if measured else 0
            if self.streak>=3:
                self.stage+=1;self.streak=0;self._markers();obs=self.observe()
        elif self.task=="push":
            p=self.object_position("box")
            self.task_done=bool(self.object_touched and p[0]>=self.push_start+.06 and
                               abs(p[1]-self.ys[0])<.055 and self.height+.025<p[2]<self.height+.11)
            if p[2]<self.height-.01:self.failure="Block fell off table"
        else:
            self.streak=self.streak+1 if np.max(self.truth_error())<.045 else 0
            self.task_done=self.streak>=3
        return obs,table_contact

    def task_status(self):
        if self.task in ("sequence","custom"):return f"Waypoint {self.stage+1}/{len(self.waypoints)} | prop contacts: {', '.join(sorted(self.contact_names)) or 'none'}"
        if self.task=="push":
            displacement=self.object_position("box")[0]-self.push_start
            return f"{'Approach' if self.stage==0 else 'Push'} | block moved {displacement*100:.1f} cm | contact {self.object_touched}"
        if self.task=="clutter":return f"Clutter contacts: {', '.join(sorted(self.contact_names)) or 'none'}"
        return "Bimanual reach"
