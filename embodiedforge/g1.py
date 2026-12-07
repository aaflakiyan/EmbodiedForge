"""Fixed-pelvis Unitree G1 tabletop reaching: shared RGB-D/proprioception interface."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

MODEL = Path(__file__).resolve().parents[1] / "vendor/mujoco_menagerie/unitree_g1/g1.xml"
SIDES = ("left", "right")
JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
          "wrist_roll", "wrist_pitch", "wrist_yaw")
MAX_DELTA = .08
RATE = 20

def make_model(path=MODEL, scene_builder=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Run python scripts/fetch_assets.py first: " + str(path))
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    root.find("option").set("timestep", ".002")
    pelvis = root.find("./worldbody/body[@name='pelvis']")
    pelvis.remove(pelvis.find("freejoint"))
    stand = np.fromstring(root.find("./keyframe/key[@name='stand']").get("qpos"), sep=" ")[7:]
    root.remove(root.find("keyframe"))
    # Retain actual Unitree links, inertias, joints, collision meshes and actuators.
    for side in SIDES:
        wrist = pelvis.find(".//body[@name='%s_wrist_yaw_link']" % side)
        ET.SubElement(wrist, "site", name=side+"_tip", pos=".09 0 0", size=".008",
                      rgba=".9 .9 .9 1", group="0")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 0 2.5", diffuse=".8 .8 .8", ambient=".45 .45 .45")
    ET.SubElement(world, "geom", name="floor", type="plane", size="3 3 .1", rgba=".2 .25 .3 1")
    ET.SubElement(world, "camera", name="overhead", pos=".50 0 2.0", xyaxes="0 1 0 -1 0 0", fovy="58")
    ET.SubElement(world, "camera", name="overview", pos="1.6 -1.8 1.5",
                  xyaxes=".75 .66 0 -.25 .28 .93", fovy="55")
    table = ET.SubElement(world, "body", name="table", mocap="true", pos=".53 0 .775")
    ET.SubElement(table, "geom", name="tabletop", type="box", size=".20 .38 .025",
                  rgba=".42 .30 .20 1", friction=".8 .01 .001")
    for side, color in zip(SIDES, ("1 0 1 1", "0 1 1 1")):
        body = ET.SubElement(world, "body", name=side+"_target", mocap="true")
        ET.SubElement(body, "geom", name=side+"_marker", type="sphere", size=".018",
                      rgba=color, contype="0", conaffinity="0")
    if scene_builder is not None:
        scene_builder(root, world, table)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, stand

class G1Env:
    def __init__(self, path=MODEL, size=192, scene_builder=None, render=True):
        self.model, self.stand = make_model(path, scene_builder)
        self.data = mujoco.MjData(self.model)
        self.size = size
        self.renderer = mujoco.Renderer(self.model, height=size, width=size) if render else None
        self.camera = self.model.camera("overhead").id
        self.joints = [self.model.joint(side+"_"+name+"_joint").id for side in SIDES for name in JOINTS]
        self.qids = self.model.jnt_qposadr[self.joints]
        self.vids = self.model.jnt_dofadr[self.joints]
        self.aids = [self.model.actuator(side+"_"+name+"_joint").id for side in SIDES for name in JOINTS]
        self.sites = [self.model.site(side+"_tip").id for side in SIDES]
        self.table_geom = self.model.geom("tabletop").id
        pelvis_id = self.model.body("pelvis").id
        robot_bodies = {pelvis_id}
        for i in range(1, self.model.nbody):
            if int(self.model.body_parentid[i]) in robot_bodies:
                robot_bodies.add(i)
        self.robot_geoms = {i for i in range(self.model.ngeom)
                            if int(self.model.geom_bodyid[i]) in robot_bodies}
        self.mocap = {name: self.model.body(name).mocapid[0] for name in
                      ("table", "left_target", "right_target")}
        self.substeps = round(1 / (RATE * self.model.opt.timestep))
        self.last_targets = None
        self.missing = 0

    def close(self):
        if self.renderer is not None:self.renderer.close()

    def set_height(self, height):
        if not .60 <= height <= 1.02:
            raise ValueError("Allowed experimental table heights: .60 to 1.02 m")
        self.height = float(height)
        self.data.mocap_pos[self.mocap["table"]] = [.53, 0, height-.025]
        for i, side in enumerate(SIDES):
            self.data.mocap_pos[self.mocap[side+"_target"]] = [self.x, self.ys[i], height+.12]
        self.last_targets = None
        self.missing = 0
        mujoco.mj_forward(self.model, self.data)

    def reset(self, height=.80, seed=0):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:len(self.stand)] = self.stand
        self.data.ctrl[:] = self.stand
        self.x = float(rng.uniform(.35, .39))
        self.ys = np.array([rng.uniform(.16, .21), rng.uniform(-.21, -.16)])
        self.set_height(height)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)
        return self.observe()

    def camera_frames(self):
        self.renderer.update_scene(self.data, camera="overhead")
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        try:
            self.renderer.update_scene(self.data, camera="overhead")
            depth = self.renderer.render().copy()
        finally:
            self.renderer.disable_depth_rendering()
        return rgb, depth

    def camera_targets(self, rgb, depth):
        # Colour fiducials only: no simulator object poses provided to policies.
        image = rgb.astype(float)
        r,g,b = image.transpose(2,0,1)
        masks = [(r>70)&(b>70)&(r>1.5*g)&(b>1.5*g),
                 (g>70)&(b>70)&(g>1.5*r)&(b>1.5*r)]
        focal = self.size / (2*np.tan(np.deg2rad(self.model.cam_fovy[self.camera])/2))
        rot = self.data.cam_xmat[self.camera].reshape(3,3)
        origin = self.data.cam_xpos[self.camera]
        positions = []
        for mask in masks:
            vv, uu = np.where(mask & np.isfinite(depth) & (depth>0))
            if len(vv) < 3:
                return None
            u,v,z = np.median(uu), np.median(vv), np.median(depth[vv,uu])+.014
            local = np.array([(u+.5-self.size/2)*z/focal,
                              -(v+.5-self.size/2)*z/focal, -z])
            positions.append(origin + rot @ local)
        return np.asarray(positions)

    def observe(self):
        rgb, depth = self.camera_frames()
        targets = self.camera_targets(rgb, depth)
        if targets is None:
            self.missing += 1
        else:
            self.last_targets = targets
            self.missing = 0
        valid = self.last_targets is not None and self.missing <= 5
        tips = self.data.site_xpos[self.sites].copy()
        targets = self.last_targets.copy() if valid else tips.copy()
        q = self.data.qpos[self.qids].copy()
        dq = self.data.qvel[self.vids].copy()
        return {"rgb":rgb, "depth":depth, "q":q, "dq":dq, "tips":tips,
                "targets":targets, "valid":valid,
                "features":np.concatenate([q,dq,tips.ravel(),targets.ravel(),
                                           (targets-tips).ravel(),[float(valid)]]).astype(np.float32)}

    def jacobian(self):
        blocks=[]
        for i,site in enumerate(self.sites):
            jac=np.zeros((3,self.model.nv))
            mujoco.mj_jacSite(self.model,self.data,jac,None,site)
            blocks.append(jac[:,self.vids])
        return np.vstack(blocks)

    def truth_error(self):
        # Evaluation only. Never expose to policies.
        target=np.array([self.data.mocap_pos[self.mocap[s+"_target"]] for s in SIDES])
        return np.linalg.norm(self.data.site_xpos[self.sites]-target, axis=1)

    def contact(self):
        for c in self.data.contact[:self.data.ncon]:
            if (c.geom1 == self.table_geom and c.geom2 in self.robot_geoms) or (c.geom2 == self.table_geom and c.geom1 in self.robot_geoms):
                return True
        return False

    def after_substep(self):
        pass

    def step(self, action):
        action=np.asarray(action,dtype=float)
        if action.shape!=(14,) or not np.isfinite(action).all():
            raise ValueError("Expected finite 14D joint increment")
        delta=np.clip(action,-MAX_DELTA,MAX_DELTA)
        limits=self.model.jnt_range[self.joints]
        target=np.clip(self.data.qpos[self.qids]+delta, limits[:,0], limits[:,1])
        self.data.ctrl[self.aids]=target
        touched=False
        for _ in range(self.substeps):
            mujoco.mj_step(self.model,self.data)
            touched |= self.contact()
            self.after_substep()
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("Nonfinite physics state")
        return self.observe(), touched
