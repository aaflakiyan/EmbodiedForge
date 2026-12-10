"""Policy-side analytical alternatives; no changes to physical state or verifier."""
import numpy as np
from .g1 import MAX_DELTA

def geometry_candidates(env,o,base):
    if env.phase not in ("approach","engage","close","lift","carry","lower","pull","press"):return []
    active=list(env.active);err=(o["targets"]-o["tips"])
    J=env.jacobian();delta=np.zeros(14)
    for i in active:
        rows=slice(3*i,3*i+3);cols=slice(7*i,7*i+7)
        A=J[rows,cols];v=.8*err[i]
        delta[cols]=A.T@np.linalg.solve(A@A.T+.025**2*np.eye(3),v)
    delta*=min(1.,.065/max(np.abs(delta).max(),1e-9))
    # Position actuator target offsets can compensate bias forces; retain
    # native motor effort/position limits and score actual predicted motion.
    gains=np.asarray(env.model.actuator_gainprm[env.aids,0])
    bias=(env.data.qfrc_bias[env.vids]-env.data.qfrc_passive[env.vids])/np.maximum(gains,1.)
    mask=np.zeros(14)
    for i in active:mask[7*i:7*i+7]=1.
    bias=np.clip(bias,-.05,.05)*mask
    f=base[14:].copy()
    return [("geometry position priority",np.r_[delta,f]),
            ("geometry position plus bias",np.r_[np.clip(delta+bias,-MAX_DELTA,MAX_DELTA),f]),
            ("geometry pose plus bias",np.r_[np.clip(base[:14]+bias,-MAX_DELTA,MAX_DELTA),f])]

def diagnostics(env,o):
    active=list(env.active)
    q=env.data.qpos[env.qids]
    limits=env.model.jnt_range[env.joints]
    margins=np.minimum(q-limits[:,0],limits[:,1]-q)
    return dict(hand_error_m=np.linalg.norm(o["tips"][active]-o["targets"][active],axis=1).tolist(),
                min_joint_margin_rad=float(margins.min()),
                active_hand_positions_m=o["tips"][active].tolist(),
                active_targets_m=o["targets"][active].tolist(),
                active_secure_grasp=o["secure_grasp"][active].tolist(),
                table_links=[])

def preshape_candidates(env,o,base):
    """Pre-lift only: alter finger shape and wrist roll before entering contact."""
    if env.task=="button" or env.phase not in ("approach","engage"):return []
    from .assist import with_targets
    active=list(env.active);out=[]
    # Earlier partial closure shortens the protruding fingers; no attachment.
    for closure in (.30,.60):
        f=base[14:].reshape(2,7).copy()
        f[active]=env.finger_targets(np.full(2,closure))[active]
        out.append((f"preshape {closure:.2f}",np.r_[base[:14],f.ravel()]))
    for sign in (-1,1):
        theta=np.deg2rad(20*sign)
        R=np.array([[1,0,0],[0,np.cos(theta),-np.sin(theta)],[0,np.sin(theta),np.cos(theta)]])
        obs=with_targets(o,o["targets"].copy());rot=env.tip_rotations()
        for i in active:rot[i]=R@rot[i]
        obs["orientation"]=rot;obs["orientation_arms"]=env.active
        f=base[14:].reshape(2,7).copy()
        f[active]=env.finger_targets(np.full(2,.30))[active]
        out.append((f"preshape wrist roll {sign}",np.r_[env.pose_action(obs),f.ravel()]))
    return out

def finger_table_distance(env,data):
    """Signed end-of-prediction distance, capped at 5 cm; not the collision verifier."""
    import mujoco
    geoms=set()
    for i in env.active:
        for values in env.hand_geom[i].values():geoms.update(values)
    return float(min((mujoco.mj_geomDistance(env.model,data,int(g),int(env.table_geom),.05,None) for g in geoms),default=.05))
