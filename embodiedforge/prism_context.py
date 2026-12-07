"""Phase-entry snapshots for explicitly isolated simulation experiments."""
import numpy as np
import mujoco
import hashlib,json

ARRAYS=("park","goals","grip","manual_grip","manual_fingers","contact_seen","lifted","secure_seen","pick_centres","release_targets")
SCALARS=("step_count","phase_steps","grasp_streak","hold_steps","release_steps","dual_lift","max_press","max_drawer","done","failure")
def signature(e):
    m=e.model
    return hashlib.sha256(json.dumps([m.nq,m.nv,m.nu,m.opt.timestep,[m.joint(i).name for i in range(m.njnt)],[m.geom(i).name for i in range(m.ngeom)]]).encode()).hexdigest()
def capture(e):
    x=np.empty(mujoco.mj_stateSize(e.model,e._spec));mujoco.mj_getState(e.model,e.data,x,e._spec)
    meta=dict(signature=signature(e),task=e.task,phase=e.phase,height=e.height,seed=e.seed,frame=getattr(e,"frame_id",None),
        arrays={k:None if getattr(e,k,None) is None else np.asarray(getattr(e,k)).tolist() for k in ARRAYS},
        scalars={k:np.asarray(getattr(e,k)).item() for k in SCALARS},start={k:np.asarray(v).tolist() for k,v in e.start.items()})
    return x,meta
def restore(e,x,meta):
    if e.step_count!=0:raise ValueError("Phase reset only before first action")
    if meta.get("frame")!=getattr(e,"frame_id",None) or meta["signature"]!=signature(e) or meta["task"]!=e.task or meta["seed"]!=e.seed or abs(meta["height"]-e.height)>1e-8:
        raise ValueError("Snapshot does not match scene/model")
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(mujoco.mj_stateSize(e.model,e._spec),) or not np.isfinite(x).all():raise ValueError("Invalid integration state")
    mujoco.mj_setState(e.model,e.data,x,e._spec)
    e.phase=meta["phase"]
    for k in ARRAYS:
        v=meta["arrays"][k];setattr(e,k,None if v is None else np.asarray(v,dtype=bool if k in ("contact_seen","lifted","secure_seen") else float))
    for k in SCALARS:setattr(e,k,meta["scalars"][k])
    e.start={k:np.asarray(v,float) for k,v in meta["start"].items()}
    mujoco.mj_forward(e.model,e.data);e.obs=e.observe()
    return e.obs
