import numpy as np
import torch
from embodiedforge.g1 import G1Env
from embodiedforge.policies import ACT, classical, hybrid, train_act

def test_act_shapes_and_training():
    model=ACT()
    x=torch.zeros(2,47)
    a=torch.zeros(2,8,14)
    mask=torch.ones(2,8,dtype=torch.bool)
    p,mu,lv=model(x,a,mask)
    assert p.shape==(2,8,14) and mu.shape==(2,8)
    assert torch.isfinite(p).all()
    trained,loss=train_act([(np.zeros((3,47)),np.zeros((3,14)))],epochs=1)
    assert np.isfinite(loss).all()
    assert trained.action({"valid":True,"features":np.zeros(47,np.float32)}).shape==(14,)

def test_g1_physics_and_camera():
    env=G1Env()
    try:
        for height in (.75,.85):
            obs=env.reset(height,123)
            assert obs["q"].shape==(14,) and obs["features"].shape==(47,)
            assert obs["rgb"].shape==(192,192,3) and obs["depth"].shape==(192,192)
            assert obs["valid"], "RGB-D target tracking failed at reset"
            truth=np.array([env.data.mocap_pos[env.mocap[s+"_target"]] for s in ("left","right")])
            assert np.max(np.linalg.norm(obs["targets"]-truth,axis=1))<.04
            assert env.jacobian().shape==(6,14)
            action=classical(env,obs)
            before=env.data.time
            obs,_=env.step(action)
            assert env.data.time>before and np.isfinite(obs["features"]).all()
            assert np.isfinite(hybrid(env,obs,ACT())[0]).all()
    finally:
        env.close()
