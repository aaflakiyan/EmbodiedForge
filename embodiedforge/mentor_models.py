"""Small structured world/action learner, trained from actual simulator transitions.

Not a pretrained video foundation model. World prediction is action-conditioned;
action supervision is masked to verified successful episodes.
"""
import numpy as np
import torch
from torch import nn
from .g1 import MAX_DELTA

PROTOCOL="mentor-hands-v2"
def state(env,o):
    # Explicit privileged object geometry in the current mechanics environment.
    objects=np.zeros((2,3))
    if env.task not in ("button","drawer"):
        for i,n in env.objects.items():objects[i]=env.position(n)
    else:objects[0]=env.position("plunger" if env.task=="button" else "drawer")
    mechanism=[env.data.qpos[env.button_id] if env.task=="button" else 0.,
               env.data.qpos[env.drawer_id] if env.task=="drawer" else 0.]
    return np.concatenate([o["features"],o["contact"],o["force"],objects.ravel(),mechanism,o["finger_q"].ravel(),o["finger_dq"].ravel()]).astype(np.float32)

def physical(s):
    # Tip positions, object centres, mechanism travel (14-D).
    return np.concatenate([s[...,28:34],s[...,51:59]],axis=-1)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(87,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.actor=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,14),nn.Tanh())
        self.world=nn.Sequential(nn.Linear(78,96),nn.SiLU(),nn.Linear(96,14))
        for name,n in (("mean",87),("scale",87),("delta_scale",14)):
            self.register_buffer(name,torch.zeros(n) if name=="mean" else torch.ones(n))
    def forward(self,s,a=None):
        z=self.encoder((s-self.mean)/self.scale)
        action=self.actor(z)
        return action,self.world(torch.cat([z,action if a is None else a],dim=-1))
    @torch.no_grad()
    def propose(self,s):
        a,_=self(torch.as_tensor(s,dtype=torch.float32)[None])
        return a[0].numpy()*MAX_DELTA
    @torch.no_grad()
    def predict(self,s,a):
        _,d=self(torch.as_tensor(s,dtype=torch.float32)[None],torch.as_tensor(a/MAX_DELTA,dtype=torch.float32)[None])
        return physical(s)+d[0].numpy()*self.delta_scale.numpy()

class Learner:
    def __init__(self,nets,validation):
        self.nets=nets;self.validation=validation
    def propose(self,s):return np.mean([n.propose(s) for n in self.nets],axis=0)
    def predict(self,s,a):
        pred=np.array([n.predict(s,a) for n in self.nets])
        return pred.mean(0),pred.std(0)
    def save(self,path):
        torch.save(dict(protocol=PROTOCOL,nets=[n.state_dict() for n in self.nets],validation=self.validation),path)
    @classmethod
    def load(cls,path):
        d=torch.load(path,map_location="cpu",weights_only=True)
        if d.get("protocol")!=PROTOCOL:raise ValueError("Incompatible mentor model")
        nets=[]
        for weights in d["nets"]:
            n=Net();n.load_state_dict(weights);nets.append(n.eval())
        return cls(nets,d["validation"])

def fit(episodes,epochs=12,seed=0,progress=None):
    # Whole episodes, not random adjacent frames, are held out.
    episodes=[e for e in episodes if len(e["a"])]
    successes=[i for i,e in enumerate(episodes) if e["success"]]
    if len(successes)<2 or len(episodes)<3:raise ValueError("Need at least two successful episodes and three total")
    held=successes[-1]
    train=[e for i,e in enumerate(episodes) if i!=held]
    s=np.concatenate([e["s"] for e in train]);a=np.concatenate([e["a"] for e in train])
    future=np.concatenate([e["next"] for e in train]);mask=np.concatenate([np.full(len(e["a"]),e["success"],bool) for e in train])
    x=torch.tensor(s,dtype=torch.float32);u=torch.tensor(a/MAX_DELTA,dtype=torch.float32)
    dy=torch.tensor(physical(future)-physical(s),dtype=torch.float32);ok=torch.tensor(mask)
    nets=[];losses=[]
    torch.set_num_threads(2)
    for j in range(2):
        torch.manual_seed(seed+j)
        n=Net();n.mean.copy_(x.mean(0));n.scale.copy_(x.std(0,unbiased=False).clamp_min(.01))
        n.delta_scale.copy_(dy.std(0,unbiased=False).clamp_min(.0005))
        opt=torch.optim.AdamW(n.parameters(),lr=.001)
        for epoch in range(epochs):
            total=0.
            for idx in torch.randperm(len(x)).split(128):
                act,pred=n(x[idx],u[idx]);loss=(pred-dy[idx]/n.delta_scale).square().mean()
                if ok[idx].any():loss=loss+2*(act[ok[idx]]-u[idx][ok[idx]]).square().mean()
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(n.parameters(),1.);opt.step()
                total+=float(loss.detach())*len(idx)
            losses.append(total/len(x))
            if progress:progress(j*epochs+epoch+1,2*epochs,losses[-1])
        nets.append(n.eval())
    h=episodes[held];pred=[]
    with torch.no_grad():
        for n in nets:
            _,d=n(torch.tensor(h["s"],dtype=torch.float32),torch.tensor(h["a"]/MAX_DELTA,dtype=torch.float32))
            pred.append(physical(h["s"])+d.numpy()*n.delta_scale.numpy())
    target=physical(h["next"]);pred=np.mean(pred,axis=0)
    # Separate tip and object/mechanism errors; gate learned ranking on tip accuracy.
    tip=float(np.mean(np.abs(pred[:,:6]-target[:,:6])))
    persistence=float(np.mean(np.abs(physical(h["s"])[:,:6]-target[:,:6])))
    v=dict(held_out_episode=int(held),train_episodes=len(train),held_out_steps=len(target),
           tip_mae_m=tip,persistence_tip_mae_m=persistence,
           object_mechanism_mae_m=float(np.mean(np.abs(pred[:,6:]-target[:,6:]))),
           rank_enabled=bool(tip<persistence),losses=losses)
    return Learner(nets,v)
