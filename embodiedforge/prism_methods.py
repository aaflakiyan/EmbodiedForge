"""Interchangeable state-based 28-D policy baselines and phase-aware arbitration.

All methods consume the same approved transitions. These are compact reference
implementations, not the official ACT/Diffusion Policy repositories.
"""
import time
from collections import defaultdict
import numpy as np
import torch
from torch import nn

METHODS={
 "pose":"Classical pose",
 "recorded":"Recorded commands",
 "relative":"Adaptive trajectory tracking",
 "nearest":"Nearest-neighbour imitation",
 "bc":"One-step behaviour cloning",
 "chunk":"PRISM weighted action chunks",
 "transformer":"State-based Transformer chunks",
 "act":"State-based ACT-style CVAE",
 "diffusion":"State-based conditional diffusion",
 "hybrid":"Fixed blend (previous PRISM)",
 "adaptive":"Phase-aware predictive arbitration",
}
COMPARE=tuple(k for k in METHODS if k!="recorded")
LEARNED=("nearest","bc","chunk","transformer","act","diffusion","hybrid","adaptive")

def samples(rs,features,lo,hi,k=8):
    xx=[];yy=[];mm=[]
    for r in rs:
        x=features(r["s"]);y=np.clip(2*(r["a"]-lo)/(hi-lo)-1,-1,1)
        for i in range(len(x)):
            n=min(k,len(x)-i);chunk=np.zeros((k,28),np.float32);chunk[:n]=y[i:i+n]
            # Pad with the last valid action so a denoiser never learns artificial zero tails.
            chunk[n:]=y[i+n-1]
            mask=np.zeros(k,np.float32);mask[:n]=1
            xx.append(x[i]);yy.append(chunk);mm.append(mask)
    return (torch.tensor(np.array(xx),dtype=torch.float32),torch.tensor(np.array(yy),dtype=torch.float32),torch.tensor(np.array(mm),dtype=torch.float32))

class BC(nn.Module):
    def __init__(self,dim):
        super().__init__();self.net=nn.Sequential(nn.Linear(dim,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,28))
    def forward(self,x):return self.net(x).tanh()[:,None]

class Transformer(nn.Module):
    def __init__(self,dim,k=8):
        super().__init__();self.enc=nn.Linear(dim,64);self.query=nn.Parameter(torch.randn(k,64)*.02)
        self.layers=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,dropout=0.,batch_first=True),2)
        self.head=nn.Linear(64,28)
    def forward(self,x):return self.head(self.layers(self.enc(x)[:,None]+self.query[None])).tanh()

class ACTStyle(nn.Module):
    """Compact state-conditioned CVAE with Transformer decoder; not upstream ACT."""
    def __init__(self,dim,k=8,latent=16):
        super().__init__();self.k=k;self.latent=latent
        self.posterior=nn.Sequential(nn.Linear(dim+k*28+k,128),nn.SiLU(),nn.Linear(128,2*latent))
        self.context=nn.Linear(dim+latent,64);self.query=nn.Parameter(torch.randn(k,64)*.02)
        self.decoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,dropout=0.,batch_first=True),2)
        self.head=nn.Linear(64,28)
    def decode(self,x,z):return self.head(self.decoder(self.context(torch.cat([x,z],1))[:,None]+self.query[None])).tanh()
    def forward(self,x,y=None,mask=None):
        if y is None:return self.decode(x,torch.zeros((len(x),self.latent),device=x.device))
        mu,logvar=self.posterior(torch.cat([x,(y*mask[:,:,None]).flatten(1),mask],1)).chunk(2,1)
        logvar=logvar.clamp(-8,8);z=mu+torch.randn_like(mu)*torch.exp(.5*logvar)
        kl=.5*(mu.square()+logvar.exp()-1-logvar).mean()
        return self.decode(x,z),kl

class Denoiser(nn.Module):
    def __init__(self,dim,k=8):
        super().__init__();self.k=k
        self.net=nn.Sequential(nn.Linear(dim+k*28+2,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,k*28))
    def forward(self,x,y,t):
        t=t.float()/15
        return self.net(torch.cat([x,y.flatten(1),torch.stack([t,torch.sin(t*3.14159)],1)],1)).reshape(-1,self.k,28)

def schedule():
    beta=torch.linspace(.01,.25,16);alpha=1-beta
    return beta,alpha,alpha.cumprod(0)

def train_baselines(records,features,lo,hi,epochs,seed=0,progress=None,methods=("nearest","bc","transformer","act","diffusion")):
    groups=defaultdict(list)
    for r in records:groups[r["phase"]].append(r)
    result={};torch.manual_seed(seed)
    for phase,rs in groups.items():
        x,y,mask=samples(rs,features,lo,hi);mean=x.mean(0);scale=x.std(0,unbiased=False).clamp_min(.02)
        x=(x-mean)/scale;dim=x.shape[1];entry=dict(mean=mean,scale=scale,models={})
        if "nearest" in methods:entry["models"]["nearest"]=dict(x=x,y=y,mask=mask)
        for method,cls in (("bc",BC),("transformer",Transformer),("act",ACTStyle),("diffusion",Denoiser)):
            if method not in methods:continue
            start=time.perf_counter();net=cls(dim);opt=torch.optim.AdamW(net.parameters(),lr=.001)
            _,_,abar=schedule()
            for ep in range(epochs):
                total=0.
                for idx in torch.randperm(len(x)).split(128):
                    kl=0.
                    if method=="diffusion":
                        t=torch.randint(0,16,(len(idx),));noise=torch.randn_like(y[idx]);a=abar[t,None,None]
                        pred=net(x[idx],a.sqrt()*y[idx]+(1-a).sqrt()*noise,t)
                        err=(pred-noise).square().mean(-1);w=mask[idx]
                    elif method=="act":
                        pred,kl=net(x[idx],y[idx],mask[idx]);err=(pred-y[idx]).abs().mean(-1);w=mask[idx]
                    elif method=="bc":
                        err=(net(x[idx])-y[idx,:1]).square().mean(-1);w=mask[idx,:1]
                    else:
                        err=(net(x[idx])-y[idx]).square().mean(-1);w=mask[idx]
                    loss=(err*w).sum()/w.sum().clamp_min(1)+.01*kl
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite "+method+" loss")
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();total+=float(loss.detach())*len(idx)
                if progress:progress(phase+"/"+method,ep+1,epochs,total/len(x))
            entry["models"][method]=dict(weights=net.state_dict(),loss=total/len(x),training_seconds=time.perf_counter()-start)
        result[phase]=entry
    return result

class Baselines:
    def __init__(self,bank):
        self.bank=bank;self.nets={}
        for phase,r in bank.items():
            for k,v in r["models"].items():
                if k=="nearest":continue
                cls={"bc":BC,"transformer":Transformer,"act":ACTStyle,"diffusion":Denoiser}[k]
                n=cls(len(r["mean"]));n.load_state_dict(v["weights"]);self.nets[phase,k]=n.eval()
    def available(self,phase,method):return method in self.bank.get(phase,{}).get("models",{})
    @torch.no_grad()
    def propose(self,phase,method,feature,generator):
        r=self.bank[phase];x=(torch.tensor(feature,dtype=torch.float32)[None]-r["mean"])/r["scale"]
        if method=="nearest":
            v=r["models"]["nearest"];i=int(((v["x"]-x).square().mean(-1)).argmin())
            return v["y"][i,:int(v["mask"][i].sum())].numpy()
        net=self.nets[phase,method]
        if method!="diffusion":return net(x)[0].numpy()
        beta,alpha,abar=schedule();y=torch.randn((1,8,28),generator=generator)
        for i in reversed(range(16)):
            noise=net(x,y,torch.tensor([i]));y=(y-beta[i]/(1-abar[i]).sqrt()*noise)/alpha[i].sqrt()
            if i:y=y+beta[i].sqrt()*torch.randn(y.shape,generator=generator)
        return y[0].clamp(-1,1).numpy()

def choose(env,o,candidates,lo,hi,reference_target=None,reference_rotation=None,explore=False,probe_slack=.0009,clearance_margin=False):
    """Short-horizon exact MuJoCo prediction, not learned world-model inference."""
    from .assist import with_targets
    records=[];actions=[]
    original=env.manual_fingers
    obs=o if reference_target is None else with_targets(o,reference_target)
    try:
        for name,a in candidates:
            a=np.clip(a,lo,hi)
            env.manual_fingers=a[14:].reshape(2,7).copy()
            p=env.predict_candidate(a[:14],obs,2)
            # Rank the measured physical prediction, not the policy label.
            forces,secure=env.finger_contacts(env._copy)
            active=list(env.active)
            if env.phase in ("approach","engage","close"):
                err=obs["targets"][active]-env.tip_positions(env._copy)[active]
                p["score"]=float(np.sum(err*err))+.001*float(np.sum(a[:14]**2))
                if reference_rotation is not None:
                    rot=env.tip_rotations(env._copy)[active]
                    p["score"]+=.002*float(np.sum((rot-reference_rotation[active])**2))
            if env.phase in ("close","lift","carry","lower","pull"):
                p["score"]+=.008*sum(not secure[i] for i in active)
            if env.phase in ("release","retreat"):
                p["score"]+=.0002*float(forces[active].sum())
            if clearance_margin and env.phase in ("approach","engage") and env.task!="button":
                from .prism_geometry import finger_table_distance
                distance=finger_table_distance(env,env._copy);p["finger_table_distance_m"]=distance
                p["score"]+=.002*(max(0.,.012-distance)/.012)**2
            p["predicted_secure"]=secure.tolist()
            records.append(dict(name=name,**p));actions.append(a)
    finally:env.manual_fingers=original
    allowed=[i for i,r in enumerate(records) if not r["contact"]]
    if not allowed:return None,"all candidates predict table contact",records
    i=min(allowed,key=lambda j:records[j]["score"])
    probes=[j for j in allowed if records[j]["name"].startswith("probe ")]
    if explore and probes:
        j=min(probes,key=lambda j:records[j]["score"])
        if records[j]["score"]<=records[i]["score"]+probe_slack:i=j
    return actions[i],records[i]["name"],records

def progress_error(env,o):
    """Physical phase progress proxy; smaller is better, measured at control rate."""
    active=list(env.active)
    err=float(np.max(np.linalg.norm(o["tips"][active]-o["targets"][active],axis=1)))
    if env.phase in ("close","lift","carry","lower","pull"):
        err+=.04*sum(not o["secure_grasp"][i] for i in active)
    if env.phase=="lift":
        err+=max(max(0.,.045-(env.position(n)[2]-env.start[n][2])) for n in env.objects.values())
    if env.phase=="release":err+=.001*float(o["finger_force"][active].sum())
    if env.phase=="press":err+=max(0.,.016-float(env.data.qpos[env.button_id]))
    if env.phase=="pull":err+=max(0.,.055-float(env.data.qpos[env.drawer_id]))
    return err

def probes(env,o,base,ref=None):
    """Local bounded alternatives; all candidates are subsequently physics-checked."""
    from .assist import with_targets
    active=list(env.active)
    if env.phase not in ("approach","engage","close","lift","carry","lower","pull","press"):return []
    fingers=(ref if ref is not None else base)[14:].copy()
    result=[]
    rot=env.tip_rotations()
    for axis,sign in ((1,-1),(1,1),(2,1),(0,-1)):
        target=o["tips"].copy();target[active,axis]+=.012*sign
        obs=with_targets(o,target);obs["orientation"]=rot;obs["orientation_arms"]=env.active
        result.append((f"probe translation {axis}:{sign}",np.r_[env.pose_action(obs),fingers]))
    for sign in (-1,1):
        theta=np.deg2rad(12*sign);R=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
        want=rot.copy()
        for i in active:want[i]=R@want[i]
        obs=with_targets(o,o["tips"].copy());obs["orientation"]=want;obs["orientation_arms"]=env.active
        result.append((f"probe pitch {sign}",np.r_[env.pose_action(obs),fingers]))
    if env.phase=="close":
        open_fingers=env.finger_targets(np.zeros(2)).ravel()
        result.append(("probe partial closure",np.r_[np.zeros(14),.8*fingers+.2*open_fingers]))
        result.append(("probe close from measured pose",np.r_[np.zeros(14),fingers]))
    return result
