"""Reproducible training and evaluation jobs for the desktop laboratory.
Run in a separate process so simulation rendering and GUI stay responsive.
"""
import argparse
import csv
import json
from pathlib import Path
import time
from collections import Counter
import numpy as np
import torch
from torch import nn
from .g1 import G1Env, MAX_DELTA, RATE
from .policies import ACT, classical, hybrid

METHODS = ("bc", "act", "diffusion")
HORIZON = 8

def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data)), flush=True)

class BC(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(47,128),nn.SiLU(),nn.Linear(128,128),
                                 nn.SiLU(),nn.Linear(128,14),nn.Tanh())
        self.register_buffer("mean",torch.zeros(47))
        self.register_buffer("std",torch.ones(47))
    def forward(self,x):
        return self.net((x-self.mean)/self.std)
    @torch.no_grad()
    def action(self,obs):
        if not obs["valid"]: return np.zeros(14)
        return self(torch.from_numpy(obs["features"])[None])[0].numpy()*MAX_DELTA

class Diffusion(nn.Module):
    """Compact conditional DDPM over 8x14 action chunks; MLP denoiser."""
    def __init__(self, steps=20):
        super().__init__()
        self.steps=steps
        self.register_buffer("mean",torch.zeros(47))
        self.register_buffer("std",torch.ones(47))
        beta=torch.linspace(.0001,.25,steps)
        self.register_buffer("beta",beta)
        self.register_buffer("alpha_bar",torch.cumprod(1-beta,0))
        self.net=nn.Sequential(nn.Linear(47+HORIZON*14+steps,256),nn.SiLU(),
                               nn.Linear(256,256),nn.SiLU(),nn.Linear(256,HORIZON*14))
        self.generator=torch.Generator().manual_seed(0)
    def forward(self,x,a,t):
        tvec=torch.nn.functional.one_hot(t,self.steps).float()
        return self.net(torch.cat(((x-self.mean)/self.std,a.flatten(1),tvec),1)).reshape(-1,HORIZON,14)
    def reset_rng(self,seed):
        self.generator.manual_seed(int(seed))
    @torch.no_grad()
    def action(self,obs):
        if not obs["valid"]: return np.zeros(14)
        x=torch.from_numpy(obs["features"])[None]
        a=torch.randn((1,HORIZON,14),generator=self.generator)
        for k in reversed(range(self.steps)):
            t=torch.tensor([k])
            ab=self.alpha_bar[k]
            beta=self.beta[k]
            eps=self(x,a,t)
            prev=self.alpha_bar[k-1] if k else torch.tensor(1.)
            mean=(a-beta*eps/torch.sqrt(1-ab))/torch.sqrt(1-beta)
            if k:
                var=beta*(1-prev)/(1-ab)
                a=mean+torch.sqrt(var)*torch.randn(a.shape,generator=self.generator)
            else: a=mean
        return a[0,0].clamp(-1,1).numpy()*MAX_DELTA

def build_model(method):
    return {"bc":BC,"act":ACT,"diffusion":Diffusion}[method]()

def save_model(path, method, model, config):
    path=Path(path)
    tmp=path.with_suffix(".tmp")
    torch.save({"method":method,"state_dict":model.state_dict(),"config":config},tmp)
    tmp.replace(path)

def load_model(path):
    payload=torch.load(Path(path),map_location="cpu",weights_only=True)
    if "method" in payload:
        method=payload["method"]
        model=build_model(method)
        model.load_state_dict(payload["state_dict"])
    else:
        method="act"
        model=ACT()
        model.load_state_dict(payload)
    return method,model.eval()

def make_samples(episodes):
    states,actions,masks=[],[],[]
    for observations,commands in episodes:
        for i,state in enumerate(observations):
            n=min(HORIZON,len(commands)-i)
            if not n: continue
            chunk=np.zeros((HORIZON,14),np.float32)
            chunk[:n]=commands[i:i+n]/MAX_DELTA
            states.append(state); actions.append(chunk)
            masks.append(np.arange(HORIZON)<n)
    if not states: raise ValueError("No valid demonstration samples")
    return (torch.tensor(np.asarray(states),dtype=torch.float32),
            torch.tensor(np.asarray(actions),dtype=torch.float32),
            torch.tensor(np.asarray(masks),dtype=torch.bool))

def train_model(method,episodes,epochs,lr,seed=0,batch_size=64,progress=None):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x,a,m=make_samples(episodes)
    model=build_model(method)
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0,unbiased=False).clamp_min(.05))
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    losses=[]
    for epoch in range(epochs):
        total=0.; count=0
        for idx in torch.randperm(len(x)).split(batch_size):
            xb,ab,mb=x[idx],a[idx],m[idx]
            valid=mb.unsqueeze(-1)
            if method=="bc":
                loss=(model(xb)-ab[:,0]).abs().mean()
            elif method=="act":
                pred,mu,lv=model(xb,ab,mb)
                loss=((pred-ab).abs()*valid).sum()/(valid.sum()*14)
                loss=loss+.01*(-.5*(1+lv-mu.square()-lv.exp())).mean()
            else:
                t=torch.randint(0,model.steps,(len(idx),))
                alpha=model.alpha_bar[t,None,None]
                noise=torch.randn_like(ab)
                noisy=alpha.sqrt()*ab+(1-alpha).sqrt()*noise
                # Padded steps are masked in the loss; noise still conditions the MLP.
                pred=model(xb,noisy,t)
                loss=((pred-noise).square()*valid).sum()/(valid.sum()*14)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=float(loss.detach())*len(idx); count+=len(idx)
        losses.append(total/count)
        if progress: progress(epoch+1,losses[-1])
    return model.eval(),losses

def policy_action(env,obs,method,model=None):
    if method=="classical": return classical(env,obs),"classical"
    if model is None: raise ValueError("Load a trained policy first")
    if method=="hybrid": return hybrid(env,obs,model)
    return model.action(obs),method

def episode(env,height,seed,method,model,steps):
    obs=env.reset(height,seed)
    if model is not None and hasattr(model,"reset_rng"): model.reset_rng(seed)
    states,actions,latencies=[],[],[]
    choices=Counter()
    stable=0; touched=env.contact(); missing=0
    for _ in range(steps):
        if touched: break
        start=time.perf_counter()
        action,choice=policy_action(env,obs,method,model)
        latencies.append((time.perf_counter()-start)*1000)
        choices[choice]+=1
        states.append(obs["features"]);actions.append(action)
        obs,touched=env.step(action)
        missing+=int(not obs["valid"])
        stable=stable+1 if np.max(env.truth_error())<.045 else 0
        if stable>=3: break
    err=env.truth_error()
    result=dict(method=method,height_m=height,seed=seed,success=int(stable>=3 and not touched),
                table_contact=int(touched),left_error_m=float(err[0]),right_error_m=float(err[1]),
                steps=len(actions),missing_vision_steps=missing,
                p95_ms=float(np.percentile(latencies,95)) if latencies else None,
                choices=dict(choices))
    return result,(np.asarray(states,dtype=np.float32).reshape(-1,47),
                   np.asarray(actions,dtype=np.float32).reshape(-1,14))

def run(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (args.out/"config.json").write_text(json.dumps(cfg,indent=2))
    env=G1Env()
    try:
        models={}
        if args.mode=="train":
            episodes=[]; expert=[]
            for i in range(args.demos):
                height=args.train_heights[i%len(args.train_heights)]
                row,data=episode(env,height,i,"classical",None,args.steps)
                expert.append(row)
                if len(data[0]) and (row["success"] or not args.success_only):
                    episodes.append(data)
                emit("demo",done=i+1,total=args.demos,successes=sum(x["success"] for x in expert),
                     accepted=len(episodes),error=max(row["left_error_m"],row["right_error_m"]))
            (args.out/"expert_trials.json").write_text(json.dumps(expert,indent=2))
            np.savez_compressed(args.out/"dataset.npz",**{
                f"{name}_{i}":value for i,ep in enumerate(episodes)
                for name,value in zip(("observations","actions"),ep)})
            if not episodes:
                raise RuntimeError("No accepted expert rollouts. Increase the episode horizon or inspect classical control.")
            if not any(r["success"] for r in expert):
                emit("warning",message="No expert trial reached the success threshold. Training on incomplete examples; inspect the classical controller.")
            for method in args.methods:
                model,losses=train_model(method,episodes,args.epochs,args.lr,args.seed,args.batch_size,
                    lambda n,loss:emit("epoch",method=method,done=n,total=args.epochs,loss=loss))
                path=args.out/(method+".pt")
                save_model(path,method,model,cfg)
                (args.out/(method+"_loss.json")).write_text(json.dumps(losses))
                models[method]=model
                emit("checkpoint",method=method,path=str(path.resolve()))
        else:
            for path in args.checkpoints:
                method,model=load_model(path); models[method]=model
            if not models: emit("info",message="No checkpoints supplied: evaluating classical expert only")
        if not args.evaluate: return
        # Use one held-out seed per scenario for all methods. Hybrid uses chosen learned base.
        hybrid_base=args.hybrid_base if args.hybrid_base in models else None
        if hybrid_base: emit("info",message="Hybrid base: "+hybrid_base)
        else: emit("info",message="Hybrid omitted: selected learned base not loaded")
        methods=[("classical",None)]+list(models.items())
        if hybrid_base: methods.append(("hybrid",models[hybrid_base]))
        total=len(args.test_heights)*args.trials*len(methods)
        rows=[]
        with (args.out/"trials.csv").open("w",newline="") as f:
            writer=None
            for h in args.test_heights:
                for i in range(args.trials):
                    for method,model in methods:
                        row,_=episode(env,h,10000+i,method,model,args.steps)
                        rows.append(row)
                        if writer is None:
                            writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                        writer.writerow(row);f.flush()
                        emit("trial",done=len(rows),total=total,**row)
        summary=[]
        for h in args.test_heights:
            for method,_ in methods:
                subset=[r for r in rows if r["height_m"]==h and r["method"]==method]
                summary.append(dict(height_m=h,method=method,trials=len(subset),
                                    success_rate=float(np.mean([r["success"] for r in subset])),
                                    mean_error_m=float(np.mean([max(r["left_error_m"],r["right_error_m"]) for r in subset])),
                                    contacts=sum(r["table_contact"] for r in subset)))
        (args.out/"summary.json").write_text(json.dumps(summary,indent=2))
        emit("summary",rows=summary,path=str(args.out.resolve()))
    finally: env.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("train","evaluate"),default="train")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--methods",nargs="+",choices=METHODS,default=["act"])
    p.add_argument("--checkpoints",nargs="*",type=Path,default=[])
    p.add_argument("--demos",type=int,default=40)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--trials",type=int,default=5)
    p.add_argument("--train-heights",type=float,nargs="+",default=[.80])
    p.add_argument("--test-heights",type=float,nargs="+",default=[.70,.75,.80,.85,.90])
    p.add_argument("--hybrid-base",choices=METHODS,default="act")
    p.add_argument("--success-only",action="store_true")
    p.add_argument("--evaluate",action="store_true")
    a=p.parse_args()
    if min(a.demos,a.epochs,a.batch_size,a.steps,a.trials)<1 or not 0<a.lr<=1:
        p.error("invalid training configuration")
    if any(not .60<=h<=1.02 for h in a.train_heights+a.test_heights): p.error("height range .60–1.02 m")
    if a.mode=="evaluate": a.evaluate=True
    run(a)
    emit("finished",path=str(a.out.resolve()))

if __name__=="__main__": main()
