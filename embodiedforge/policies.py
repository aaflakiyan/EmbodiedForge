"""Shared-action classical, compact ACT-style CVAE, and hybrid candidate controller."""
import numpy as np
import torch
from torch import nn
from .g1 import MAX_DELTA

def classical(env, obs):
    if not obs["valid"]:
        return np.zeros(14)
    J=env.jacobian()
    e=(obs["targets"]-obs["tips"]).ravel()
    delta=J.T @ np.linalg.solve(J@J.T + .025**2*np.eye(6), .65*e)
    return np.clip(delta,-MAX_DELTA,MAX_DELTA)

class ACT(nn.Module):
    """Small feature-conditioned ACT-style model, not the original ALOHA implementation."""
    def __init__(self, features=47, horizon=8, width=64, latent=8):
        super().__init__()
        self.horizon=horizon
        self.latent=latent
        self.state=nn.Linear(features,width)
        self.action_embed=nn.Linear(14,width)
        self.enc_pos=nn.Parameter(torch.randn(1,horizon+1,width)*.02)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,
                                              dropout=0,batch_first=True),2)
        self.posterior=nn.Linear(width,latent*2)
        self.z=nn.Linear(latent,width)
        self.queries=nn.Parameter(torch.randn(1,horizon,width)*.02)
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(width,4,width*2,
                                              dropout=0,batch_first=True),2)
        self.head=nn.Linear(width,14)
        self.register_buffer("mean",torch.zeros(features))
        self.register_buffer("std",torch.ones(features))

    def forward(self, state, expert=None, mask=None):
        token=self.state((state-self.mean)/self.std).unsqueeze(1)
        batch=state.shape[0]
        mu=logvar=None
        if expert is not None:
            seq=torch.cat((token,self.action_embed(expert)),dim=1)+self.enc_pos
            padding=torch.cat((torch.zeros(batch,1,dtype=torch.bool,device=state.device),~mask),dim=1)
            encoded=self.encoder(seq,src_key_padding_mask=padding)[:,0]
            mu,logvar=self.posterior(encoded).chunk(2,dim=-1)
            logvar=logvar.clamp(-10,5)
            latent=mu+torch.randn_like(mu)*torch.exp(.5*logvar)
        else:
            latent=torch.zeros(batch,self.latent,device=state.device)
        memory=torch.cat((token,self.z(latent).unsqueeze(1)),dim=1)
        decoded=self.decoder(self.queries.expand(batch,-1,-1),memory)
        return self.head(decoded).tanh(),mu,logvar

    @torch.no_grad()
    def action(self, obs):
        if not obs["valid"]:
            return np.zeros(14)
        state=torch.tensor(obs["features"]).unsqueeze(0)
        return self(state)[0][0,0].cpu().numpy()*MAX_DELTA

def train_act(episodes, epochs=15, seed=0, horizon=8):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    states,actions,masks=[],[],[]
    for observations, commands in episodes:
        for i,state in enumerate(observations):
            chunk=np.zeros((horizon,14),np.float32)
            n=min(horizon,len(commands)-i)
            chunk[:n]=commands[i:i+n]/MAX_DELTA
            states.append(state)
            actions.append(chunk)
            masks.append(np.arange(horizon)<n)
    if not states:
        raise RuntimeError("No expert data")
    x=torch.tensor(np.asarray(states),dtype=torch.float32)
    a=torch.tensor(np.asarray(actions),dtype=torch.float32)
    m=torch.tensor(np.asarray(masks),dtype=torch.bool)
    model=ACT(features=x.shape[1],horizon=horizon)
    model.mean.copy_(x.mean(0))
    model.std.copy_(x.std(0,unbiased=False).clamp_min(.05))
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    losses=[]
    for _ in range(epochs):
        batch_losses=[]
        for idx in torch.randperm(len(x)).split(64):
            pred,mu,logvar=model(x[idx],a[idx],m[idx])
            valid=m[idx].unsqueeze(-1)
            l1=((pred-a[idx]).abs()*valid).sum()/(valid.sum()*14)
            kl=(-.5*(1+logvar-mu.square()-logvar.exp())).mean()
            loss=l1+.01*kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            batch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(batch_losses)))
    return model.eval(),losses

def hybrid(env, obs, learned):
    if not obs["valid"]:
        return np.zeros(14),"no_vision"
    a=learned.action(obs)
    b=classical(env,obs)
    J=env.jacobian()
    e=(obs["targets"]-obs["tips"]).ravel()
    candidates=[("act",a),("blend",.5*a+.5*b),("classical",b)]
    limits=env.model.jnt_range[env.joints]
    def score(item):
        delta=np.clip(obs["q"]+item[1],limits[:,0],limits[:,1])-obs["q"]
        # First-order local body-model prediction, not a learned world model.
        return np.linalg.norm(e-J@delta)**2+.001*np.linalg.norm(delta)**2
    name,action=min(candidates,key=score)
    return action,name
