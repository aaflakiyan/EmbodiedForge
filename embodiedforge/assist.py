"""Guarded Cartesian jogging and bounded task recovery."""
from collections import deque
import numpy as np
from .policies import classical
from .suite import choose_action

def with_targets(obs,targets):
    o=dict(obs)
    o["targets"]=np.asarray(targets,float).copy()
    o["valid"]=True
    o["features"]=np.concatenate([o["q"],o["dq"],o["tips"].ravel(),o["targets"].ravel(),
        (o["targets"]-o["tips"]).ravel(),[1.]]).astype(np.float32)
    return o

def jog_action(env,obs,targets):
    o=with_targets(obs,targets)
    a=classical(env,o)
    a=a*min(1.,.035/max(np.max(np.abs(a)),1e-9))
    result=env.predict_candidate(a,o,3)
    return a,{"selected":"manual Cartesian jog","scores":[{"name":"jog",**result}],"blocked":result["contact"]}

class Recovery:
    PROFILES=((.20,.030,.078),(.24,.045,.090),(.17,.018,.070))
    def __init__(self):
        self.attempts=0
        self.active=False
        self.window=deque(maxlen=30)
        self.key=None
        self.remaining=0
        self.lift=None
        self.reason="Not requested"

    def stall(self,env,obs):
        if env.done or env.requested_height is not None:return False
        key=(env.index,env.stage)
        if self.key!=key:self.key=key;self.window.clear()
        metric=float(env.error()) if env.task=="push" and env.stage=="push" else float(np.max(np.linalg.norm(obs["tips"]-obs["targets"],axis=1)))
        self.window.append(metric)
        return len(self.window)==30 and min(list(self.window)[-10:])>=min(list(self.window)[:10])-.003

    def start(self,env,obs,reason):
        if env.contact() or env.failure in ("Robot–table contact","Block fell"):
            self.reason="Physical contact or fallen block: reset required";return False
        if env.done:
            self.reason="Task already complete";return False
        if not obs["valid"]:
            self.reason="Vision unavailable: inspect cameras";return False
        if self.attempts>=3:
            self.reason="Recovery budget exhausted";return False
        self.attempts+=1;self.active=True;self.remaining=90
        self.window.clear();env.failure="";env.streak=0
        if env.task=="push":
            env.recovery_profile=self.PROFILES[self.attempts-1]
            env.stage="approach_high";env.touched=False
            self.lift=None;env.obs=env.observe()
            self.reason=f"Attempt {self.attempts}: alternate approach clearance and standoff"
        else:
            self.lift=obs["tips"].copy()
            self.lift[:,2]=np.maximum(self.lift[:,2]+.045,env.height+.18)
            self.lift[:,2]=np.minimum(self.lift[:,2],env.height+.30)
            self.lift_steps=8
            self.reason=f"Attempt {self.attempts}: retreat then return to original targets"
        env.events.append({"step":env.step_count,"event":"recovery","attempt":self.attempts,"reason":reason,"strategy":self.reason})
        return True

    def action(self,env,obs,config,models):
        if not self.active:return choose_action(env,obs,config,models)
        o=obs
        if self.lift is not None and self.lift_steps>0:
            o=with_targets(obs,self.lift);self.lift_steps-=1
        c={"sources":["pose"],"strategy":"predict","horizon":3,"guard":True}
        a,info=choose_action(env,o,c,{})
        info["selected"]="recovery "+info["selected"]
        self.remaining-=1
        return a,info
