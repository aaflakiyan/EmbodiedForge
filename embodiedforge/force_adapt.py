"""Hidden-stiffness contact regulation experiment.

The environment exposes an instrumented plunger displacement and pad normal force.
The controller never reads true spring stiffness. Contact supervisor still uses
simulated mechanism geometry for initial approach; this is not a vision benchmark.
"""
import numpy as np
from .manipulation import ContactEnv,RAD
from .assist import with_targets

STRATEGIES=("nominal","feedback","adaptive")
class ForceRegulator:
    def __init__(self,strategy,target=2.0):
        if strategy not in STRATEGIES:raise ValueError(strategy)
        self.strategy=strategy;self.target=float(target)
        self.k=140.;self.p=25000.;self.offset=0.;self.samples=0
        self.command_depth=.006 if strategy!="nominal" else self.target/140.
        self.filtered=0.;self.last_travel=None
        self.last_force=None;self.residual=0.
    def update(self,force,travel):
        # Force is measured pad normal load; travel is an instrumented displacement.
        # Fit the local force/travel slope from changes, reducing bias from gravity.
        f=float(force);x=float(travel)
        self.filtered=.65*self.filtered+.35*f
        if self.last_travel is not None:
            dx=x-self.last_travel;df=self.filtered-self.last_force
            if abs(dx)>.0002 and self.filtered>.10:
                self.residual=df-self.k*dx
                p=self.p/.995;g=p*dx/(.025+p*dx*dx)
                self.k=float(np.clip(self.k+g*self.residual,40.,800.))
                self.p=(1-g*dx)*p;self.samples+=1
        self.last_travel=x;self.last_force=self.filtered
        if self.strategy!="nominal":
            gain=.00065 if self.strategy=="feedback" else .22/max(self.k,40.)
            self.command_depth=float(np.clip(self.command_depth+np.clip(gain*(self.target-self.filtered),-.001,.001),0.,.024))
        return self.command_depth

class ForceEnv(ContactEnv):
    def reset_force(self,height,seed,stiffness):
        # Environment side only. The regulator receives no stiffness label.
        self.force_mode=False
        jid=self.model.joint("button_joint").id
        self.model.jnt_stiffness[jid]=float(stiffness)
        self.reset_task("button",height,seed)
        self.force_mode=True
        self.reference=self.position("plunger")[2]+.012+RAD
        self.force_streak=0;self.peak_force=0.;self.contact_steps=0
        self.force_trace=[]
        return self.obs
    def change_stiffness(self,value):
        """Exogenous intervention, retaining arm state and regulator history."""
        value=float(value)
        if not 60<=value<=500:raise ValueError("Stiffness outside 60–500 N/m")
        self.model.jnt_stiffness[self.model.joint("button_joint").id]=value
        self.force_streak=0;self.done=False
        self.events.append({"step":self.step_count,"event":"hidden_stiffness_change"})

    def force_step(self,reg):
        o=self.obs
        # Reuse the independently verified button approach before starting regulation.
        if self.phase=="approach":
            a=self.pose_action(o);o,_=self.step_task(a)
            self.done=False
            return o
        self.phase="regulate"
        f=float(o["force"][0]);x=float(self.data.qpos[self.button_id])
        depth=reg.update(f,x)
        t=o["targets"].copy()
        t[0,2]=self.reference-depth
        action=self.pose_action(with_targets(o,t))
        o,hit=self.step_task(action)
        f=float(o["force"][0]);x=float(self.data.qpos[self.button_id])
        self.peak_force=max(self.peak_force,f)
        self.contact_steps+=1
        self.force_streak=self.force_streak+1 if abs(f-reg.target)<=.35 and o["contact"][0] else 0
        self.done=bool(self.force_streak>=12 and not self.failure)
        if f>8.:self.failure="Force exceeded 8 N simulation limit";self.done=False
        self.force_trace.append(dict(step=self.step_count,force_n=f,travel_m=x,command_depth_m=depth,
            estimated_stiffness=reg.k,estimate_samples=reg.samples,residual=reg.residual))
        # Diagnostic overlay shows the commanded target, not the original press target.
        self.obs=with_targets(o,t)
        return self.obs
