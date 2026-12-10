"""Policy-only search settings: never change the environmental phase targets."""
from dataclasses import dataclass,asdict,replace
import math

@dataclass(frozen=True)
class Recipe:
    arm_scale:float=1.
    approach_lift_m:float=0.
    wrist_pitch_deg:float=0.
    stall_intervals:int=12
    probe_slack:float=.0009
    fast_clearance:bool=False
    def __post_init__(self):
        if not .6<=self.arm_scale<=1.:raise ValueError("Invalid arm scale")
        if not 0<=self.approach_lift_m<=.05:raise ValueError("Invalid approach lift")
        if not -15<=self.wrist_pitch_deg<=15:raise ValueError("Invalid wrist pitch")
        if type(self.stall_intervals) is not int or not 6<=self.stall_intervals<=24:raise ValueError("Invalid stall interval")
        if not 0<=self.probe_slack<=.0018:raise ValueError("Invalid probe slack")
        if type(self.fast_clearance) is not bool:raise ValueError("Invalid fast clearance")
    def config(self):return asdict(self)

def variants(recipe,phase):
    """Small falsifiable changes, ordered by observed bottleneck, never by holdout."""
    candidates=[]
    if phase in ("approach","engage"):
        candidates.extend((("A raised approach waypoint reduces table interference",replace(recipe,approach_lift_m=.035)),
                           ("Slower arm motion improves tracking",replace(recipe,arm_scale=.7)),
                           ("A small wrist pitch improves hand alignment",replace(recipe,wrist_pitch_deg=12.))))
    if phase in ("engage","close","lift","carry","lower","pull","press"):
        candidates.extend((("Earlier local probing resolves stagnation",replace(recipe,stall_intervals=6)),
                           ("Alternative wrist pitch improves contact geometry",replace(recipe,wrist_pitch_deg=-12.)),
                           ("Allow a slightly wider physically checked probe score",replace(recipe,probe_slack=.0018))))
    candidates.extend((("Gate clearance alternatives after a full-horizon safe prediction",replace(recipe,fast_clearance=True)),
                       ("Conservative motor commands improve tracking",replace(recipe,arm_scale=.8)),
                       ("A raised intermediate waypoint improves approach",replace(recipe,approach_lift_m=.02)),
                       ("Earlier probing resolves stagnation",replace(recipe,stall_intervals=6))))
    return [(h,r) for h,r in candidates if r!=recipe]
