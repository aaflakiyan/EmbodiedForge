"""Bounded policy-side configuration. Defaults reproduce the existing adaptive controller."""
from dataclasses import dataclass,asdict,replace

@dataclass(frozen=True)
class Recipe:
    profile:int=0
    stall_intervals:int=12
    probe_slack:float=.0009
    fast_clearance:bool=False
    def __post_init__(self):
        if type(self.profile) is not int or not 0<=self.profile<=3:raise ValueError("Invalid profile")
        if type(self.stall_intervals) is not int or not 6<=self.stall_intervals<=24:raise ValueError("Invalid stall interval")
        if not 0<=self.probe_slack<=.0018:raise ValueError("Invalid probe slack")
        if type(self.fast_clearance) is not bool:raise ValueError("Invalid fast clearance")
    def config(self):return asdict(self)

def variants(recipe,phase):
    """Small falsifiable changes, ordered by observed bottleneck, never by holdout."""
    candidates=[]
    if phase in ("clearance","approach","engage"):
        candidates.extend((("Higher clearance reduces collision or reach failure",replace(recipe,profile=1)),
                           ("Slower approach improves contact alignment",replace(recipe,profile=2))))
    if phase in ("engage","close","lift","carry","lower","pull","press"):
        candidates.extend((("Earlier local probing resolves stagnation",replace(recipe,stall_intervals=6)),
                           ("Allow a slightly wider physically checked probe score",replace(recipe,probe_slack=.0018))))
    candidates.extend((("Gate clearance alternatives after a full-horizon safe prediction",replace(recipe,fast_clearance=True)),
                       ("Object-feedback profile improves pose tracking",replace(recipe,profile=3)),
                       ("Conservative motion profile improves physical tracking",replace(recipe,profile=2)),
                       ("Higher clearance avoids table contact",replace(recipe,profile=1)),
                       ("Earlier probing resolves stagnation",replace(recipe,stall_intervals=6))))
    return [(h,r) for h,r in candidates if r!=recipe]
