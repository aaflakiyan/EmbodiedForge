"""Explicit held-out perturbations. No object teleportation after scene reset."""
SCENARIOS={
 "nominal":dict(height_delta=0.,xy=(0.,0.),friction=1.,payload=1.),
 "higher":dict(height_delta=.04,xy=(0.,0.),friction=1.,payload=1.),
 "lower":dict(height_delta=-.04,xy=(0.,0.),friction=1.,payload=1.),
 "shifted":dict(height_delta=0.,xy=(.025,.02),friction=1.,payload=1.),
 "low_friction":dict(height_delta=0.,xy=(0.,0.),friction=.50,payload=1.),
 "heavier":dict(height_delta=0.,xy=(0.,0.),friction=1.,payload=1.75),
}
def scenario(task,height,name):
    if name not in SCENARIOS:raise ValueError("Unknown scenario")
    d=SCENARIOS[name].copy()
    if task in ("button","drawer") and name=="heavier":raise ValueError("Payload test is for free-object tasks")
    h=height+d["height_delta"]
    if not .70<=h<=.94:raise ValueError("Scenario height outside environment bounds")
    return h,d
