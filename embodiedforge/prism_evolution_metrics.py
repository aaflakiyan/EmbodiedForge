"""Policy-independent, conservative experiment decisions; no MuJoCo dependency."""
from collections import Counter

def pairs(rows):
    result={}
    for r in rows:
        key=(r["condition"],r["seed"])
        if key in result:raise ValueError("Duplicate scenario/seed")
        result[key]=r
    return result

def summarize(rows):
    return dict(trials=len(rows),successes=sum(bool(r["success"]) for r in rows),
        contacts=sum(any(t.get("contact",False) for t in r["trace"]) for r in rows),
        blocked=sum(any(t.get("blocked",False) for t in r["trace"]) for r in rows),
        verified_phases=sum(len(r["verified_segments"]) for r in rows),
        failures=dict(Counter(r["phase"] for r in rows if not r["success"])),
        prediction_calls=sum(r["prediction_calls"] for r in rows),
        control_steps=sum(r["steps"] for r in rows),
        rollout_wall_seconds=sum(r["wall_seconds"] for r in rows))

def gate(base,other):
    """Conservative paired gate, not a statistical significance test."""
    b,c=pairs(base),pairs(other)
    if not b or b.keys()!=c.keys():raise ValueError("Unmatched experiment")
    for k in b:
        if b[k]["success"] and not c[k]["success"]:return False,"Regressed on a matched successful trial"
        if any(t.get("contact",False) for t in c[k]["trace"]) and not any(t.get("contact",False) for t in b[k]["trace"]):
            return False,"New observed table contact"
    sb,sc=summarize(base),summarize(other)
    if sc["successes"]>sb["successes"]:return True,"More verified successes with no paired regression"
    good=[k for k in b if b[k]["success"] and c[k]["success"]]
    if not good:return False,"No verified success; no efficiency promotion"
    calls0=sum(b[k]["prediction_calls"] for k in good);calls1=sum(c[k]["prediction_calls"] for k in good)
    steps0=sum(b[k]["steps"] for k in good);steps1=sum(c[k]["steps"] for k in good)
    if calls0>0 and calls1<=.8*calls0 and steps1<=1.1*steps0:
        return True,"Same observed success, at least 20% fewer predictions and <=10% extra control steps on successful pairs"
    return False,"No verified improvement under promotion rule"

def rank(rows):
    s=summarize(rows)
    return (s["successes"],-s["contacts"],s["verified_phases"],-s["blocked"],-s["prediction_calls"],-s["control_steps"])
