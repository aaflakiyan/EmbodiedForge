"""Readable report from actual recorded session data; no synthetic outcomes."""
import json
from pathlib import Path
from html import escape
def write(out):
    out=Path(out);r=json.loads((out/"session.json").read_text(encoding="utf-8"))
    h='<html><meta charset="utf-8"><title>EmbodiedForge session evidence</title><style>body{font:16px system-ui;max-width:1060px;margin:32px auto;padding:12px;color:#172637}table{border-collapse:collapse;width:100%}th,td{padding:9px;text-align:left;border-bottom:1px solid #ddd}pre{white-space:pre-wrap}h2{margin-top:28px}</style><h1>EmbodiedForge · Autonomous teacher</h1>'
    h+='<p>'+escape(str(r.get("contract")))+"</p><h2>Status</h2><p>"+escape(r["stage"]+" — "+r["message"])+"</p>"
    for key in ("practice","evaluation"):
        h+="<h2>"+key.title()+"</h2><table><tr><th>Seed</th><th>Method</th><th>Success</th><th>Phase</th><th>Steps</th><th>Human steps</th><th>Outcome</th></tr>"
        for row in r[key]:
            h+="<tr>"+"".join("<td>"+escape(str(row.get(k,"")))+"</td>" for k in ("seed","method","success","phase","steps","human_steps","reason"))+"</tr>"
        h+="</table>"
    h+="<h2>Phase competency (practice only)</h2><table><tr><th>Phase</th><th>Autonomous</th><th>Human-assisted</th><th>Status</th></tr>"
    for s in r.get("competency",[]):
        h+="<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in (s["phase"],str(s["successes"])+"/"+str(s["attempts"]),str(s["assisted_successes"])+"/"+str(s["assisted_attempts"]),s["status"]))+"</tr>"
    h+="</table><p>Unreached phases are not failures. These are supervisor-confirmed phase transitions, not independent guarantees of mastery. Trained phase models: "+escape(", ".join(r.get("trained_phases",[])))+"</p>"
    h+="<h2>Human demonstration review</h2><table><tr><th>Recording</th><th>Decision</th><th>Selected phases</th><th>Full-task training</th></tr>"
    for row in r.get("practice",[]):
        review=row.get("review",{});selected=set(review.get("selected",[]))
        h+="<tr>"+"".join("<td>"+escape(str(v))+"</td>" for v in (row.get("data"),review.get("status"),", ".join(s["phase"] for s in row.get("skills",[]) if s.get("id") in selected),review.get("full_training",False)))+"</tr>"
    h+="</table><p>Rejected human data is excluded from both training heads. Pending attempts are not eligible for training.</p>"
    for k in ("capability","model_validation","verification","help_request","reused_skill"):
        h+="<h2>"+k.replace("_"," ").title()+"</h2><pre>"+escape(json.dumps(r.get(k),indent=2))+"</pre>"
    h+="<p>Evaluation is held out from training. Hybrid qualification is a finite configured trial result, not proof of superiority. Camera overlays are diagnostic; object geometry is privileged in this prototype.</p></html>"
    path=out/"report.html";path.write_text(h,encoding="utf-8");return path
