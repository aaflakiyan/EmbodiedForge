"""Standalone, dependency-free HTML evidence report from measured rollouts."""
from pathlib import Path
from html import escape
import json

COLORS={"classical":"#64748b","predictive":"#0f766e","bc":"#a16207","act":"#2563eb","diffusion":"#7c3aed","hybrid":"#dc2626"}
def chart(rows,title):
    traces=[r for r in rows if r.get("trace")]
    if not traces:return "<p>No valid trajectory samples.</p>"
    W,H=900,250;L,T,R,B=62,20,20,48
    max_x=max(1,max(t["step"] for r in traces for t in r["trace"]))
    max_y=max(.05,max(t["error_m"] for r in traces for t in r["trace"]))*1.05
    x=lambda n:L+(W-L-R)*n/max_x
    y=lambda v:T+(H-T-B)*(1-v/max_y)
    svg=[f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}">']
    for i in range(5):
        val=max_y*i/4;yy=y(val)
        svg.append(f'<path d="M{L} {yy}H{W-R}" stroke="#dce4ed"/><text x="{L-8}" y="{yy+4}" text-anchor="end">{val*100:.1f}</text>')
    svg.append(f'<text x="{L}" y="12">Error (cm)</text><text x="{W/2}" y="{H-5}" text-anchor="middle">Control step (20 Hz)</text>')
    for i in range(6):
        v=max_x*i/5;xx=x(v);svg.append(f'<text x="{xx}" y="{H-27}" text-anchor="middle">{v:.0f}</text>')
    for r in traces:
        pts=" ".join(f'{x(t["step"]):.2f},{y(t["error_m"]):.2f}' for t in r["trace"])
        c=COLORS.get(r["method"],"#334155")
        svg.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="2" fill="none" opacity=".78"><title>{escape(r["method"])} seed {r["seed"]}</title></polyline>')
    interventions=sorted({e["step"] for r in traces for e in r["events"] if e["event"] in ("geometry","push_goal","retask")})
    for v in interventions:
        xx=x(v);svg.append(f'<path d="M{xx} {T}V{H-B}" stroke="#334155" stroke-dasharray="5 4"/><text x="{min(xx+5,W-100)}" y="{T+12}">Intervention</text>')
    svg.append("</svg>")
    keys=list(dict.fromkeys(r["method"] for r in traces))
    legend="".join(f'<span class="legend" style="--c:{COLORS.get(k,"#334155")}">{escape(k)}</span>' for k in keys)
    return '<div class="legendrow">'+legend+'</div>'+''.join(svg)
def write_report(out,rows,summary,config):
    out=Path(out)
    groups={}
    for r in rows:groups.setdefault((r["task"],r["height_m"],r["disturbance"]),[]).append(r)
    sections=[]
    for (task,h,dist),group in groups.items():
        title=f"{task.title()} · initial height {h:.2f} m · {dist}"
        if dist=="retask":
            sections.append(f"<h2>{escape(title)}</h2><p>Task changes also change the error definition; inspect separate raw phases rather than a combined curve.</p>")
            continue
        sections.append(f"<h2>{escape(title)}</h2>"+chart(group,title))
    table=[]
    for d in summary:
        rec=d["mean_recovery_steps"]
        table.append("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in (d["task"],f'{d["height_m"]:.2f}',d["disturbance"],d["method"],f'{d["successes"]}/{d["n"]}',d["interventions"],d["contacts"],f'{d["mean_error_m"]*100:.1f}',"—" if rec is None else f'{rec/20:.2f}'))+"</tr>")
    html="""<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>EmbodiedForge v2 evidence</title><style>
    body{font:16px system-ui,sans-serif;background:#f2f5f8;color:#172637;margin:0}main{max-width:1140px;margin:auto;padding:36px}h1{font-size:32px;margin:0 0 8px}h2{font-size:20px;margin-top:32px}.note{padding:15px;background:white;border-left:4px solid #0f766e}table{border-collapse:collapse;width:100%;background:white;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4ed}th{background:#e2e8f0}svg{width:100%;background:white;font:12px system-ui}svg text{fill:#526579}.legendrow{display:flex;gap:16px;flex-wrap:wrap}.legend:before{content:"";display:inline-block;width:13px;height:5px;background:var(--c);margin-right:6px;vertical-align:middle}pre{white-space:pre-wrap} </style><main>
    <h1>EmbodiedForge · Live adaptation evidence</h1><p>Measured MuJoCo rollouts, not illustrative success rates.</p>
    <p class="note">Qualification only: small samples, fixed pelvis, simulated wrist pushers, exact simulator-state prediction. Hybrid vs predictive-only isolates the added learned candidate. Success and collision counts matter more than training loss. Conditional mean recovery excludes failures; inspect intervention coverage.</p>
    <h2>Outcomes</h2><table><thead><tr><th>Task</th><th>Height m</th><th>Change</th><th>Policy</th><th>Success</th><th>Applied</th><th>Contact</th><th>Mean final error cm</th><th>Recovery s</th></tr></thead><tbody>"""
    html+="".join(table)+"</tbody></table>"+"".join(sections)
    html+="<h2>Protocol</h2><pre>"+escape(json.dumps(config,indent=2))+"</pre><p>Raw per-step evidence: trials.jsonl. Reach and push errors are different physical quantities; do not pool them.</p></main></html>"
    (out/"report.html").write_text(html,encoding="utf-8")
