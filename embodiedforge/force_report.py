"""Portable force traces and honest success counts."""
from html import escape
def report(out,rows,summary):
    colors={"nominal":"#64748b","feedback":"#2563eb","adaptive":"#0f766e"}
    html='<html><meta charset="utf-8"><title>EmbodiedForge force adaptation</title><style>body{font:16px system-ui;margin:35px auto;max-width:1000px;padding:16px;color:#172637}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}svg{width:100%;background:#f7f9fb}h2{font-size:20px}</style><h1>Hidden stiffness · contact adaptation</h1><p>Measured force on a simulated instrumented spring. Target 2 N, tolerance ±0.35 N for 12 consecutive steps. The controller does not receive the true stiffness. Qualification only, not proof of superiority or real-world safety.</p><table><tr><th>Stiffness N/m</th><th>Method</th><th>Success</th><th>Peak N</th><th>Mean steps</th></tr>'
    for r in summary:
        html+=f'<tr><td>{r["stiffness"]}</td><td>{escape(r["method"])}</td><td>{r["successes"]}/{r["n"]}</td><td>{r["peak_force"]:.2f}</td><td>{r["mean_steps"]:.1f}</td></tr>'
    html+='</table>'
    for k in sorted({r["stiffness_n_m"] for r in rows}):
        group=[r for r in rows if r["stiffness_n_m"]==k and r["trace"]]
        if not group:continue
        n=max(t["step"] for r in group for t in r["trace"]);ymax=max(3.,max(t["force_n"] for r in group for t in r["trace"]))
        x=lambda s:50+820*s/max(n,1);y=lambda f:220-190*f/ymax
        html+=f'<h2>{k:g} N/m — force traces</h2><svg viewBox="0 0 900 255"><rect x="50" y="{y(2.35)}" width="820" height="{y(1.65)-y(2.35)}" fill="#cce9df"/><path d="M50 {y(2)}H870" stroke="#0f766e" stroke-dasharray="4 4"/>'
        for r in group:
            points=" ".join(f'{x(t["step"]):.1f},{y(t["force_n"]):.1f}' for t in r["trace"])
            html+=f'<polyline fill="none" stroke="{colors[r["method"]]}" stroke-width="2" points="{points}"><title>{r["method"]}</title></polyline>'
        html+='<text x="50" y="18">Force (N)</text><text x="435" y="246">Control step</text></svg><p>'
        html+=' · '.join(f'<span style="color:{c}">{m}</span>' for m,c in colors.items())+'</p>'
    (out/"report.html").write_text(html,encoding="utf-8")
