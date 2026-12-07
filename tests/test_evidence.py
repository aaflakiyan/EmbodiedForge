from embodiedforge.evidence import write_report
def test_report(tmp_path):
    row={"task":"reach","height_m":.8,"disturbance":"height","method":"classical","seed":1,"events":[{"event":"geometry","step":1}],"trace":[{"step":1,"error_m":.12},{"step":2,"error_m":.06}]}
    summary=[dict(task="reach",height_m=.8,disturbance="height",method="classical",successes=1,n=1,interventions=1,contacts=0,mean_error_m=.06,mean_recovery_steps=2.)]
    write_report(tmp_path,[row],summary,{"protocol":"test"})
    html=(tmp_path/"report.html").read_text()
    assert "Intervention" in html and "1/1" in html and "0.10" in html and "<polyline" in html
