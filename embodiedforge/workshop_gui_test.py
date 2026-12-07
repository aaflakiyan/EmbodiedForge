"""Exercise original manual and PRISM panels in a genuinely docked workshop."""
def check_gui(app):
    e=app.workshop;v=app.env;n=app.native
    with n.guard():
        e.select("pick_right")
        for _ in range(14500):
            e.step()
            if e.stage=="docked" or e.fallen or e.stage=="idle":break
        assert e.stage=="docked" and not e.fallen,e.status
        v.activate("pick_right")
    app.instruction.set("pick_right");app.attempts.set("3");app.steps.set("100");app.epochs.set("1");app.trials.set("1");app.reuse.set(False)
    app.start();app.pause();assert app.session and app.session.env is v
    with n.guard():
        for _ in range(80):
            app.session.advance()
            if v.phase=="approach":break
    assert v.phase=="approach",v.phase
    app.take_human();app.pause();app.show_manual();app.root.update_idletasks()
    assert app.session.stage=="human" and app.manual_window.winfo_exists()
    assert app.session.manual_mode=="direct"
    with n.guard():
        app.session.jog(1,2,1);app.session.advance()
        app.session.finish_demonstration()
        ids=[r["id"] for r in app.session.pending_review[0]["skills"] if r["eligible"] and r["phase"]=="clearance"]
        assert ids
        app.session.review_demo("accept",ids)
    app.pause()
    app.prism()
    assert app.child is not None and app.child.env is v and app.child.native is n
    assert app.child.env.model is e.model and app.child.env.data is e.data
    assert len(app.child.compare_flags)==10
    app.child.close()
    print("Original manual panel, approved phase, all PRISM selections and shared native viewer passed",flush=True)
