"""Live force-adaptation experiment: hidden stiffness intervention, real measurements."""
import argparse,time
import tkinter as tk
from tkinter import ttk,messagebox
import numpy as np
from .force_adapt import ForceEnv,ForceRegulator,STRATEGIES
from .native import NativeViewport
from .guidance import GuidanceMonitor
from .desktop import style_ui
from .workstation import enable_dpi
from .dashboard import plot

class Lab:
    def __init__(self,root):
        self.root=root;style_ui(root,1.);root.title("EmbodiedForge | Legacy pad-based force adaptation")
        root.geometry("650x850");root.minsize(450,500)
        self.env=ForceEnv();self.obs=self.env.reset_force(.8,10000,140)
        self.native=NativeViewport(self.env);self.camera=GuidanceMonitor(root,self.env,self.refresh_camera)
        self.method=tk.StringVar(value="adaptive");self.stiffness=tk.DoubleVar(value=140)
        self.reg=ForceRegulator("adaptive");self.status=tk.StringVar();self.running=False;self.closed=False
        self.force={"Measured":[],"Target":[]};self.estimate={"Estimated":[]}
        p=ttk.Frame(root,padding=12);p.pack(fill="both",expand=True)
        ttk.Label(p,text="Legacy pad-based force adaptation",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text="Same task, unknown physical resistance",style="Muted.TLabel").pack(anchor="w")
        ttk.Label(p,text="Goal: sustain 2 N of normal force on a spring-loaded plunger. The controller receives force and instrumented travel, not the spring stiffness.",wraplength=560).pack(anchor="w",pady=8)
        for k,label in (("nominal","Nominal: fixed displacement"),("feedback","Feedback: fixed gain"),("adaptive","Adaptive: estimate stiffness online")):
            ttk.Radiobutton(p,text=label,variable=self.method,value=k).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        for label,fn in (("Reset",self.reset),("Run",self.run),("Pause",self.pause),("Step",self.step),("RGB-D",self.show_camera)):
            ttk.Button(row,text=label,command=fn).pack(side="left",fill="x",expand=True,padx=2)
        ttk.Label(p,text="Environment stiffness (N/m) — not a controller input").pack(anchor="w")
        ttk.Scale(p,from_=60,to=500,variable=self.stiffness).pack(fill="x")
        self.value=ttk.Label(p);self.value.pack(anchor="w")
        self.stiffness.trace_add("write",lambda *_:self.value.configure(text=f"{self.stiffness.get():.0f} N/m"))
        self.value.configure(text="140 N/m")
        ttk.Button(p,text="Apply hidden physical change LIVE",command=self.change,style="Accent.TButton").pack(fill="x",pady=5)
        ttk.Label(p,textvariable=self.status,wraplength=560,justify="left").pack(anchor="w",pady=4)
        ttk.Label(p,text="Measured contact force (N)").pack(anchor="w")
        self.fplot=tk.Canvas(p,height=160,bg="white",highlightthickness=0);self.fplot.pack(fill="x")
        ttk.Label(p,text="Estimated local stiffness (N/m)").pack(anchor="w",pady=(8,0))
        self.kplot=tk.Canvas(p,height=145,bg="white",highlightthickness=0);self.kplot.pack(fill="x")
        ttk.Label(p,text="Estimate is a local force/travel slope, not a certified material parameter. Stop threshold is sampled at control rate, not a hardware safety guarantee.",wraplength=560).pack(anchor="w",pady=5)
        root.protocol("WM_DELETE_WINDOW",self.close);root.after(30,self.tick);self.refresh()
    def reset(self):
        self.running=False;self.reg=ForceRegulator(self.method.get())
        with self.native.guard():self.obs=self.env.reset_force(.8,10000,self.stiffness.get())
        self.force={"Measured":[],"Target":[]};self.estimate={"Estimated":[]};self.refresh()
    def change(self):
        if self.env.failure:messagebox.showinfo("Reset","Reset after physical failure.");return
        with self.native.guard():self.env.change_stiffness(self.stiffness.get())
        self.refresh()
    def run(self):
        if self.method.get()!=self.reg.strategy:
            messagebox.showinfo("Reset","Reset to start a fair trial with the selected strategy.");return
        if not self.env.failure:self.running=True
    def pause(self):self.running=False;self.refresh()
    def step(self):
        self.running=False
        if self.method.get()==self.reg.strategy and not self.env.failure:
            with self.native.guard():self.obs=self.env.force_step(self.reg)
            if self.env.force_trace:
                d=self.env.force_trace[-1];self.force["Measured"].append(d["force_n"]);self.force["Target"].append(self.reg.target)
                self.estimate["Estimated"].append(d["estimated_stiffness"])
                for series in (self.force,self.estimate):
                    for k,v in series.items():series[k]=v[-400:]
            self.refresh()
    def show_camera(self):self.camera.show();self.root.update_idletasks();self.refresh_camera()
    def refresh_camera(self):
        if self.camera.window.winfo_viewable():
            with self.native.guard():self.camera.update(self.obs,preview=True)
    def refresh(self):
        e=self.env
        self.status.set(f"{e.phase.upper()} | step {e.step_count} | {self.reg.strategy}\nMeasured {float(self.obs['force'][0]):.2f} N | target {self.reg.target:.2f} N\nEstimated slope {self.reg.k:.1f} N/m | updates {self.reg.samples}\n{'Within tolerance for 12 steps' if e.done else e.failure or 'Regulating / approaching'}")
        plot(self.fplot,self.force,True);plot(self.kplot,self.estimate,True);self.refresh_camera()
    def tick(self):
        if self.closed:return
        t=time.monotonic()
        try:
            if self.running:
                self.step();self.running=not self.env.failure
            self.native.draw()
        except Exception as ex:self.running=False;self.status.set(str(ex))
        self.root.after(max(10,int(50-1000*(time.monotonic()-t))),self.tick)
    def close(self):
        self.closed=True;self.native.close();self.camera.close();self.env.close();self.root.destroy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");a=p.parse_args()
    enable_dpi();r=tk.Tk();app=Lab(r);errors=[]
    if a.smoke:
        def test():
            try:
                app.step();assert app.env.step_count==1
                q=app.env.data.qpos.copy();t=app.env.data.time
                app.stiffness.set(280);app.change();assert np.array_equal(q,app.env.data.qpos) and app.env.data.time==t
                app.method.set("feedback");app.reset();assert app.reg.strategy=="feedback"
                print("Force lab controls and live hidden change passed",flush=True)
            except Exception as e:errors.append(e)
            finally:app.close()
        r.after(500,test)
    r.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
