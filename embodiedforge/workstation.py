"""EmbodiedForge v2: native MuJoCo + a focused experiment console."""
import argparse
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
import json
import subprocess
import sys
import threading
import time
import webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import mujoco
import torch
from .science import AdaptiveEnv, TASKS, control
from .adaptive_run import PROTOCOL
from .lab import METHODS, load_model
from .native import NativeViewport, CameraMonitor, place_native_windows
from .desktop import style_ui, ScrollPage, fit_image, image
from .dashboard import plot

def enable_dpi():
    if sys.platform=="win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:pass

def layout(w,h):
    # Prioritise the native simulation, not three tiny windows.
    gap=12;available=w-3*gap
    right=min(max(int(available*.39),540),int(available*.52))
    left=available-right;hh=max(420,h-100)
    return (left,hh,gap,28),(right,hh,left+2*gap,28)

def state_snapshot(env):
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(env.model,spec))
    mujoco.mj_getState(env.model,env.data,state,spec)
    return state

def restore_state(env,state):
    mujoco.mj_setState(env.model,env.data,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(env.model,env.data)

class Console:
    def __init__(self,root,scale=1.,smoke=False):
        self.root=root;self.closed=False
        style_ui(root,scale)
        root.title("EmbodiedForge | Research console v2")
        self.rect,self.panel=layout(root.winfo_screenwidth(),root.winfo_screenheight())
        root.geometry("%dx%d+%d+%d"%self.panel);root.minsize(450,460)
        self.env=AdaptiveEnv()
        self.obs=self.env.reset_task("reach",.80,10000)
        self.native=NativeViewport(self.env)
        self.monitor=CameraMonitor(root)
        self.models={};self.paths={};self.worker=None;self.events=SimpleQueue()
        self.saved=None;self.previewing=False;self.last_preview=None;self.paused=True
        self.reason="Ready. Press Run, then perturb the target."
        self.details={"selected":"—","scores":[]};self.losses={};self.errors={"Tracking":[]};self.timeline=[]
        self.task=tk.StringVar(value="reach");self.method=tk.StringVar(value="classical")
        self.base=tk.StringVar(value="act");self.seed=tk.StringVar(value="10000")
        self.height=tk.DoubleVar(value=80);self.x=tk.DoubleVar(value=self.env.x*100)
        self.shift=tk.DoubleVar(value=0);self.z=tk.DoubleVar(value=0)
        self.goalx=tk.DoubleVar(value=52);self.goaly=tk.DoubleVar(value=20)
        self.status=tk.StringVar();self.stage=tk.StringVar();self.contribution=tk.StringVar()
        self.job_status=tk.StringVar(value="No experiment running")
        self.progress=tk.DoubleVar(value=0);self.follow=tk.BooleanVar(value=True)
        self.allow_incomplete=tk.BooleanVar(value=False)
        self.training_task=tk.StringVar(value="reach")
        self.selected={m:tk.BooleanVar(value=m=="act") for m in METHODS}
        self.params={k:tk.StringVar(value=v) for k,v in {"demos":"5","epochs":"5","steps":"160","trials":"1","height":"0.80","heights":"0.80","disturbances":"none,height,target"}.items()}
        self.load_status=tk.StringVar(value="No v2 models loaded")
        self._layout()
        self.update_ui()
        root.protocol("WM_DELETE_WINDOW",self.close)
        if not smoke:root.after(500,self.arrange)
        root.after(30,self.tick)

    def _layout(self):
        r=self.root
        head=ttk.Frame(r,padding=(12,8));head.pack(fill="x")
        ttk.Label(head,text="EmbodiedForge",style="Title.TLabel").pack(anchor="w")
        ttk.Label(head,text="LIVE ADAPTATION  /  G1 manipulation",style="Muted.TLabel").pack(anchor="w")
        bar=ttk.Frame(r,padding=(10,2));bar.pack(fill="x")
        ttk.Button(bar,text="Arrange",command=self.arrange).pack(side="left",padx=2)
        ttk.Button(bar,text="MuJoCo",command=self.open_native).pack(side="left",padx=2)
        ttk.Button(bar,text="RGB-D",command=self.show_camera).pack(side="left",padx=2)
        ttk.Button(bar,text="Top view",command=lambda:self.camera("overhead")).pack(side="left",padx=2)
        ttk.Button(bar,text="3D view",command=lambda:self.camera("orbit")).pack(side="left",padx=2)
        live=ttk.LabelFrame(r,text="Live status",padding=8);live.pack(fill="x",padx=10,pady=6)
        ttk.Label(live,textvariable=self.stage,style="Metric.TLabel").pack(anchor="w")
        ttk.Label(live,textvariable=self.status,justify="left",wraplength=480).pack(anchor="w")
        runbar=ttk.Frame(live);runbar.pack(fill="x",pady=(5,0))
        self.manual=[]
        for text,fn in (("Run",self.run),("Pause",self.pause),("Step",self.step),("Reset",self.reset)):
            self.button(runbar,text,fn,side="left",accent=text=="Run")
        tabs=ttk.Notebook(r);tabs.pack(fill="both",expand=True,padx=10,pady=6);self.tabs=tabs
        self.pages={n:ScrollPage(tabs) for n in ("Live","Train","Evidence","Logs")}
        for n,p in self.pages.items():tabs.add(p,text=n)
        p=self.pages["Live"].body
        ttk.Label(p,text="1  Choose the experiment",style="Section.TLabel").pack(anchor="w")
        tasks=ttk.Frame(p);tasks.pack(fill="x",pady=4)
        for key,label in TASKS.items():
            w=ttk.Radiobutton(tasks,text=label,variable=self.task,value=key);w.pack(anchor="w");self.manual.append(w)
        row=ttk.Frame(p);row.pack(fill="x")
        self.button(row,"Load task (reset)",self.reset,side="left")
        self.button(row,"Switch task LIVE",self.retask,side="left",accent=True)
        ttk.Label(p,text="Reach uses two visual targets. Push uses a real rigid block and goal zone; targets are hidden.",style="Muted.TLabel",wraplength=460).pack(anchor="w",pady=5)
        ttk.Separator(p).pack(fill="x",pady=7)
        ttk.Label(p,text="2  Choose how the robot acts",style="Section.TLabel").pack(anchor="w")
        names={"classical":"Classical · geometric feedback","predictive":"Predictive · physics only",
               "bc":"BC · learned imitation","act":"ACT · learned action chunks",
               "diffusion":"Diffusion · learned action chunks","hybrid":"Hybrid · learning + physics"}
        for key,label in names.items():
            w=ttk.Radiobutton(p,text=label,value=key,variable=self.method,command=self.switch);w.pack(anchor="w",pady=1);self.manual.append(w)
        row=ttk.Frame(p);row.pack(fill="x",pady=3)
        ttk.Label(row,text="Hybrid base").pack(side="left")
        w=ttk.Combobox(row,textvariable=self.base,values=METHODS,state="readonly",width=10)
        w.pack(side="left",padx=4);self.manual.append(w)
        ttk.Button(row,text="Load v2 model",command=self.pick_model).pack(side="right")
        ttk.Label(p,textvariable=self.load_status,wraplength=450,style="Muted.TLabel").pack(anchor="w")
        ttk.Separator(p).pack(fill="x",pady=7)
        ttk.Label(p,text="3  Challenge the robot while it moves",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,text="Changes apply between physics steps, without resetting arm positions or the clock. Run resumes a completed trial.",wraplength=460,style="Muted.TLabel").pack(anchor="w",pady=4)
        self.slider(p,"Table height (cm)",self.height,70,94)
        self.slider(p,"Reach forward (cm)",self.x,34,44)
        self.slider(p,"Reach lateral offset (cm)",self.shift,-7,7)
        self.slider(p,"Reach vertical offset (cm)",self.z,-4,8)
        row=ttk.Frame(p);row.pack(fill="x",pady=3)
        self.button(row,"Apply live geometry",self.apply,side="left",accent=True)
        self.button(row,"Raise 10 cm",self.raise_table,side="left")
        self.button(row,"Shift target",self.move_target,side="left")
        ttk.Label(p,text="Push goal (cm) — used only in Push task",style="Section.TLabel").pack(anchor="w",pady=(8,0))
        self.slider(p,"Goal forward",self.goalx,46,58)
        self.slider(p,"Goal lateral",self.goaly,8,28)
        self.button(p,"Move push goal LIVE",self.apply_goal,accent=True)
        seedrow=ttk.Frame(p);seedrow.pack(fill="x",pady=5)
        ttk.Label(seedrow,text="Reset seed").pack(side="left");ttk.Entry(seedrow,textvariable=self.seed,width=12).pack(side="left",padx=4)
        ttk.Separator(p).pack(fill="x",pady=7)
        ttk.Label(p,text="4  Inspect the decision",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,textvariable=self.contribution,wraplength=460,justify="left").pack(anchor="w",pady=4)
        self.candidates=ttk.Treeview(p,columns=("candidate","error","contact","cost"),show="headings",height=5)
        for k,l,w in (("candidate","Candidate",115),("error","Error m",75),("contact","Contact",75),("cost","Cost",75)):
            self.candidates.heading(k,text=l);self.candidates.column(k,width=w,anchor="center")
        self.candidates.pack(fill="x")
        ttk.Label(p,text="Actual task error (m) — scoring only",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        self.errorplot=tk.Canvas(p,height=170,bg="white",highlightthickness=0);self.errorplot.pack(fill="x")
        ttk.Label(p,text="Event history (simulation steps)",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        self.eventlog=tk.Text(p,height=6,width=30,wrap="word");self.eventlog.pack(fill="x")
        ttk.Label(p,text="Live proprioception (q, dq)",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        self.joints=ttk.Treeview(p,columns=("q","dq"),show="tree headings",height=14)
        self.joints.heading("#0",text="Arm joint");self.joints.column("#0",width=130)
        for k in ("q","dq"):self.joints.heading(k,text=k);self.joints.column(k,width=90)
        for side in ("L","R"):
            for j in range(7):self.joints.insert("","end",iid=side+str(j),text=f"{side} / joint {j+1}")
        self.joints.pack(fill="x")
        train=self.pages["Train"].body
        ttk.Label(train,text="Train → inspect → compare",style="Section.TLabel").pack(anchor="w")
        ttk.Label(train,text="During collection and evaluation, the native viewer displays the actual worker's simulated state. During optimisation, the loss curve updates; no new robot movements are required.",wraplength=460,justify="left").pack(anchor="w",pady=5)
        row=ttk.Frame(train);row.pack(fill="x")
        ttk.Label(row,text="Task").pack(side="left")
        ttk.Combobox(row,values=list(TASKS),textvariable=self.training_task,state="readonly",width=10).pack(side="left",padx=6)
        for m in METHODS:ttk.Checkbutton(train,text=m.upper(),variable=self.selected[m]).pack(anchor="w")
        presets=ttk.Frame(train);presets.pack(fill="x",pady=6)
        for key,label in (("quick","Quick demo"),("research","Research sweep")):ttk.Button(presets,text=label,command=lambda k=key:self.preset(k)).pack(side="left",padx=3)
        form=ttk.LabelFrame(train,text="Experiment configuration");form.pack(fill="x");form.columnconfigure(1,weight=1)
        for i,(key,v) in enumerate(self.params.items()):
            ttk.Label(form,text=key.replace("_"," ").title()).grid(row=i,column=0,sticky="w",pady=3)
            ttk.Entry(form,textvariable=v).grid(row=i,column=1,sticky="ew",padx=6)
        ttk.Label(train,text="Disturbances: none, height, target, retask. Train height is fixed; evaluation uses held-out seeds.",wraplength=460,style="Muted.TLabel").pack(anchor="w",pady=5)
        ttk.Checkbutton(train,text="Show live worker preview",variable=self.follow).pack(anchor="w")
        ttk.Checkbutton(train,text="Allow failed demos (exploratory only)",variable=self.allow_incomplete).pack(anchor="w")
        row=ttk.Frame(train);row.pack(fill="x",pady=5)
        ttk.Button(row,text="Train + evaluate",style="Accent.TButton",command=lambda:self.start_job(False)).pack(side="left")
        ttk.Button(row,text="Evaluate only",command=lambda:self.start_job(True)).pack(side="left",padx=3)
        ttk.Button(row,text="Stop",command=self.stop_job).pack(side="right")
        ttk.Progressbar(train,variable=self.progress,maximum=100).pack(fill="x")
        ttk.Label(train,textvariable=self.job_status,wraplength=460,justify="left").pack(anchor="w",pady=5)
        ttk.Label(train,text="Measured optimisation loss (not comparable across objectives)",style="Section.TLabel",wraplength=460).pack(anchor="w")
        self.lossplot=tk.Canvas(train,height=220,bg="white",highlightthickness=0);self.lossplot.pack(fill="x")
        evidence=self.pages["Evidence"].body
        ttk.Label(evidence,text="What are we testing?",style="Section.TLabel").pack(anchor="w")
        ttk.Label(evidence,text="Classical is a geometric baseline. Predictive tests the value of physics lookahead alone. Hybrid adds learned candidates. Improvement over both is required to argue for a learning contribution.",wraplength=460,justify="left").pack(anchor="w",pady=5)
        ttk.Label(evidence,text="Held-out results — actual trials",style="Section.TLabel").pack(anchor="w")
        self.result=ttk.Treeview(evidence,columns=("h","shift","method","ok","err","recovery"),show="headings",height=14)
        for k,l,w in (("h","Height",58),("shift","Change",72),("method","Policy",80),("ok","Success",65),("err","Err m",60),("recovery","Recover",68)):
            self.result.heading(k,text=l);self.result.column(k,width=w,anchor="center")
        self.result.pack(fill="x")
        self.report_path=None
        self.resultpath=ttk.Label(evidence,text="No results yet",wraplength=460);self.resultpath.pack(anchor="w",pady=5)
        ttk.Button(evidence,text="Open visual evidence report",command=self.open_report).pack(anchor="w",pady=4)
        ttk.Button(evidence,text="Open saved summary",command=self.open_results).pack(anchor="w")
        ttk.Label(evidence,text="Recovery is time after a scheduled intervention (20 Hz simulation); unsuccessful recoveries are not included in the mean. Inspect raw trials for contact and missing interventions.",wraplength=460,style="Muted.TLabel").pack(anchor="w",pady=6)
        logs=self.pages["Logs"].body
        self.logtext=tk.Text(logs,height=25,width=35,wrap="word",bg="#142231",fg="#e2e8f0")
        self.logtext.pack(fill="both",expand=True)
        ttk.Label(r,text="Simulation only  •  fixed pelvis  •  simulated wrist pushers  •  v2 protocol",style="Muted.TLabel",padding=(10,3)).pack(fill="x")

    def button(self,parent,label,fn,side=None,accent=False):
        w=ttk.Button(parent,text=label,command=fn,style="Accent.TButton" if accent else "TButton")
        if side:w.pack(side=side,fill="x",expand=True,padx=2)
        else:w.pack(fill="x",pady=4)
        self.manual.append(w);return w

    def slider(self,parent,title,var,lo,hi):
        line=ttk.Frame(parent);line.pack(fill="x",pady=(4,1))
        ttk.Label(line,text=title).pack(side="left")
        value=ttk.Label(line,text=f"{var.get():.1f}",style="Metric.TLabel");value.pack(side="right")
        w=ttk.Scale(parent,from_=lo,to=hi,variable=var);w.pack(fill="x");self.manual.append(w)
        var.trace_add("write",lambda *_:value.configure(text=f"{var.get():.1f}"))

    def arrange(self):
        self.rect,self.panel=layout(self.root.winfo_screenwidth(),self.root.winfo_screenheight())
        self.root.geometry("%dx%d+%d+%d"%self.panel)
        try:ok=place_native_windows(self.rect)
        except Exception:ok=False
        if not ok:self.log("Move native MuJoCo with the OS window manager; Windows Snap: Win+Left.")
        self.root.lift()

    def open_native(self):
        self.native.show();self.root.after(300,self.arrange)
    def camera(self,name):self.native.show();self.native.preset(name);self.native.draw()
    def show_camera(self):
        self.monitor.show();self.root.update_idletasks();self.update_camera()

    def log(self,s):
        self.logtext.insert("end",str(s)+"\n");self.logtext.see("end")
        if int(self.logtext.index("end-1c").split(".")[0])>1800:self.logtext.delete("1.0","200.0")
    def event(self,s):
        self.timeline.append(f"{self.env.step_count:04d} | {s}")
        self.eventlog.delete("1.0","end");self.eventlog.insert("end","\n".join(self.timeline[-8:]));self.eventlog.see("end")
    def model(self):
        return self.models.get(self.base.get() if self.method.get()=="hybrid" else self.method.get())
    def available(self):
        return self.method.get() in ("classical","predictive") or self.model() is not None
    def switch(self):
        if self.worker:return
        self.paused=True
        self.reason="Controller switched without changing pose" if self.available() else "Train or load the selected v2 model"
        self.event("Controller "+self.method.get());self.update_ui()

    def reset(self):
        if self.worker:return
        try:
            seed=int(self.seed.get());h=self.height.get()/100
            if seed<0 or not .70<=h<=.94:raise ValueError("Check seed and height")
            with self.native.guard():self.obs=self.env.reset_task(self.task.get(),h,seed)
            self.x.set(self.env.x*100);self.shift.set(0);self.z.set(0)
            self.goalx.set(self.env.goal[0]*100);self.goaly.set(self.env.goal[1]*100)
            model=self.model()
            if model is not None and hasattr(model,"reset_rng"):model.reset_rng(seed)
            self.paused=True;self.errors={"Tracking":[]};self.timeline=[];self.details={"selected":"—","scores":[]}
            self.reason="Reset — press Run";self.event("Reset "+self.env.task);self.update_ui()
        except Exception as e:self.fail(str(e))
    def run(self):
        if self.worker:return
        if not self.available():self.fail("Load a v2 model first");return
        if self.env.failure or self.env.contact():self.fail("Contact/failure — reset or change geometry");return
        if self.env.done:self.fail("Task complete — apply a perturbation or reset");return
        self.paused=False;self.reason="Running"
    def pause(self):
        if self.worker:return
        self.paused=True;self.reason="Paused";self.update_ui()
    def step(self):
        if self.worker:return
        self.run()
        if not self.paused:self.advance();self.paused=True;self.update_ui()
    def fail(self,s):
        self.paused=True;self.reason=s;self.log(s);self.update_ui()

    def intervention(self,fn,label):
        if self.worker:return
        was_running=not self.paused
        try:
            with self.native.guard():self.obs=fn()
            self.paused=not was_running
            self.reason=label+" — same arm state, no retraining"
            self.event(label)
            if self.env.contact():self.paused=True;self.reason="Geometry intersects robot — adjust or reset"
            self.update_ui()
        except Exception as e:self.fail(str(e))
    def apply(self):
        self.intervention(lambda:self.env.retarget(self.height.get()/100,self.x.get()/100,self.shift.get()/100,self.z.get()/100),"Geometry changed")
    def raise_table(self):
        self.height.set(min(94,self.env.height*100+10));self.apply()
    def move_target(self):
        if self.env.task=="push":self.goalx.set(.53*100);self.goaly.set(24);self.apply_goal()
        else:self.x.set(42);self.shift.set(4.5);self.apply()
    def apply_goal(self):
        self.intervention(lambda:self.env.change_goal(self.goalx.get()/100,self.goaly.get()/100),"Push goal changed")
    def retask(self):
        self.intervention(lambda:self.env.retask(self.task.get()),"Task switched to "+self.task.get())
        self.goalx.set(self.env.goal[0]*100);self.goaly.set(self.env.goal[1]*100)
    def advance(self):
        try:
            with self.native.guard():
                if self.env.contact():self.env.failure="Robot–table contact";self.paused=True
                else:
                    a,self.details=control(self.env,self.obs,self.method.get(),self.model())
                    self.obs,_=self.env.step_task(a)
                e=self.env.error()
            self.errors["Tracking"].append(e);self.errors["Tracking"]=self.errors["Tracking"][-300:]
            if self.env.failure:self.paused=True;self.reason=self.env.failure
            elif self.env.done:self.paused=True;self.reason="Success — change the goal or task"
            elif not self.obs["valid"]:self.paused=True;self.reason="Visual tracking lost — inspect RGB-D"
            elif self.env.step_count>=600:self.paused=True;self.reason="Manual limit reached — reset"
            self.update_ui()
        except Exception as e:self.fail("Physics/control: "+str(e))

    def update_camera(self):
        if not self.monitor.window.winfo_viewable():return
        if self.previewing:
            with self.native.guard():rgb,depth=self.env.camera_frames()
            self.monitor.update({"rgb":rgb,"depth":depth})
        else:self.monitor.update(self.obs)
    def update_ui(self):
        if self.closed:return
        if self.previewing and self.last_preview:
            d=self.last_preview
            self.stage.set("WORKER PREVIEW  •  "+d["task"].upper())
            self.status.set(f"{d['stage']} / {d['phase']}\nSim time {d['time']:.2f}s | error {d['error']:.3f} m")
        else:
            self.stage.set(f"{self.env.task.upper()}  /  {self.env.stage.upper()}  /  {'PAUSED' if self.paused else 'RUNNING'}")
            self.status.set(f"{self.reason}\n{self.method.get().upper()} | height {100*self.env.height:.1f} cm | step {self.env.step_count}\nError {self.env.error():.3f} m | vision {self.obs['valid']}")
            self.contribution.set("Selected: "+self.details.get("selected","—")+"\nPredictive and hybrid modes test one real control interval in a cloned simulator state. Candidate scores below are predictions, not outcomes.")
            for row in self.candidates.get_children():self.candidates.delete(row)
            for r in self.details.get("scores",[]):
                self.candidates.insert("","end",values=(r["name"],f"{r['predicted_error_m']:.3f}",str(r["contact"]),f"{r['score']:.4f}"))
            for i,k in enumerate([s+str(j) for s in ("L","R") for j in range(7)]):
                self.joints.item(k,values=(f"{self.obs['q'][i]:.3f}",f"{self.obs['dq'][i]:.3f}"))
            plot(self.errorplot,self.errors,True)
        self.update_camera()

    def load_checkpoint(self,path):
        payload=torch.load(path,map_location="cpu",weights_only=True)
        if payload.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Old reach checkpoint incompatible with v2. Train a v2 model.")
        m,model=load_model(path);self.models[m]=model;self.paths[m]=str(Path(path).resolve())
        self.load_status.set("Loaded: "+", ".join(self.models))
    def pick_model(self):
        if self.worker:return
        p=filedialog.askopenfilename(filetypes=[("v2 checkpoint","*.pt")])
        if p:
            try:self.load_checkpoint(p)
            except Exception as e:messagebox.showerror("Model not loaded",str(e))
    def preset(self,key):
        vals={"quick":{"demos":"5","epochs":"5","steps":"160","trials":"1","heights":".80","disturbances":"none,height,target"},
              "research":{"demos":"30","epochs":"30","steps":"200","trials":"5","heights":".75,.80,.85","disturbances":"none,height,target,retask"}}[key]
        for k,v in vals.items():self.params[k].set(v)
    def start_job(self,evaluate_only):
        if self.worker:return
        try:
            p={k:v.get() for k,v in self.params.items()}
            methods=[m for m in METHODS if self.selected[m].get()]
            if not evaluate_only and not methods:raise ValueError("Choose a learned method")
            for k in ("demos","epochs","steps","trials"):
                if int(p[k])<1:raise ValueError(k+" must be positive")
            heights=[float(x.strip()) for x in p["heights"].split(",")]
            if any(not .70<=h<=.94 for h in [float(p["height"]),*heights]):raise ValueError("Heights .70–.94m")
            ds=[s.strip() for s in p["disturbances"].split(",")]
            if any(s not in ("none","height","target","retask") for s in ds):raise ValueError("Invalid disturbance")
            out=Path("runs/adaptive-v2")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            cmd=[sys.executable,"-u","-m","embodiedforge.adaptive_run","--out",str(out),"--task",self.training_task.get(),
                 "--train-height",p["height"],"--heights",*map(str,heights),"--disturbances",*ds,"--preview"]
            for k in ("demos","epochs","steps","trials"):cmd.extend(("--"+k,p[k]))
            cmd+=["--methods",*methods]
            if evaluate_only:cmd+=["--evaluate-only","--checkpoints",*self.paths.values()]
            if self.allow_incomplete.get():cmd.append("--allow-incomplete")
            self.paused=True
            with self.native.guard():self.saved=state_snapshot(self.env)
            self.losses={};self.progress.set(0);self.job_status.set("Starting worker…")
            self.log(subprocess.list2cmdline(cmd))
            self.worker=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
            for w in self.manual:w.state(["disabled"])
            proc=self.worker
            def reader():
                for line in proc.stdout:
                    try:self.events.put(json.loads(line))
                    except (ValueError,TypeError):self.events.put({"kind":"log","message":line.rstrip()})
                proc.stdout.close();self.events.put({"kind":"exit","code":proc.wait()})
            threading.Thread(target=reader,daemon=True).start()
        except Exception as e:self.saved=None;messagebox.showerror("Experiment",str(e))
    def stop_job(self):
        if self.worker and self.worker.poll() is None:self.worker.terminate();self.job_status.set("Stopping…")
    def apply_frame(self,d):
        with self.native.guard():
            self.env.data.qpos[:]=d["qpos"];self.env.data.qvel[:]=d["qvel"]
            self.env.data.ctrl[:]=d["ctrl"];self.env.data.mocap_pos[:]=d["mocap"];self.env.data.time=d["time"]
            mujoco.mj_forward(self.env.model,self.env.data)
        self.previewing=True;self.last_preview=d;self.update_ui()
    def end_preview(self):
        if self.saved is not None and self.previewing:
            with self.native.guard():restore_state(self.env,self.saved)
        self.previewing=False;self.last_preview=None;self.update_ui()
    def results(self,rows,path):
        for i in self.result.get_children():self.result.delete(i)
        for d in rows:
            recover=d["mean_recovery_steps"]
            self.result.insert("","end",values=(f"{d['height_m']:.2f}",d["disturbance"],d["method"],
                f"{d['successes']}/{d['n']}",f"{d['mean_error_m']:.3f}","—" if recover is None else f"{recover/20:.2f}s"))
        p=Path(path)
        self.report_path=(p if p.is_dir() else p.parent)/"report.html"
        self.resultpath.configure(text=str(path))
    def open_report(self):
        if self.report_path and self.report_path.is_file():webbrowser.open(self.report_path.resolve().as_uri())
        else:messagebox.showinfo("Evidence","Run an evaluation or load a saved v2 summary first.")
    def open_results(self):
        p=filedialog.askopenfilename(filetypes=[("v2 summary","*.json")])
        if p:
            try:self.results(json.loads(Path(p).read_text()),p)
            except Exception as e:messagebox.showerror("Invalid summary",str(e))
    def poll(self):
        frame=None
        for _ in range(300):
            try:d=self.events.get_nowait()
            except Empty:break
            k=d["kind"]
            if k=="frame":frame=d;continue
            if k in ("demo","epoch","trial"):
                self.progress.set(100*d["done"]/d["total"])
                if k=="demo":msg=f"COLLECT {d['done']}/{d['total']} | success {d['successes']} | accepted {d['accepted']}"
                elif k=="epoch":
                    self.losses.setdefault(d["method"],[]).append(d["loss"]);plot(self.lossplot,self.losses,True)
                    msg=f"OPTIMISE {d['method'].upper()} | epoch {d['done']}/{d['total']} | loss {d['loss']:.5f}"
                else:msg=f"EVALUATE {d['done']}/{d['total']} | {d['method']} | {d['disturbance']} | success {d['success']}"
                self.job_status.set(msg);self.log(msg)
            elif k=="checkpoint":
                try:self.load_checkpoint(d["path"])
                except Exception as e:self.log(str(e))
            elif k=="summary":self.results(d["rows"],d["path"])
            elif k=="exit":
                frame=None;self.end_preview();self.saved=None;self.worker=None
                for w in self.manual:w.state(["!disabled"])
                self.job_status.set("Completed — open Evidence" if d["code"]==0 else f"Failed or stopped (exit {d['code']}) — see Logs")
            else:self.log(d.get("message",str(d)))
        if self.worker and self.follow.get() and frame is not None:self.apply_frame(frame)
        elif self.worker and not self.follow.get() and self.previewing:self.end_preview()

    def tick(self):
        if self.closed:return
        begin=time.monotonic()
        self.poll()
        if not self.paused and not self.worker:self.advance()
        self.native.draw()
        self.root.after(max(10,int(50-1000*(time.monotonic()-begin))),self.tick)
    def close(self):
        self.closed=True
        if self.worker and self.worker.poll() is None:
            self.worker.terminate()
            try:self.worker.wait(timeout=3)
            except subprocess.TimeoutExpired:self.worker.kill();self.worker.wait()
        self.native.close();self.monitor.close();self.env.close();self.root.destroy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ui-scale",type=float,default=1.)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if not .8<=a.ui_scale<=1.6:p.error("UI scale .8–1.6")
    enable_dpi();torch.set_num_threads(2)
    root=tk.Tk();app=Console(root,a.ui_scale,a.smoke);errors=[]
    if a.smoke:
        def test():
            try:
                app.step();assert app.env.step_count==1
                before=app.env.data.qpos[app.env.qids].copy();t=app.env.data.time
                app.raise_table();assert np.allclose(before,app.env.data.qpos[app.env.qids]) and app.env.data.time==t
                app.task.set("push");app.retask();assert app.env.task=="push"
                assert np.allclose(before,app.env.data.qpos[app.env.qids])
                app.task.set("reach");app.reset()
                app.method.set("predictive");app.switch();app.step()
                assert app.details["scores"]
                app.show_camera();root.update_idletasks();app.update_camera()
                app.monitor.window.withdraw()
                app.tabs.select(app.pages["Train"])
                app.params["steps"].set("4");app.params["demos"].set("1");app.params["epochs"].set("1")
                app.params["disturbances"].set("none");app.allow_incomplete.set(True)
                app.start_job(False)
                assert app.worker is not None
                deadline=time.monotonic()+90
                def finish():
                    if app.closed:return
                    if app.worker:
                        if time.monotonic()>deadline:errors.append(TimeoutError("worker timed out"));app.close();return
                        root.after(200,finish);return
                    try:
                        assert "Completed" in app.job_status.get(),app.job_status.get()
                        assert "act" in app.models and len(app.result.get_children())==4
                        assert not app.previewing and app.saved is None
                        print("v2 native console and live worker preview smoke test passed",flush=True)
                    except Exception as e:errors.append(e)
                    finally:app.close()
                root.after(200,finish)
            except Exception as e:errors.append(e);app.close()
        root.after(500,test)
    root.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
