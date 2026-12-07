"""EmbodiedForge Studio: composable task and controller experiments."""
import argparse,json,sys,time,subprocess,threading
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
import torch
from .workstation import Console,enable_dpi,layout,state_snapshot
from .desktop import style_ui,ScrollPage
from .native import NativeViewport,CameraMonitor
from .dashboard import plot
from .plans import PRESETS,CONTROLLERS,SOURCES,LEARNED,PROTOCOL,validate_plan,validate_controller,reach,push
from .suite import SuiteEnv,choose_action
from .assist import Recovery,jog_action
from .guidance import GuidanceMonitor
from .studio_help import bind_help,GUIDE
from .matrix_run import validate_spec
from .lab import load_model

class Studio(Console):
    def __init__(self,root,scale=1.,smoke=False):
        self.root=root;self.closed=False;style_ui(root,scale)
        root.title("EmbodiedForge | Experiment Studio")
        self.rect,self.panel=layout(root.winfo_screenwidth(),root.winfo_screenheight())
        root.geometry("%dx%d+%d+%d"%self.panel);root.minsize(450,460)
        self.env=SuiteEnv();self.obs=self.env.reset_plan(PRESETS["reach"],.8,10000)
        self.native=NativeViewport(self.env);self.monitor=GuidanceMonitor(root,self.env,self.update_camera)
        self.models={};self.paths={};self.worker=None;self.events=SimpleQueue()
        self.saved=None;self.previewing=False;self.last_preview=None;self.paused=True
        self.reason="Choose a task and controller, then Run."
        self.details={"selected":"—","scores":[]};self.losses={};self.errors={"Tracking":[]};self.timeline=[]
        self.task=tk.StringVar(value="reach");self.method=tk.StringVar(value="pose")
        self.seed=tk.StringVar(value="10000");self.custom_plan=deepcopy(PRESETS["compose"])
        self.active_config=deepcopy(CONTROLLERS["pose"])
        self.source_flags={k:tk.BooleanVar(value=k in ("pose","act")) for k in SOURCES}
        self.strategy=tk.StringVar(value="predict");self.lookahead=tk.IntVar(value=3);self.guard=tk.BooleanVar(value=True)
        self.base=tk.StringVar(value="act")
        self.height=tk.DoubleVar(value=80);self.x=tk.DoubleVar(value=0);self.shift=tk.DoubleVar(value=0);self.z=tk.DoubleVar(value=0)
        self.goalx=tk.DoubleVar(value=49);self.goaly=tk.DoubleVar(value=18)
        self.stage=tk.StringVar();self.status=tk.StringVar();self.contribution=tk.StringVar()
        self.job_status=tk.StringVar(value="No experiment running");self.progress=tk.DoubleVar(value=0)
        self.follow=tk.BooleanVar(value=True);self.allow_incomplete=tk.BooleanVar(value=False)
        self.load_status=tk.StringVar(value="No v3 checkpoints loaded")
        self.training_tasks={k:tk.BooleanVar(value=k=="reach") for k in (*PRESETS,"custom")}
        self.matrix_tasks={k:tk.BooleanVar(value=k=="reach") for k in (*PRESETS,"custom")}
        self.matrix_methods={k:tk.BooleanVar(value=k in ("classical","pose","predictive","act","hybrid")) for k in (*CONTROLLERS,"custom")}
        self.selected={m:tk.BooleanVar(value=m=="act") for m in LEARNED}
        self.params={k:tk.StringVar(value=v) for k,v in {"demos":"5","epochs":"10","steps":"200","trials":"1","height":"0.80","heights":"0.80","disturbances":"none,target","jitter":"0.008"}.items()}
        self.report_path=None;self.recovery=Recovery();self.auto_recovery=tk.BooleanVar(value=False)
        self.manual_mode=False;self.manual_targets=None;self.jog_remaining=0
        self.arm=tk.StringVar(value="left");self.jog_cm=tk.DoubleVar(value=1.0)
        self.recording=False;self.demo_obs=[];self.demo_actions=[];self.demo_meta={}
        self.tele_status=tk.StringVar(value="Take manual control to jog an arm.")
        self._layout();bind_help(root);root.bind("<F1>",lambda _:self.quick_help(),add="+");self.update_ui()
        root.protocol("WM_DELETE_WINDOW",self.close)
        if not smoke:root.after(500,self.arrange)
        root.after(30,self.tick)

    def _layout(self):
        r=self.root;head=ttk.Frame(r,padding=(12,8));head.pack(fill="x")
        ttk.Label(head,text="EmbodiedForge",style="Title.TLabel").pack(anchor="w")
        ttk.Label(head,text="TASK × CONTROLLER  /  Research studio",style="Muted.TLabel").pack(anchor="w")
        bar=ttk.Frame(r,padding=(10,2));bar.pack(fill="x")
        for label,fn in (("Arrange",self.arrange),("MuJoCo",self.open_native),("RGB-D",self.show_camera),("Top",lambda:self.camera("overhead")),("3D",lambda:self.camera("orbit"))):
            ttk.Button(bar,text=label,command=fn).pack(side="left",padx=2)
        live=ttk.LabelFrame(r,text="Current experiment");live.pack(fill="x",padx=10,pady=5)
        ttk.Label(live,textvariable=self.stage,style="Metric.TLabel").pack(anchor="w")
        ttk.Label(live,textvariable=self.status,wraplength=450,justify="left").pack(anchor="w")
        self.manual=[];row=ttk.Frame(live);row.pack(fill="x",pady=5)
        for label,fn in (("Run",self.run),("Pause",self.pause),("Step",self.step),("Reset",self.reset)):
            self.button(row,label,fn,side="left",accent=label=="Run")
        tabs=ttk.Notebook(r);tabs.pack(fill="both",expand=True,padx=8,pady=4);self.tabs=tabs
        self.pages={k:ScrollPage(tabs) for k in ("Live","Teleop","Tasks","Combine","Train / test","Evidence","Logs")}
        for k,p in self.pages.items():tabs.add(p,text=k)
        ttk.Button(head,text="Quick start",command=self.quick_help).pack(anchor="w",pady=3)
        ttk.Button(head,text="Contact manipulation lab",command=self.open_contact_lab).pack(anchor="w",pady=3)
        p=self.pages["Live"].body
        ttk.Label(p,text="1. Select a task",style="Section.TLabel").pack(anchor="w")
        for key in (*PRESETS,"custom"):
            label=PRESETS[key]["name"] if key in PRESETS else "My custom task"
            w=ttk.Radiobutton(p,text=label,variable=self.task,value=key);w.pack(anchor="w");self.manual.append(w)
        row=ttk.Frame(p);row.pack(fill="x",pady=4)
        self.button(row,"Load / reset",self.reset,side="left");self.button(row,"Switch LIVE",self.retask,side="left",accent=True)
        ttk.Label(p,text="2. Select a controller",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        for key,label in (("classical","Classical DLS"),("pose","Pose-aware classical"),("bc","Behaviour cloning"),("act","ACT"),("diffusion","Diffusion"),("predictive","Predictive physics only"),("hybrid","Hybrid physics + learned"),("custom","My combination")):
            w=ttk.Radiobutton(p,text=label,variable=self.method,value=key,command=self.switch);w.pack(anchor="w");self.manual.append(w)
        row=ttk.Frame(p);row.pack(fill="x",pady=4)
        ttk.Label(row,text="Hybrid base").pack(side="left")
        w=ttk.Combobox(row,textvariable=self.base,values=LEARNED,state="readonly",width=10);w.pack(side="left",padx=4);self.manual.append(w)
        w.bind("<<ComboboxSelected>>",lambda _:self.switch() if self.method.get()=="hybrid" else None)
        ttk.Button(row,text="Load weights",command=self.pick_model).pack(side="right")
        ttk.Label(p,textvariable=self.load_status,wraplength=440).pack(anchor="w")
        ttk.Label(p,text="3. Challenge it live",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        self.slider(p,"Requested table height (cm)",self.height,70,94)
        self.button(p,"Move table (2 mm per step)",self.apply,accent=True)
        self.slider(p,"Reach X offset (cm)",self.x,-5,5);self.slider(p,"Reach Y offset (cm)",self.shift,-7,7);self.slider(p,"Reach Z offset (cm)",self.z,-3,8)
        self.button(p,"Apply target offsets",self.move_target)
        self.slider(p,"Push goal X (cm)",self.goalx,40,58);self.slider(p,"Push goal Y (cm)",self.goaly,10,28)
        self.button(p,"Move push goal",self.apply_goal)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Label(row,text="Reset seed").pack(side="left");ttk.Entry(row,textvariable=self.seed,width=12).pack(side="left")
        self.button(p,"Explore / recover",self.explore,accent=True)
        w=ttk.Checkbutton(p,text="Auto recovery on stall (explicit assisted run)",variable=self.auto_recovery);w.pack(anchor="w");self.manual.append(w)
        ttk.Label(p,text="4. Inspect the decision",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        ttk.Label(p,textvariable=self.contribution,wraplength=440,justify="left").pack(anchor="w")
        self.candidates=ttk.Treeview(p,columns=("name","error","hit","cost"),show="headings",height=6)
        for k,title,w in (("name","Candidate",120),("error","Pred. m",75),("hit","Contact",75),("cost","Cost",75)):
            self.candidates.heading(k,text=title);self.candidates.column(k,width=w,anchor="center")
        self.candidates.pack(fill="x")
        ttk.Label(p,text="Actual error (m; definition changes by stage)").pack(anchor="w")
        self.errorplot=tk.Canvas(p,height=160,bg="white",highlightthickness=0);self.errorplot.pack(fill="x")
        self.eventlog=tk.Text(p,height=5,width=30,wrap="word");self.eventlog.pack(fill="x")
        self.joints=ttk.Treeview(p,columns=("q","dq"),show="tree headings",height=14)
        self.joints.heading("#0",text="Arm joint");self.joints.column("#0",width=120)
        for k in ("q","dq"):self.joints.heading(k,text=k);self.joints.column(k,width=90)
        for side in ("L","R"):
            for j in range(7):self.joints.insert("","end",iid=side+str(j),text=f"{side} / joint {j+1}")
        self.joints.pack(fill="x")
        p=self.pages["Teleop"].body
        ttk.Label(p,text="Teach the robot by moving its hands",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,text="Select an arm and jog in world X/Y/Z. +X forward, +Y robot left, +Z up. Buttons move a Cartesian target; a bounded controller moves the joints.",wraplength=440).pack(anchor="w",pady=5)
        self.button(p,"Take manual control",self.take_manual,accent=True)
        row=ttk.Frame(p);row.pack(fill="x")
        for side in ("left","right"):ttk.Radiobutton(row,text=side.title(),variable=self.arm,value=side).pack(side="left",padx=6)
        self.slider(p,"Jog increment (cm)",self.jog_cm,.5,3)
        for axis,name in enumerate(("X forward","Y lateral","Z up")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            self.button(row,name+" −",lambda a=axis:self.jog(a,-1),side="left")
            self.button(row,name+" +",lambda a=axis:self.jog(a,1),side="left")
        ttk.Label(p,text="Keyboard: W/S = X, A/D = Y, R/F = Z. Click inside the Teleop tab first. No held-key motion after release.",wraplength=440).pack(anchor="w",pady=5)
        ttk.Label(p,textvariable=self.tele_status,wraplength=440).pack(anchor="w")
        self.button(p,"Start recording",self.start_record)
        self.button(p,"Save recording",self.save_record)
        self.button(p,"Return to autonomy",self.end_manual)
        for key,a,direction in (("w",0,1),("s",0,-1),("a",1,1),("d",1,-1),("r",2,1),("f",2,-1)):
            self.root.bind("<KeyPress-"+key+">",lambda e,a=a,d=direction:self.key_jog(e,a,d),add="+")
        p=self.pages["Tasks"].body
        ttk.Label(p,text="Compose your own task",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,text="Reach: independent left/right XYZ targets; Z above table. Push: block start and destination XY. Metres. Consecutive push stages keep the same block. Up to 12 stages.",wraplength=440,justify="left").pack(anchor="w",pady=5)
        self.plan_text=tk.Text(p,width=30,height=19,wrap="none",font="TkFixedFont");self.plan_text.pack(fill="x")
        self.put_plan(self.custom_plan)
        row=ttk.Frame(p);row.pack(fill="x")
        self.button(row,"Add reach",lambda:self.add_stage("reach"),side="left");self.button(row,"Add push",lambda:self.add_stage("push"),side="left")
        self.button(p,"Copy selected preset",self.copy_preset)
        self.button(p,"Validate and select",self.use_plan,accent=True)
        row=ttk.Frame(p);row.pack(fill="x")
        self.button(row,"Save JSON",self.save_plan,side="left");self.button(row,"Open JSON",self.open_plan,side="left")
        p=self.pages["Combine"].body
        ttk.Label(p,text="Choose action generators",style="Section.TLabel").pack(anchor="w")
        for k,v in self.source_flags.items():
            w=ttk.Checkbutton(p,text=k.upper(),variable=v);w.pack(anchor="w");self.manual.append(w)
        ttk.Label(p,text="Choose how to combine them",style="Section.TLabel").pack(anchor="w",pady=6)
        for k,label in (("direct","Direct (one source)"),("blend","Mean blend"),("predict","Predict and rank alternatives")):
            w=ttk.Radiobutton(p,text=label,value=k,variable=self.strategy);w.pack(anchor="w");self.manual.append(w)
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        ttk.Label(row,text="Lookahead (50 ms intervals)").pack(side="left")
        w=ttk.Spinbox(row,from_=1,to=4,textvariable=self.lookahead,width=4);w.pack(side="right");self.manual.append(w)
        w=ttk.Checkbutton(p,text="Reject predicted table contacts",variable=self.guard);w.pack(anchor="w");self.manual.append(w)
        self.button(p,"Apply custom controller",self.use_controller,accent=True)
        ttk.Label(p,text="Predictions use exact simulator state. Guard is an experimental short-horizon check, not a safety guarantee.",wraplength=440).pack(anchor="w")
        p=self.pages["Train / test"].body
        ttk.Label(p,text="Design an experiment matrix",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,text="Choose training tasks separately from evaluation tasks. Models share the same expert dataset. Viewer previews real rollouts, and the loss plot shows optimisation.",wraplength=440).pack(anchor="w")
        for title,flags in (("Collect demonstrations on",self.training_tasks),("Evaluate on",self.matrix_tasks),("Compare controllers",self.matrix_methods)):
            group=ttk.LabelFrame(p,text=title);group.pack(fill="x",pady=4)
            for k,v in flags.items():ttk.Checkbutton(group,text=PRESETS[k]["name"] if k in PRESETS else k.upper(),variable=v).pack(anchor="w")
        group=ttk.LabelFrame(p,text="Train learned sources");group.pack(fill="x",pady=4)
        for k,v in self.selected.items():ttk.Checkbutton(group,text=k.upper(),variable=v).pack(side="left",padx=4)
        form=ttk.LabelFrame(p,text="Run parameters");form.pack(fill="x",pady=4);form.columnconfigure(1,weight=1)
        for i,(k,v) in enumerate(self.params.items()):
            ttk.Label(form,text=k.title()).grid(row=i,column=0,sticky="w",pady=3);ttk.Entry(form,textvariable=v).grid(row=i,column=1,sticky="ew")
        ttk.Label(p,text="Disturbances: none, height, target. Heights in metres. Failed demos excluded by default.",wraplength=440).pack(anchor="w")
        ttk.Checkbutton(p,text="Show worker preview",variable=self.follow).pack(anchor="w")
        ttk.Checkbutton(p,text="Allow failed demos (exploratory)",variable=self.allow_incomplete).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        ttk.Button(row,text="Train + compare",command=lambda:self.start_job(False),style="Accent.TButton").pack(side="left")
        ttk.Button(row,text="Evaluate only",command=lambda:self.start_job(True)).pack(side="left")
        ttk.Button(row,text="Stop",command=self.stop_job).pack(side="right")
        ttk.Progressbar(p,variable=self.progress,maximum=100).pack(fill="x")
        ttk.Label(p,textvariable=self.job_status,wraplength=440).pack(anchor="w",pady=5)
        self.lossplot=tk.Canvas(p,height=190,bg="white",highlightthickness=0);self.lossplot.pack(fill="x")
        p=self.pages["Evidence"].body
        ttk.Label(p,text="Measured task × controller results",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,text="Success requires all stages. Compare hybrid with predictive-only to isolate learned proposals; inspect stops and contacts too.",wraplength=440).pack(anchor="w")
        self.result=ttk.Treeview(p,columns=("task","h","change","method","ok","stages","hit","stop"),show="headings",height=14)
        for k,title,w in (("task","Task",145),("h","m",45),("change","Change",65),("method","Policy",75),("ok","Success",65),("stages","Stages",65),("hit","Hit",45),("stop","Stop",45)):
            self.result.heading(k,text=title);self.result.column(k,width=w,anchor="center")
        self.result.pack(fill="x")
        sb=ttk.Scrollbar(p,orient="horizontal",command=self.result.xview);sb.pack(fill="x");self.result.configure(xscrollcommand=sb.set)
        self.resultpath=ttk.Label(p,text="No results yet",wraplength=440);self.resultpath.pack(anchor="w")
        ttk.Button(p,text="Open visual report",command=self.open_report).pack(anchor="w",pady=4)
        ttk.Button(p,text="Open saved summary",command=self.open_results).pack(anchor="w")
        self.logtext=tk.Text(self.pages["Logs"].body,width=35,height=25,wrap="word",bg="#142231",fg="#e2e8f0");self.logtext.pack(fill="x")
        ttk.Label(r,text="Simulation only · fixed pelvis · wrist pushers · v3",padding=(8,3),style="Muted.TLabel").pack(fill="x")

    def open_contact_lab(self):
        self.paused=True
        subprocess.Popen([sys.executable,'-m','embodiedforge.contact_lab'])

    def quick_help(self):
        messagebox.showinfo("EmbodiedForge quick start",GUIDE,parent=self.root)

    def update_camera(self):
        if not self.monitor.window.winfo_viewable():return
        with self.native.guard():
            self.monitor.update(self.obs,preview=self.previewing,manual=self.manual_targets if self.manual_mode else None)

    def take_manual(self):
        if self.worker:return
        self.paused=True;self.manual_mode=True;self.recovery.active=False
        self.manual_targets=self.obs["tips"].copy();self.jog_remaining=0
        self.tele_status.set("Manual mode: choose an arm and jog. Autonomous controller paused.")
        self.update_ui()

    def end_manual(self):
        self.paused=True;self.manual_mode=False;self.jog_remaining=0;self.finish_record()
        self.manual_targets=None;self.tele_status.set("Autonomy available; press Run to resume.")
        self.update_ui()

    def key_jog(self,event,axis,direction):
        if self.tabs.select()!=str(self.pages["Teleop"]) or isinstance(event.widget,(tk.Entry,tk.Text,ttk.Entry,ttk.Combobox)):return
        self.jog(axis,direction);return "break"

    def jog(self,axis,direction):
        if self.worker:return
        if not self.manual_mode:self.take_manual()
        if self.env.contact() or self.env.failure in ("Robot–table contact","Block fell"):
            self.tele_status.set("Physical failure — reset before jogging");return
        i=0 if self.arm.get()=="left" else 1
        target=self.manual_targets.copy();target[i,axis]+=direction*self.jog_cm.get()/100
        if not (.15<=target[i,0]<=.65 and abs(target[i,1])<=.45 and self.env.height+.035<=target[i,2]<=1.40):
            self.tele_status.set("Jog rejected: target outside configured workspace");return
        self.manual_targets=target;self.jog_remaining=12;self.paused=False
        self.reason="Manual Cartesian jog";self.tele_status.set("Executing guarded jog")
        self.update_ui()

    def start_record(self):
        if self.worker:return
        if not self.manual_mode:self.take_manual()
        self.demo_obs=[];self.demo_actions=[]
        self.demo_meta={"protocol":PROTOCOL,"plan":deepcopy(self.env.plan),"seed":int(self.env.seed),"height_m":self.env.height,"start_step":self.env.step_count}
        self.recording=True;self.tele_status.set("Recording manual task observations and actions")

    def finish_record(self):
        if self.recording:
            self.demo_meta.update(success=bool(self.env.done and not self.env.failure),failure=self.env.failure,steps=len(self.demo_actions))
        self.recording=False

    def save_record(self):
        self.finish_record()
        if not self.demo_obs:
            self.tele_status.set("No recorded actions yet");return
        path=filedialog.asksaveasfilename(defaultextension=".npz",filetypes=[("Demonstration","*.npz")])
        if path:
            meta=dict(self.demo_meta)
            np.savez_compressed(path,observations=np.asarray(self.demo_obs,np.float32),actions=np.asarray(self.demo_actions,np.float32),metadata=json.dumps(meta))
            self.tele_status.set(f"Saved {len(self.demo_actions)} steps. Inspect success before using as training data.")

    def apply_goal(self):
        if self.worker:return
        self.finish_record();super().apply_goal()

    def explore(self):
        if self.worker:return
        self.manual_mode=False;self.manual_targets=None;self.finish_record()
        with self.native.guard():
            ok=self.recovery.start(self.env,self.obs,"operator request")
            self.obs=self.env.obs
        self.paused=not ok;self.reason=self.recovery.reason
        self.event(self.reason);self.update_ui()

    def put_plan(self,p):
        self.plan_text.delete("1.0","end");self.plan_text.insert("1.0",json.dumps(p,indent=2))
    def read_plan(self):return validate_plan(json.loads(self.plan_text.get("1.0","end")))
    def plan_for(self,k):return deepcopy(self.custom_plan if k=="custom" else PRESETS[k])
    def add_stage(self,k):
        try:
            p=self.read_plan();p["stages"].append(reach() if k=="reach" else push());self.put_plan(validate_plan(p))
        except Exception as e:messagebox.showerror("Task",str(e))
    def copy_preset(self):self.put_plan(self.plan_for(self.task.get()))
    def use_plan(self):
        try:self.custom_plan=self.read_plan();self.task.set("custom");self.tabs.select(self.pages["Live"])
        except Exception as e:messagebox.showerror("Task",str(e))
    def save_plan(self):
        try:
            p=self.read_plan();path=filedialog.asksaveasfilename(defaultextension=".json")
            if path:Path(path).write_text(json.dumps(p,indent=2),encoding="utf-8")
        except Exception as e:messagebox.showerror("Task",str(e))
    def open_plan(self):
        path=filedialog.askopenfilename(filetypes=[("Task JSON","*.json")])
        if path:
            try:self.put_plan(validate_plan(json.loads(Path(path).read_text(encoding="utf-8"))))
            except Exception as e:messagebox.showerror("Task",str(e))
    def config_for(self,k):
        if k=="custom":c=dict(sources=[s for s,v in self.source_flags.items() if v.get()],strategy=self.strategy.get(),horizon=self.lookahead.get(),guard=self.guard.get() if self.strategy.get()=="predict" else False)
        else:
            c=deepcopy(CONTROLLERS[k])
            if k=="hybrid":c["sources"]=["pose",self.base.get()]
        return validate_controller(c)
    def use_controller(self):
        try:self.config_for("custom");self.method.set("custom");self.switch();self.tabs.select(self.pages["Live"])
        except Exception as e:messagebox.showerror("Controller",str(e))
    def available(self):return all(s not in LEARNED or s in self.models for s in self.active_config["sources"])
    def switch(self):
        if self.worker:return
        if self.manual_mode:self.end_manual()
        self.recovery=Recovery()
        try:
            self.active_config=self.config_for(self.method.get())
            if not self.available():self.paused=True;self.reason="Train/load missing action sources first"
            else:self.reason="Controller switched — same robot state"
            self.event("Controller "+self.method.get());self.update_ui()
        except Exception as e:self.fail(str(e))
    def reset(self):
        if self.worker:return
        self.end_manual();self.recovery=Recovery()
        try:
            seed=int(self.seed.get())
            if seed<0:raise ValueError("Nonnegative seed required")
            with self.native.guard():self.obs=self.env.reset_plan(self.plan_for(self.task.get()),self.height.get()/100,seed)
            for model in self.models.values():
                if hasattr(model,"reset_rng"):model.reset_rng(seed)
            self.x.set(0);self.shift.set(0);self.z.set(0);self.goalx.set(self.env.goal[0]*100);self.goaly.set(self.env.goal[1]*100)
            self.paused=True;self.errors={"Tracking":[]};self.timeline=[];self.details={"selected":"—","scores":[]}
            self.reason="Reset — press Run";self.event("Reset");self.update_ui()
        except Exception as e:self.fail(str(e))
    def move_target(self):
        self.finish_record()
        if self.env.task=="push":self.apply_goal()
        else:self.intervention(lambda:self.env.shift_targets(self.x.get()/100,self.shift.get()/100,self.z.get()/100),"Targets shifted")
    def retask(self):
        if self.worker:return
        if self.manual_mode:self.end_manual()
        self.recovery=Recovery()
        self.intervention(lambda:self.env.switch_plan(self.plan_for(self.task.get())),"Task switched live")
        self.goalx.set(self.env.goal[0]*100);self.goaly.set(self.env.goal[1]*100)
        self.x.set(0);self.shift.set(0);self.z.set(0)
    def run(self):
        if self.manual_mode:
            self.tele_status.set("Use jog controls, or Return to autonomy and press Run.")
            return
        if self.recovery.active and not self.env.failure and not self.env.done:
            self.paused=False;return
        super().run()

    def step(self):
        if self.manual_mode:
            self.tele_status.set("Use a jog button for manual motion.")
            return
        super().step()

    def apply(self):
        if self.recording:
            self.finish_record();self.tele_status.set("Recording ended before geometry change.")
        def change():
            self.env.request_height(self.height.get()/100);return self.env.obs
        self.intervention(change,"Table motion requested")

    def advance(self):
        try:
            with self.native.guard():
                if self.env.contact():self.env.failure="Robot–table contact"
                else:
                    self.obs=self.env.prepare_step()
                    if self.manual_mode:
                        a,self.details=jog_action(self.env,self.obs,self.manual_targets)
                    else:
                        if self.auto_recovery.get() and (self.recovery.stall(self.env,self.obs) or (self.recovery.active and self.recovery.remaining<=0)):
                            if not self.recovery.start(self.env,self.obs,"stalled progress"):
                                self.paused=True;self.reason=self.recovery.reason;return
                            self.obs=self.env.obs;self.reason=self.recovery.reason
                        if self.recovery.active and self.recovery.remaining<=0:
                            self.paused=True;self.reason="Recovery attempt ended; inspect or try again";return
                        a,self.details=self.recovery.action(self.env,self.obs,self.active_config,self.models)
                        if self.details["blocked"] and self.auto_recovery.get() and self.recovery.start(self.env,self.obs,"candidate rejected"):
                            self.obs=self.env.obs;self.reason=self.recovery.reason
                            a,self.details=self.recovery.action(self.env,self.obs,self.active_config,self.models)
                    if self.details["blocked"]:
                        self.env.failure=self.details["selected"]
                    else:
                        if self.recording and self.manual_mode:
                            self.demo_obs.append(self.obs["features"].copy());self.demo_actions.append(a.copy())
                        self.obs,_=self.env.step_task(a,prepared=True)
                    if self.manual_mode:self.jog_remaining-=1
                e=self.env.error()
            self.errors["Tracking"].append(e);self.errors["Tracking"]=self.errors["Tracking"][-300:]
            if self.env.failure:self.paused=True;self.reason=self.env.failure;self.finish_record()
            elif self.env.done:self.paused=True;self.reason="Task completed";self.recovery.active=False;self.finish_record()
            elif self.manual_mode and (self.jog_remaining<=0 or np.max(np.linalg.norm(self.obs["tips"]-self.manual_targets,axis=1))<.008):
                self.paused=True;self.tele_status.set("Jog ended; select next movement")
            elif self.env.step_count>=600:self.paused=True;self.reason="Manual limit reached"
            self.update_ui()
        except Exception as e:self.fail(str(e))
    def update_ui(self):
        if self.closed:return
        if self.previewing and self.last_preview:
            d=self.last_preview;self.stage.set("WORKER PREVIEW");self.status.set(f"{d['stage']}\n{d['phase']} | error {d['error']:.3f}m")
        else:
            self.stage.set(f"{self.env.completed}/{len(self.env.plan['stages'])} complete · {self.env.stage.upper()}")
            pending="" if self.env.requested_height is None else f" → {100*self.env.requested_height:.1f}cm"+(" (blocked)" if self.env.height_blocked else "")
            self.status.set(f"{self.env.plan['name']} | {'PAUSED' if self.paused else 'RUNNING'}\n{self.reason}\n{self.method.get()} | {100*self.env.height:.1f}cm{pending} | step {self.env.step_count}\nError {self.env.error():.3f}m | vision {self.obs['valid']}")
            self.contribution.set("Sources: "+", ".join(self.active_config["sources"])+"\nSelected: "+self.details.get("selected","—")+f"\nRecovery attempts: {self.recovery.attempts}/3")
            for row in self.candidates.get_children():self.candidates.delete(row)
            for r in self.details.get("scores",[]):self.candidates.insert("","end",values=(r["name"],f"{r['predicted_error_m']:.3f}",str(r["contact"]),f"{r['score']:.4f}"))
            for i,k in enumerate([s+str(j) for s in ("L","R") for j in range(7)]):self.joints.item(k,values=(f"{self.obs['q'][i]:.3f}",f"{self.obs['dq'][i]:.3f}"))
            plot(self.errorplot,self.errors,True)
        self.update_camera()
    def load_checkpoint(self,path):
        payload=torch.load(path,map_location="cpu",weights_only=True)
        if payload.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Train a v3 checkpoint; older checkpoints are incompatible")
        m,model=load_model(path);self.models[m]=model;self.paths[m]=str(Path(path).resolve());self.load_status.set("Loaded: "+", ".join(self.models))
    def start_job(self,evaluate_only):
        if self.worker:return
        self.end_manual();self.recovery=Recovery()
        try:
            p={k:v.get() for k,v in self.params.items()}
            methods=[] if evaluate_only else [m for m,v in self.selected.items() if v.get()]
            if not evaluate_only and not methods:raise ValueError("Select a learner")
            cs={k:self.config_for(k) for k,v in self.matrix_methods.items() if v.get()}
            missing=[k for k,c in cs.items() if any(m in LEARNED and m not in set(methods)|set(self.models) for m in c["sources"])]
            for k in missing:del cs[k]
            if missing:self.log("Omitted unavailable controllers: "+", ".join(missing))
            spec=validate_spec(dict(plans=[self.plan_for(k) for k,v in self.matrix_tasks.items() if v.get()],
                train_plans=[self.plan_for(k) for k,v in self.training_tasks.items() if v.get()],controllers=cs,
                train_methods=methods,checkpoints=list(self.paths.values()),heights=[float(x) for x in p["heights"].split(",")],
                train_height=float(p["height"]),jitter=float(p["jitter"]),disturbances=[x.strip() for x in p["disturbances"].split(",")],
                allow_incomplete=self.allow_incomplete.get(),**{k:int(p[k]) for k in ("demos","epochs","steps","trials")}))
            if methods and not spec["train_plans"]:raise ValueError("Select training tasks")
            stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            out=Path("runs/composable-v3")/stamp;inp=Path("runs/v3-specs")/(stamp+".json")
            inp.parent.mkdir(parents=True,exist_ok=True);inp.write_text(json.dumps(spec,indent=2),encoding="utf-8")
            cmd=[sys.executable,"-u","-m","embodiedforge.matrix_run","--spec",str(inp),"--out",str(out),"--preview"]
            self.paused=True
            with self.native.guard():self.saved=state_snapshot(self.env)
            self.losses={};self.progress.set(0);self.job_status.set("Starting worker");self.log(subprocess.list2cmdline(cmd))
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
    def results(self,rows,path):
        for i in self.result.get_children():self.result.delete(i)
        for d in rows:self.result.insert("","end",values=(d["task"],f"{d['height_m']:.2f}",d["disturbance"],d["method"],f"{d['successes']}/{d['n']}",f"{d['stages_completed']}/{d['stages_total']}",d["contacts"],d["blocked"]))
        p=Path(path);self.report_path=(p if p.is_dir() else p.parent)/"report.html";self.resultpath.configure(text=str(path))

def main():
    p=argparse.ArgumentParser();p.add_argument("--ui-scale",type=float,default=1.);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    if not .8<=a.ui_scale<=1.6:p.error("UI scale .8–1.6")
    enable_dpi();torch.set_num_threads(2);root=tk.Tk();app=Studio(root,a.ui_scale,a.smoke);errors=[]
    if a.smoke:
        def check():
            try:
                app.step();assert app.env.step_count==1
                app.take_manual();app.start_record();app.jog(2,1)
                app.advance()
                assert app.manual_mode and len(app.demo_actions)==1
                app.end_manual();assert not app.manual_mode and not app.recording
                app.reset();app.step()
                app.show_camera();root.update_idletasks();app.monitor.camera.set("Overhead (policy)");app.update_camera()
                assert app.monitor.last is not None
                app.monitor.window.withdraw()
                app.explore();assert app.recovery.attempts==1
                app.reset();app.step()
                q=app.env.data.qpos[app.env.qids].copy()
                app.task.set("sort");app.retask();assert app.env.task=="push" and np.allclose(q,app.env.data.qpos[app.env.qids])
                app.task.set("reach");app.reset()
                app.source_flags["act"].set(False);app.use_controller();assert app.active_config["sources"]==["pose"]
                app.step();assert app.details["scores"]
                app.add_stage("reach");app.use_plan();assert len(app.custom_plan["stages"])==4
                app.task.set("reach");app.reset()
                app.params["steps"].set("3");app.params["epochs"].set("1");app.params["demos"].set("1");app.params["disturbances"].set("none")
                app.allow_incomplete.set(True);app.start_job(False);assert app.worker
                deadline=time.monotonic()+100
                def finish():
                    if app.worker and time.monotonic()<deadline:root.after(200,finish);return
                    try:
                        assert app.worker is None and "Completed" in app.job_status.get(),app.job_status.get()
                        assert "act" in app.models and len(app.result.get_children())==5
                        print("Studio live task/controller composition and GUI training matrix passed",flush=True)
                    except Exception as e:errors.append(e)
                    finally:app.close()
                root.after(200,finish)
            except Exception as e:errors.append(e);app.close()
        root.after(500,check)
    root.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
