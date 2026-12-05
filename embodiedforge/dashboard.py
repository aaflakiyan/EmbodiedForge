"""EmbodiedForge desktop laboratory: live MuJoCo, camera, telemetry and training."""
import argparse
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
import json
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import mujoco
import torch
from .g1 import G1Env, RATE, JOINTS
from .lab import METHODS, load_model, policy_action
from .desktop import Viewport, ScrollPage, window_layout, style_ui, fit_image

COLORS={"classical":"#334155","bc":"#8b5cf6","act":"#2563eb","diffusion":"#d97706","hybrid":"#059669"}

def parse_heights(s):
    result=list(dict.fromkeys(float(x.strip()) for x in s.split(",") if x.strip()))
    if not result or any(not .60<=x<=1.02 for x in result): raise ValueError("Heights must be .60–1.02 m")
    return result

def photo(rgb):
    a=np.ascontiguousarray(rgb,dtype=np.uint8)
    h,w=a.shape[:2]
    return tk.PhotoImage(data=f"P6 {w} {h} 255\n".encode()+a.tobytes(),format="PPM")

def plot(canvas,series,log=False):
    canvas.delete("all")
    w=max(canvas.winfo_width(),260);h=max(canvas.winfo_height(),120)
    all_y=[y for v in series.values() for y in v if np.isfinite(y)]
    canvas.create_line(38,10,38,h-24,w-8,h-24,fill="#94a3b8")
    if not all_y:
        canvas.create_text(w/2,h/2,text="No data yet",fill="#64748b");return
    lo=min(all_y);hi=max(all_y)
    if log: lo=0
    if hi-lo<1e-8: hi=lo+.01
    n=max(2,max(map(len,series.values())))
    for y in (lo,hi):
        yy=h-24-(y-lo)/(hi-lo)*(h-34)
        canvas.create_text(34,yy,text=f"{y:.3g}",anchor="e",fill="#475569",font=("TkDefaultFont",8))
    for k,values in series.items():
        points=[]
        for i,y in enumerate(values):
            points.extend((38+i*(w-46)/(n-1),h-24-(y-lo)/(hi-lo)*(h-34)))
        col=COLORS.get(k,"#0f766e" if k=="Left" else "#be185d")
        if len(points)>=4: canvas.create_line(*points,fill=col,width=2)
        elif points: canvas.create_oval(points[0]-2,points[1]-2,points[0]+2,points[1]+2,fill=col)
    canvas.create_text(42,h-10,text=" / ".join(series),anchor="w",fill="#475569",font=("TkDefaultFont",8))

class Lab:
    def __init__(self,root,smoke=False,scale=1.,quality=1440):
        self.root=root; self.closed=False
        self.env=G1Env()
        # The sensor renderer already exists; enlarge capacity before creating the separate viewport.
        self.env.model.vis.global_.offwidth=max(self.env.model.vis.global_.offwidth,quality)
        self.env.model.vis.global_.offheight=max(self.env.model.vis.global_.offheight,quality)
        self.quality=quality;self.scale=scale
        self.geometry_pair=window_layout(root.winfo_screenwidth(),root.winfo_screenheight())
        self.last_render=0.;self.frame_period=.10
        self.models={};self.paths={};self.process=None;self.events=SimpleQueue()
        self.errors={"Left":[],"Right":[]};self.losses={}
        self.paused=True;self.stable=0;self.steps=0;self.choice="-";self.latency=0
        self.last_action=np.zeros(14);self.obs=self.env.reset(.80,10000)
        self.reason="Ready — press Run"
        self.height=tk.DoubleVar(value=.80);self.seed=tk.StringVar(value="10000")
        self.method=tk.StringVar(value="classical");self.base=tk.StringVar(value="act")
        self.speed=tk.DoubleVar(value=1);self.x=tk.DoubleVar(value=self.env.x)
        self.yshift=tk.DoubleVar(value=0)
        self.status=tk.StringVar();self.metrics=tk.StringVar();self.trainstatus=tk.StringVar(value="No active training job")
        self.progress=tk.DoubleVar(value=0);self.selected={m:tk.BooleanVar(value=m=="act") for m in METHODS}
        self.params={k:tk.StringVar(value=v) for k,v in {
            "demos":"40","epochs":"20","lr":"0.0003","batch_size":"64","seed":"0",
            "steps":"120","trials":"5","train_heights":"0.80","test_heights":"0.70,0.75,0.80,0.85,0.90"}.items()}
        self.success_only=tk.BooleanVar(value=False);self.evaluate=tk.BooleanVar(value=True)
        self._layout()
        self.viewport=Viewport(root,self.env,self.status,self.geometry_pair[0],quality)
        self.root.update_idletasks()
        legacy=Path("runs/g1/act.pt")
        if legacy.is_file() and not smoke:
            try:self.load_checkpoint(legacy)
            except Exception as e:self.log("Checkpoint not loaded: "+str(e))
        self.render()
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(25,self.tick)

    def _layout(self):
        r=self.root;r.title("EmbodiedForge | Experiment control")
        r.geometry("%dx%d+%d+%d"%self.geometry_pair[1]);r.minsize(460,440)
        style_ui(r,self.scale)
        top=ttk.Frame(r,padding=(14,10));top.pack(fill="x")
        ttk.Label(top,text="EmbodiedForge",style="Title.TLabel").pack(anchor="w")
        ttk.Label(top,text="G1 research workstation  /  simulation only",style="Muted.TLabel").pack(anchor="w")
        tools=ttk.Frame(r,padding=(10,0));tools.pack(fill="x")
        ttk.Button(tools,text="Show simulation",command=lambda:self.viewport.show()).pack(side="left",padx=2)
        ttk.Button(tools,text="Arrange windows",command=self.arrange).pack(side="left",padx=2)
        ttk.Button(tools,text="Reset view",command=lambda:self.viewport.preset("orbit")).pack(side="left",padx=2)
        statusbox=ttk.LabelFrame(r,text="Live experiment",padding=8);statusbox.pack(fill="x",padx=12,pady=8)
        ttk.Label(statusbox,textvariable=self.metrics,style="Metric.TLabel").pack(anchor="w")
        ttk.Label(statusbox,textvariable=self.status,justify="left").pack(anchor="w")
        toolbar=ttk.Frame(statusbox);toolbar.pack(fill="x",pady=(6,0))
        for label,cmd in (("Run",self.run),("Pause",self.pause),("Step",self.step_once),("Reset",self.reset)):
            ttk.Button(toolbar,text=label,command=cmd,style="Accent.TButton" if label=="Run" else "TButton").pack(side="left",expand=True,fill="x",padx=2)
        right=ttk.Notebook(r);right.pack(fill="both",expand=True,padx=12,pady=(0,8));self.tabs=right
        pages={name:ScrollPage(right) for name in ("Control","Sensors","Training","Results","Logs")}
        for name,page in pages.items():right.add(page,text=name)
        sim=pages["Control"].body;train=pages["Training"].body;results=pages["Results"].body;logtab=pages["Logs"].body
        telemetry=pages["Sensors"].body
        self.sensor_page=pages["Sensors"]
        ttk.Label(telemetry,text="Live RGB-D observations",style="Section.TLabel").pack(anchor="w")
        ttk.Label(telemetry,text="Actual sensor resolution 192 × 192; enlarged for inspection.",style="Muted.TLabel",wraplength=440).pack(anchor="w",pady=(0,6))
        cameras=ttk.Frame(telemetry);cameras.pack(fill="x")
        for i,name in enumerate(("RGB camera","Depth (near = light)")):
            f=ttk.Frame(cameras);f.pack(side="left",fill="both",expand=True,padx=3)
            ttk.Label(f,text=name,style="Section.TLabel").pack(anchor="w")
            label=ttk.Label(f,anchor="center");label.pack(fill="x")
            if i==0:self.rgb=label
            else:self.depth=label
        ttk.Label(telemetry,text="Hand-to-target error (m; scoring ground truth)",style="Section.TLabel").pack(anchor="w",pady=(12,2))
        self.errorplot=tk.Canvas(telemetry,height=190,bg="white",highlightthickness=0);self.errorplot.pack(fill="x")
        right.bind("<<NotebookTabChanged>>",lambda _:self.render())
        ttk.Label(sim,text="Choose a controller. Switching resets to matched initial conditions.",wraplength=440,style="Muted.TLabel").pack(anchor="w",pady=(0,8))
        ttk.Label(sim,text="Controller and environment",style="Section.TLabel").pack(anchor="w")
        for m in ("classical",*METHODS,"hybrid"):
            ttk.Radiobutton(sim,text={"bc":"Behaviour cloning (MLP)","act":"ACT-style CVAE","diffusion":"Diffusion Policy (compact DDPM)","classical":"Classical DLS","hybrid":"Hybrid predictive selection"}[m],variable=self.method,value=m,command=self.switch).pack(anchor="w")
        line=ttk.Frame(sim);line.pack(fill="x",pady=3)
        ttk.Label(line,text="Hybrid learned base").pack(side="left")
        ttk.Combobox(line,textvariable=self.base,values=METHODS,state="readonly",width=12).pack(side="left",padx=5)
        ttk.Button(line,text="Load model…",command=self.pick_checkpoint).pack(side="right")
        self.loaded=ttk.Label(sim,text="Loaded: none",wraplength=420);self.loaded.pack(anchor="w")
        ttk.Separator(sim).pack(fill="x",pady=12)
        ttk.Label(sim,text="Environment and disturbances",style="Section.TLabel").pack(anchor="w")
        ttk.Label(sim,text="Edit geometry, then Apply geometry to change the current scene without resetting the robot.",wraplength=440,style="Muted.TLabel").pack(anchor="w",pady=5)
        self.slider(sim,"Table height (m)",self.height,.60,1.02)
        self.slider(sim,"Target forward x (m)",self.x,.33,.48)
        self.slider(sim,"Target lateral shift (m)",self.yshift,-.10,.10)
        line=ttk.Frame(sim);line.pack(fill="x")
        ttk.Button(line,text="Apply geometry",command=self.apply).pack(side="left")
        ttk.Label(line,text="Seed").pack(side="left",padx=5)
        ttk.Entry(line,textvariable=self.seed,width=9).pack(side="left")
        ttk.Button(line,text="Reset",command=self.reset).pack(side="right")
        self.slider(sim,"Playback speed",self.speed,.25,2)
        ttk.Separator(sim).pack(fill="x",pady=12)
        ttk.Label(sim,text="Experiment workflow",style="Section.TLabel").pack(anchor="w")
        ttk.Label(sim,text="1. Select a controller and reset.\n2. Press Run or Step and watch the simulation.\n3. Apply a new table height, then Run to test adaptation.\n4. Inspect Sensors or use Training for paired comparisons.",justify="left",wraplength=440).pack(anchor="w",pady=6)
        ttk.Label(telemetry,text="Proprioception and command (rad / rad·s⁻¹)",style="Section.TLabel").pack(anchor="w",pady=(12,4))
        self.jointtree=ttk.Treeview(telemetry,columns=("q","dq","a"),height=14,show="tree headings")
        self.jointtree.heading("#0",text="Joint");self.jointtree.column("#0",width=150)
        for k in ("q","dq","a"):
            self.jointtree.heading(k,text=k);self.jointtree.column(k,width=65,anchor="e")
        for side in ("L","R"):
            for j in JOINTS:self.jointtree.insert("","end",iid=side+j,text=side+" "+j)
        self.jointtree.pack(fill="x")
        ttk.Label(train,text="Train on simulated classical demonstrations",style="Section.TLabel").pack(anchor="w")
        ttk.Label(train,text="Choose one or several policies. All selected models share the same dataset. Hybrid reuses a trained model; classical has no training.",wraplength=450).pack(anchor="w",pady=4)
        for m in METHODS:ttk.Checkbutton(train,text=m.upper(),variable=self.selected[m]).pack(anchor="w")
        presets=ttk.Frame(train);presets.pack(fill="x",pady=(8,4))
        ttk.Button(presets,text="Quick test",command=lambda:self.preset("quick")).pack(side="left",padx=2)
        ttk.Button(presets,text="Height shift",command=lambda:self.preset("shift")).pack(side="left",padx=2)
        ttk.Button(presets,text="Diverse data",command=lambda:self.preset("diverse")).pack(side="left",padx=2)
        form=ttk.LabelFrame(train,text="Dataset and training configuration");form.pack(fill="x",pady=6);form.columnconfigure(1,weight=1)
        for i,(k,v) in enumerate(self.params.items()):
            ttk.Label(form,text=k.replace("_"," ").capitalize()).grid(row=i,column=0,sticky="w",pady=2)
            ttk.Entry(form,textvariable=v).grid(row=i,column=1,sticky="ew",padx=6)
        ttk.Checkbutton(train,text="Keep successful demonstrations only",variable=self.success_only).pack(anchor="w")
        ttk.Checkbutton(train,text="Evaluate after training",variable=self.evaluate).pack(anchor="w")
        line=ttk.Frame(train);line.pack(fill="x",pady=5)
        ttk.Button(line,text="Train selected",command=lambda:self.start_job("train")).pack(side="left")
        ttk.Button(line,text="Evaluate loaded",command=lambda:self.start_job("evaluate")).pack(side="left",padx=4)
        ttk.Button(line,text="Stop job",command=self.stop_job).pack(side="right")
        ttk.Progressbar(train,variable=self.progress,maximum=100).pack(fill="x")
        ttk.Label(train,textvariable=self.trainstatus,wraplength=450).pack(fill="x",pady=5)
        ttk.Label(train,text="Training loss (different objectives; not directly comparable)",wraplength=450,style="Section.TLabel").pack(anchor="w")
        self.lossplot=tk.Canvas(train,height=220,bg="white",highlightthickness=0);self.lossplot.pack(fill="x")
        ttk.Label(results,text="Paired-seed height generalisation",style="Section.TLabel").pack(anchor="w")
        ttk.Label(results,text="Success requires both tips within 4.5 cm for three steps, without table contact. Results are empirical, not assumed.",wraplength=450).pack(anchor="w",pady=6)
        cols=("height","method","n","success","error","contact")
        self.results=ttk.Treeview(results,columns=cols,show="headings",height=16)
        for k,title,width in zip(cols,("Height","Policy","N","Success","Error (m)","Contacts"),(65,85,35,70,75,70)):
            self.results.heading(k,text=title);self.results.column(k,width=width,anchor="center")
        self.results.pack(fill="x")
        ttk.Button(results,text="Open summary JSON…",command=self.open_summary).pack(anchor="w",pady=6)
        self.resultpath=ttk.Label(results,text="No results yet",wraplength=450);self.resultpath.pack(anchor="w")
        logframe=ttk.Frame(logtab);logframe.pack(fill="x")
        self.logs=tk.Text(logframe,wrap="word",height=24,width=30,font="TkFixedFont",bg="#142231",fg="#e2e8f0",insertbackground="white",padx=8,pady=8)
        logbar=ttk.Scrollbar(logframe,orient="vertical",command=self.logs.yview);logbar.pack(side="right",fill="y")
        self.logs.configure(yscrollcommand=logbar.set);self.logs.pack(fill="both",expand=True)
        ttk.Label(r,text="Research prototype • camera-derived marker targets • no hardware control • live plots use measured simulation values",padding=(12,3)).pack(fill="x")

    def slider(self,parent,label,var,lo,hi):
        row=ttk.Frame(parent);row.pack(fill="x",pady=2)
        heading=ttk.Frame(row);heading.pack(fill="x")
        ttk.Label(heading,text=label).pack(side="left")
        value=ttk.Label(heading,text=f"{var.get():.2f}",style="Metric.TLabel");value.pack(side="right")
        ttk.Scale(row,from_=lo,to=hi,variable=var).pack(fill="x",pady=(2,6))
        var.trace_add("write",lambda *_:value.configure(text=f"{var.get():.2f}"))

    def arrange(self):
        left,right=window_layout(self.root.winfo_screenwidth(),self.root.winfo_screenheight())
        self.root.geometry("%dx%d+%d+%d"%right)
        self.viewport.window.geometry("%dx%d+%d+%d"%left)
        self.viewport.show()

    def preset(self,name):
        values={"quick":{"demos":"5","epochs":"5","steps":"120","trials":"2","train_heights":".80","test_heights":".75,.80,.85"},
                "shift":{"demos":"40","epochs":"20","steps":"120","trials":"5","train_heights":".80","test_heights":".70,.75,.80,.85,.90"},
                "diverse":{"demos":"40","epochs":"20","steps":"120","trials":"5","train_heights":".75,.80,.85","test_heights":".70,.75,.80,.85,.90"}}[name]
        for k,v in values.items():self.params[k].set(v)
        self.trainstatus.set("Preset loaded; adjust parameters before training")

    def log(self,text):
        self.logs.insert("end",str(text)+"\n");self.logs.see("end")
        if int(self.logs.index("end-1c").split(".")[0])>2000:self.logs.delete("1.0","200.0")

    def load_checkpoint(self,path):
        method,model=load_model(path)
        self.models[method]=model;self.paths[method]=str(Path(path).resolve())
        self.loaded.configure(text="Loaded: "+", ".join(self.models))
        self.log(f"Loaded {method}: {path}")

    def pick_checkpoint(self):
        path=filedialog.askopenfilename(filetypes=[("Torch weights","*.pt"),("All files","*.*")])
        if path:
            try:self.load_checkpoint(path)
            except Exception as e:messagebox.showerror("Load failed",str(e))

    def selected_model(self):
        m=self.method.get();return self.models.get(self.base.get() if m=="hybrid" else m)

    def switch(self):
        if self.method.get()!="classical" and self.selected_model() is None:
            self.reason="Load or train selected model first";self.paused=True;self.render();return
        self.reset()

    def reset(self):
        try:
            seed=int(self.seed.get())
            if seed<0:raise ValueError("Seed must be nonnegative")
            self.obs=self.env.reset(round(self.height.get(),3),seed)
            self.x.set(self.env.x);self.yshift.set(0)
            self.errors={"Left":[],"Right":[]};self.steps=self.stable=0;self.last_action=np.zeros(14)
            self.choice="-";self.paused=True;self.reason="Reset — press Run"
            model=self.selected_model()
            if model is not None and hasattr(model,"reset_rng"):model.reset_rng(seed)
            self.render()
        except Exception as e:self.reason=str(e);self.paused=True;self.update_status()

    def apply(self):
        self.paused=True
        self.env.x=float(self.x.get())
        # Preserve the seed's target layout; slider value is an absolute shift from that layout.
        rng=np.random.default_rng(int(self.seed.get()))
        rng.uniform(.35,.39)
        self.env.ys=np.array([rng.uniform(.16,.21),rng.uniform(-.21,-.16)])+self.yshift.get()
        self.env.set_height(round(self.height.get(),3));self.obs=self.env.observe()
        self.stable=0;self.reason="Geometry changed — resume or reset"
        if self.env.contact():self.reason="Table intersects robot — change height or reset"
        self.render()

    def run(self):
        if self.method.get()!="classical" and self.selected_model() is None:
            self.reason="Load or train a checkpoint first";self.update_status();return
        if self.env.contact():
            self.reason="Table contact — reset or change geometry";self.update_status();return
        self.paused=False;self.stable=0;self.reason="Running";self.update_status()

    def pause(self):self.paused=True;self.reason="Paused";self.update_status()

    def step_once(self):
        self.run()
        if not self.paused:
            self.advance()
            if not self.paused:self.pause()

    def advance(self):
        try:
            if self.env.contact():self.paused=True;self.reason="Table contact";self.render();return
            start=time.perf_counter()
            a,self.choice=policy_action(self.env,self.obs,self.method.get(),self.selected_model())
            self.latency=(time.perf_counter()-start)*1000
            self.last_action=a;self.obs,contact=self.env.step(a);self.steps+=1
            e=self.env.truth_error()
            for name,value in zip(("Left","Right"),e):
                self.errors[name].append(float(value));self.errors[name]=self.errors[name][-300:]
            self.stable=self.stable+1 if max(e)<.045 else 0
            if contact:self.paused=True;self.reason="Stopped: table contact"
            elif self.stable>=3:self.paused=True;self.reason="Success — change geometry or reset"
            elif not self.obs["valid"]:self.paused=True;self.reason="Stopped: vision invalid"
            self.render(force=self.paused)
        except Exception as e:
            self.paused=True;self.reason="Simulation error: "+str(e);self.log(self.reason);self.update_status()

    def update_status(self):
        e=self.env.truth_error()
        self.metrics.set(f"{self.env.height*100:.1f} cm  •  {self.method.get().upper()}  •  {'PAUSED' if self.paused else 'RUNNING'}")
        self.status.set(f"{self.reason}\nTime {self.env.data.time:.2f} s | step {self.steps} | vision {'valid' if self.obs['valid'] else 'lost'}\n"
                        f"Error L/R {e[0]:.3f}/{e[1]:.3f} m | selected {self.choice} | {self.latency:.2f} ms")

    def render(self,force=True):
        if self.closed:return
        self.update_status()
        if not hasattr(self,"viewport"):return
        now=time.monotonic()
        if not force and now-self.last_render<self.frame_period:return
        self.last_render=now
        self.viewport.draw()
        if self.sensor_page.winfo_ismapped():
            width=max(96,min(420,(self.sensor_page.winfo_width()-50)//2))
            depth=np.nan_to_num(self.obs["depth"],nan=2.,posinf=2.,neginf=0.)
            gray=(np.clip((2-depth)/1.7,0,1)*255).astype(np.uint8)
            for label,frame in ((self.rgb,self.obs["rgb"]),(self.depth,np.repeat(gray[:,:,None],3,axis=2))):
                label.image=photo(fit_image(frame,width,width));label.configure(image=label.image)
            for i,k in enumerate([s+j for s in ("L","R") for j in JOINTS]):
                self.jointtree.item(k,values=tuple(f"{x:.3f}" for x in (self.obs["q"][i],self.obs["dq"][i],self.last_action[i])))
            plot(self.errorplot,self.errors,True)

    def start_job(self,mode):
        if self.process is not None:return
        try:
            chosen=[m for m in METHODS if self.selected[m].get()]
            if mode=="train" and not chosen:raise ValueError("Choose at least one training method")
            if mode=="evaluate" and not self.paths:raise ValueError("Load at least one checkpoint")
            p={k:v.get() for k,v in self.params.items()}
            for k in ("demos","epochs","batch_size","steps","trials"):
                if int(p[k])<1:raise ValueError(k+" must be positive")
            if int(p["seed"])<0 or not 0<float(p["lr"])<=1:raise ValueError("Invalid seed or learning rate")
            train_h=parse_heights(p["train_heights"]);test_h=parse_heights(p["test_heights"])
            out=Path("runs/lab")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            cmd=[sys.executable,"-u","-m","embodiedforge.lab","--mode",mode,"--out",str(out),
                 "--hybrid-base",self.base.get(),"--train-heights",*map(str,train_h),"--test-heights",*map(str,test_h)]
            for k in ("demos","epochs","lr","batch_size","seed","steps","trials"):cmd.extend(("--"+k.replace("_","-"),p[k]))
            if mode=="train":
                cmd+=["--methods",*chosen]
                if self.success_only.get():cmd+=["--success-only"]
                if self.evaluate.get():cmd+=["--evaluate"]
            else:cmd+=["--checkpoints",*self.paths.values()]
            self.pause();self.losses={};self.progress.set(0)
            self.trainstatus.set("Starting worker…")
            self.log("Command: "+subprocess.list2cmdline(cmd))
            self.process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1)
            proc=self.process
            def reader():
                for line in proc.stdout:
                    try:self.events.put(json.loads(line))
                    except (ValueError,TypeError):self.events.put({"kind":"log","message":line.rstrip()})
                proc.stdout.close()
                self.events.put({"kind":"exit","code":proc.wait()})
            threading.Thread(target=reader,daemon=True).start()
        except Exception as e:messagebox.showerror("Job failed to start",str(e))

    def stop_job(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate();self.trainstatus.set("Stopping worker…")

    def show_results(self,rows,path):
        for item in self.results.get_children():self.results.delete(item)
        for row in rows:
            self.results.insert("","end",values=(f"{row['height_m']:.2f}",row["method"],row["trials"],
                f"{100*row['success_rate']:.1f}%",f"{row['mean_error_m']:.3f}",row["contacts"]))
        self.resultpath.configure(text=str(path))

    def open_summary(self):
        path=filedialog.askopenfilename(filetypes=[("JSON summary","*.json")])
        if path:
            try:self.show_results(json.loads(Path(path).read_text()),path)
            except Exception as e:messagebox.showerror("Invalid summary",str(e))

    def poll(self):
        for _ in range(100):
            try:d=self.events.get_nowait()
            except Empty:break
            kind=d.get("kind")
            if kind in ("demo","epoch","trial"):
                self.progress.set(100*d["done"]/d["total"])
                if kind=="demo":s=f"Collecting {d['done']}/{d['total']} | success {d['successes']} | accepted {d['accepted']} | error {d['error']:.3f} m"
                elif kind=="epoch":
                    self.losses.setdefault(d["method"],[]).append(d["loss"])
                    plot(self.lossplot,self.losses,True)
                    s=f"{d['method'].upper()} epoch {d['done']}/{d['total']} | loss {d['loss']:.5f}"
                else:s=f"Evaluating {d['done']}/{d['total']} | {d['method']} | {d['height_m']:.2f} m | success {d['success']}"
                self.trainstatus.set(s);self.log(s)
            elif kind=="checkpoint":
                try:self.load_checkpoint(d["path"])
                except Exception as e:self.log(str(e))
            elif kind=="summary":self.show_results(d["rows"],d["path"])
            elif kind=="exit":
                self.process=None
                self.trainstatus.set("Job completed" if d["code"]==0 else f"Job stopped or failed (exit {d['code']}); see Logs")
            else:self.log(d.get("message",str(d)))

    def tick(self):
        if self.closed:return
        start=time.monotonic()
        self.poll()
        if not self.paused:self.advance()
        self.root.after(max(5,int(1000/(RATE*self.speed.get())-1000*(time.monotonic()-start))),self.tick)

    def close(self):
        self.closed=True
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
        self.viewport.close();self.env.close();self.root.destroy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true",help="Render dashboard, take one physics step, then exit (CI)")
    p.add_argument("--ui-scale",type=float,default=1.,help="Font size multiplier, e.g. 1.25")
    p.add_argument("--quality",type=int,default=1440,help="Maximum simulation render dimension; 960 for slower GPUs")
    a=p.parse_args()
    if not .8<=a.ui_scale<=2 or not 480<=a.quality<=1920:p.error("ui-scale .8–2; quality 480–1920")
    torch.set_num_threads(2)
    root=tk.Tk();app=Lab(root,smoke=a.smoke,scale=a.ui_scale,quality=a.quality)
    failures=[]
    if a.smoke:
        def check():
            try:
                root.update_idletasks()
                app.viewport.draw()
                assert app.viewport.window.winfo_exists() and app.viewport.renderer is not None
                app.step_once()
                assert app.steps==1
                app.height.set(.85);app.apply()
                assert abs(app.env.height-.85)<1e-8
                app.viewport.hide();assert app.viewport.window.state()=="withdrawn"
                app.viewport.show();root.update_idletasks()
                app.tabs.select(app.sensor_page);root.update_idletasks();app.render()
                assert app.rgb.image.width()>90 and app.jointtree.item("Lelbow")["values"]
                app.preset("quick");assert app.params["demos"].get()=="5"
                print("Two-window dashboard smoke test passed",flush=True)
            except Exception as e:failures.append(e)
            finally:app.close()
        root.after(500,check)
    root.mainloop()
    if failures:raise failures[0]

if __name__=="__main__":main()
