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
    def __init__(self,root,smoke=False):
        self.root=root; self.closed=False
        self.env=G1Env()
        try:
            self.overview=mujoco.Renderer(self.env.model,height=360,width=480)
        except Exception:
            self.env.close();raise
        self.camera=mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.camera)
        self.camera.lookat[:]=[.30,0,.82];self.camera.distance=2.3
        self.camera.azimuth=135;self.camera.elevation=-18
        self.models={};self.paths={};self.process=None;self.events=SimpleQueue()
        self.errors={"Left":[],"Right":[]};self.losses={}
        self.paused=True;self.stable=0;self.steps=0;self.choice="-";self.latency=0
        self.last_action=np.zeros(14);self.obs=self.env.reset(.80,10000)
        self.reason="Ready — press Run"
        self.height=tk.DoubleVar(value=.80);self.seed=tk.StringVar(value="10000")
        self.method=tk.StringVar(value="classical");self.base=tk.StringVar(value="act")
        self.speed=tk.DoubleVar(value=1);self.x=tk.DoubleVar(value=self.env.x)
        self.yshift=tk.DoubleVar(value=0);self.azimuth=tk.DoubleVar(value=135)
        self.status=tk.StringVar();self.trainstatus=tk.StringVar(value="No active training job")
        self.progress=tk.DoubleVar(value=0);self.selected={m:tk.BooleanVar(value=m=="act") for m in METHODS}
        self.params={k:tk.StringVar(value=v) for k,v in {
            "demos":"40","epochs":"20","lr":"0.0003","batch_size":"64","seed":"0",
            "steps":"120","trials":"5","train_heights":"0.80","test_heights":"0.70,0.75,0.80,0.85,0.90"}.items()}
        self.success_only=tk.BooleanVar(value=False);self.evaluate=tk.BooleanVar(value=True)
        self._layout()
        legacy=Path("runs/g1/act.pt")
        if legacy.is_file() and not smoke:
            try:self.load_checkpoint(legacy)
            except Exception as e:self.log("Checkpoint not loaded: "+str(e))
        self.render()
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(25,self.tick)

    def _layout(self):
        r=self.root;r.title("EmbodiedForge | Unitree G1 research laboratory")
        r.geometry("1320x850");r.minsize(1000,700)
        style=ttk.Style(r)
        if "clam" in style.theme_names():style.theme_use("clam")
        style.configure("Title.TLabel",font=("TkDefaultFont",16,"bold"))
        style.configure("Section.TLabel",font=("TkDefaultFont",10,"bold"))
        top=ttk.Frame(r,padding=(12,8));top.pack(fill="x")
        ttk.Label(top,text="EmbodiedForge  /  G1 laboratory",style="Title.TLabel").pack(side="left")
        ttk.Label(top,text="SIMULATION ONLY  •  fixed pelvis / bimanual reach").pack(side="right")
        main=ttk.Panedwindow(r,orient="horizontal");main.pack(fill="both",expand=True,padx=12,pady=(0,8))
        left=ttk.Frame(main,padding=4);right=ttk.Notebook(main);main.add(left,weight=3);main.add(right,weight=2)
        ttk.Label(left,text="Live physics — overview",style="Section.TLabel").pack(anchor="w")
        self.view=ttk.Label(left,anchor="center");self.view.pack(fill="x")
        self.view.bind("<B1-Motion>",self.drag)
        row=ttk.Frame(left);row.pack(fill="x",pady=4)
        ttk.Label(row,text="View angle").pack(side="left")
        ttk.Scale(row,from_=0,to=360,variable=self.azimuth,command=lambda _:self.render()).pack(side="left",fill="x",expand=True)
        cameras=ttk.Frame(left);cameras.pack(fill="x")
        for i,name in enumerate(("RGB sensor","Metric depth (near = light)")):
            f=ttk.Frame(cameras);f.pack(side="left",expand=True)
            ttk.Label(f,text=name,style="Section.TLabel").pack()
            label=ttk.Label(f);label.pack()
            if i==0:self.rgb=label
            else:self.depth=label
        ttk.Label(left,text="True hand-to-target error (evaluation only), metres",style="Section.TLabel").pack(anchor="w",pady=(5,0))
        self.errorplot=tk.Canvas(left,height=100,bg="white",highlightthickness=0);self.errorplot.pack(fill="both",expand=True)
        sim=ttk.Frame(right,padding=10);train=ttk.Frame(right,padding=10)
        results=ttk.Frame(right,padding=10);logtab=ttk.Frame(right,padding=10)
        right.add(sim,text="Simulation");right.add(train,text="Training");right.add(results,text="Results");right.add(logtab,text="Logs")
        ttk.Label(sim,text="Controller and environment",style="Section.TLabel").pack(anchor="w")
        for m in ("classical",*METHODS,"hybrid"):
            ttk.Radiobutton(sim,text={"bc":"Behaviour cloning (MLP)","act":"ACT-style CVAE","diffusion":"Diffusion Policy (compact DDPM)","classical":"Classical DLS","hybrid":"Hybrid predictive selection"}[m],variable=self.method,value=m,command=self.switch).pack(anchor="w")
        line=ttk.Frame(sim);line.pack(fill="x",pady=3)
        ttk.Label(line,text="Hybrid learned base").pack(side="left")
        ttk.Combobox(line,textvariable=self.base,values=METHODS,state="readonly",width=12).pack(side="left",padx=5)
        ttk.Button(line,text="Load model…",command=self.pick_checkpoint).pack(side="right")
        self.loaded=ttk.Label(sim,text="Loaded: none",wraplength=420);self.loaded.pack(anchor="w")
        self.slider(sim,"Table height (m)",self.height,.60,1.02)
        self.slider(sim,"Target forward x (m)",self.x,.33,.48)
        self.slider(sim,"Target lateral shift (m)",self.yshift,-.10,.10)
        line=ttk.Frame(sim);line.pack(fill="x")
        ttk.Button(line,text="Apply geometry",command=self.apply).pack(side="left")
        ttk.Label(line,text="Seed").pack(side="left",padx=5)
        ttk.Entry(line,textvariable=self.seed,width=9).pack(side="left")
        ttk.Button(line,text="Reset",command=self.reset).pack(side="right")
        self.slider(sim,"Playback speed",self.speed,.25,2)
        line=ttk.Frame(sim);line.pack(fill="x",pady=6)
        for label,cmd in (("Run",self.run),("Pause",self.pause),("Step",self.step_once)):
            ttk.Button(line,text=label,command=cmd).pack(side="left",expand=True,fill="x",padx=2)
        ttk.Label(sim,textvariable=self.status,wraplength=460,justify="left").pack(fill="x",pady=4)
        ttk.Label(sim,text="Proprioception and command (rad / rad·s⁻¹)",style="Section.TLabel").pack(anchor="w")
        self.jointtree=ttk.Treeview(sim,columns=("q","dq","a"),height=14,show="tree headings")
        self.jointtree.heading("#0",text="Joint");self.jointtree.column("#0",width=150)
        for k in ("q","dq","a"):
            self.jointtree.heading(k,text=k);self.jointtree.column(k,width=65,anchor="e")
        for side in ("L","R"):
            for j in JOINTS:self.jointtree.insert("","end",iid=side+j,text=side+" "+j)
        self.jointtree.pack(fill="both",expand=True)
        ttk.Label(train,text="Train on simulated classical demonstrations",style="Section.TLabel").pack(anchor="w")
        ttk.Label(train,text="Choose one or several policies. All selected models share the same dataset. Hybrid reuses a trained model; classical has no training.",wraplength=450).pack(anchor="w",pady=4)
        for m in METHODS:ttk.Checkbutton(train,text=m.upper(),variable=self.selected[m]).pack(anchor="w")
        form=ttk.Frame(train);form.pack(fill="x",pady=6);form.columnconfigure(1,weight=1)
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
        self.lossplot=tk.Canvas(train,height=135,bg="white",highlightthickness=0);self.lossplot.pack(fill="both",expand=True)
        ttk.Label(results,text="Paired-seed height generalisation",style="Section.TLabel").pack(anchor="w")
        ttk.Label(results,text="Success requires both tips within 4.5 cm for three steps, without table contact. Results are empirical, not assumed.",wraplength=450).pack(anchor="w",pady=6)
        cols=("height","method","n","success","error","contact")
        self.results=ttk.Treeview(results,columns=cols,show="headings",height=16)
        for k,title,width in zip(cols,("Height","Policy","N","Success","Error (m)","Contacts"),(65,85,35,70,75,70)):
            self.results.heading(k,text=title);self.results.column(k,width=width,anchor="center")
        self.results.pack(fill="both",expand=True)
        ttk.Button(results,text="Open summary JSON…",command=self.open_summary).pack(anchor="w",pady=6)
        self.resultpath=ttk.Label(results,text="No results yet",wraplength=450);self.resultpath.pack(anchor="w")
        self.logs=tk.Text(logtab,wrap="word",height=28,font=("TkFixedFont",9));self.logs.pack(fill="both",expand=True)
        ttk.Label(r,text="Research prototype • camera-derived marker targets • no hardware control • live plots use measured simulation values",padding=(12,3)).pack(fill="x")

    def slider(self,parent,label,var,lo,hi):
        row=ttk.Frame(parent);row.pack(fill="x",pady=2)
        ttk.Label(row,text=label,width=22).pack(side="left")
        value=ttk.Label(row,text=f"{var.get():.2f}",width=6);value.pack(side="right")
        ttk.Scale(row,from_=lo,to=hi,variable=var,command=lambda _:value.configure(text=f"{var.get():.2f}")).pack(side="left",fill="x",expand=True)
        var.trace_add("write",lambda *_:value.configure(text=f"{var.get():.2f}"))

    def drag(self,event):
        if hasattr(self,"drag_x"):
            self.azimuth.set((self.azimuth.get()+(event.x-self.drag_x)*.5)%360)
        self.drag_x=event.x
        self.render()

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
            self.render()
        except Exception as e:
            self.paused=True;self.reason="Simulation error: "+str(e);self.log(self.reason);self.update_status()

    def update_status(self):
        e=self.env.truth_error()
        self.status.set(f"{self.reason}\nHeight {self.env.height:.3f} m | sim t {self.env.data.time:.2f} s | step {self.steps}\n"
                        f"Vision {self.obs['valid']} | L/R error {e[0]:.3f}/{e[1]:.3f} m\n"
                        f"Policy {self.method.get()} | selected {self.choice} | {self.latency:.2f} ms")

    def render(self):
        self.camera.azimuth=self.azimuth.get()
        self.overview.update_scene(self.env.data,camera=self.camera)
        frames=[(self.view,self.overview.render().copy()),(self.rgb,self.obs["rgb"])]
        depth=np.nan_to_num(self.obs["depth"],nan=2.,posinf=2.,neginf=0.)
        gray=(np.clip((2-depth)/1.7,0,1)*255).astype(np.uint8)
        frames.append((self.depth,np.repeat(gray[:,:,None],3,axis=2)))
        for label,frame in frames:
            label.image=photo(frame);label.configure(image=label.image)
        for i,k in enumerate([s+j for s in ("L","R") for j in JOINTS]):
            self.jointtree.item(k,values=tuple(f"{x:.3f}" for x in (self.obs["q"][i],self.obs["dq"][i],self.last_action[i])))
        self.update_status();plot(self.errorplot,self.errors,True)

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
        self.overview.close();self.env.close();self.root.destroy()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true",help="Render dashboard, take one physics step, then exit (CI)")
    a=p.parse_args()
    torch.set_num_threads(2)
    root=tk.Tk();app=Lab(root,smoke=a.smoke)
    if a.smoke:
        def check():
            app.step_once()
            assert app.steps==1 and app.view.image.width()==480
            app.close()
        root.after(300,check)
    root.mainloop()

if __name__=="__main__":main()
