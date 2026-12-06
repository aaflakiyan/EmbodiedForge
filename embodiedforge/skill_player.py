"""Independent matched-seed policy replay. No learning or silent learned fallback."""
import argparse,json,time
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
import torch
from .mentor import MentorEnv,action,TASKS,compile_task,PROFILES
from .skills import SkillBank
from .mentor_models import Learner,PROTOCOL
from .native import NativeViewport
from .guidance import GuidanceMonitor
from .desktop import style_ui
from .workstation import enable_dpi

METHODS=("pose","predictive","learned","hybrid")
class Replay:
    def __init__(self,env,task):
        self.env=env;self.task=task;self.full=None;self.bank=None;self.path=None;self.rows=[]
        self.reset("pose",.8,10000,300)
    def load(self,path):
        path=Path(path);d=torch.load(path,map_location="cpu",weights_only=True)
        if d.get("protocol")!=PROTOCOL:raise ValueError("Incompatible checkpoint")
        # Check the adjacent session contract when available.
        manifest=path.parent/"session.json"
        if manifest.is_file():
            meta=json.loads(manifest.read_text(encoding="utf-8"))
            if meta.get("contract",{}).get("task")!=self.task:raise ValueError("Checkpoint belongs to another task")
        full=None;bank=None
        if d.get("kind")=="phase-bank-v1":bank=SkillBank.load(path,self.task)
        else:
            full=Learner.load(path)
            companion=path.with_name(path.stem+"-skills.pt")
            if path.name=="model.pt":companion=path.with_name("skills.pt")
            if companion.is_file():bank=SkillBank.load(companion,self.task)
        self.full=full;self.bank=bank;self.path=str(path.resolve())
    def reset(self,method,height,seed,steps):
        if method not in METHODS or steps<1 or seed<0:raise ValueError("Invalid replay configuration")
        if method in ("learned","hybrid") and self.full is None and self.bank is None:raise ValueError("Load a compatible model first")
        self.method=method;self.height=height;self.seed=seed;self.steps=steps
        self.env.profile=PROFILES[0];self.obs=self.env.reset_task(self.task,height,seed)
        self.finished=False;self.reason="Ready";self.trace=[];self.info={};self.recorded=False
    def step(self):
        if self.finished:return
        phase=self.env.phase
        # Full learned baseline uses the whole-task head; phase-only checkpoint has no fallback.
        model=self.full
        if self.bank and (self.method=="hybrid" or self.full is None):model=self.bank.get(phase) or self.full
        if self.method=="learned" and model is None:
            self.finished=True;self.reason="No learned model for "+phase;self.finish();return
        effective=self.method if self.method!="hybrid" or model else "predictive"
        a,info=action(self.env,self.obs,effective,model);self.info=info
        if info["blocked"]:self.env.failure=info["selected"]
        else:self.obs,_=self.env.step_task(a)
        self.trace.append(dict(step=self.env.step_count,phase=phase,selected=info["selected"],effective_method=effective,learned_available=model is not None,
            next_phase=self.env.phase,contact=self.obs["secure_grasp"].tolist(),force_n=self.obs["finger_force"].tolist()))
        if self.env.failure or self.env.done or self.env.step_count>=self.steps:
            self.finished=True;self.reason=self.env.failure or ("Verified task completion" if self.env.done else "Step budget exhausted");self.finish()
    def finish(self):
        if self.recorded:return
        self.recorded=True
        from collections import Counter
        self.rows.append(dict(task=self.task,method=self.method,checkpoint=self.path,height=self.height,seed=self.seed,steps=self.env.step_count,
            success=bool(self.env.done and not self.env.failure),reason=self.reason,phase=self.env.phase,metrics=self.env.metrics(),
            selected=dict(Counter(t["selected"] for t in self.trace)),trace=self.trace))
    def save(self,path):Path(path).write_text(json.dumps(self.rows,indent=2),encoding="utf-8")

class Player:
    def __init__(self,root,task,checkpoint=None,smoke=False):
        self.root=root;style_ui(root,1.);root.title("EmbodiedForge | Policy replay")
        root.geometry("680x770");root.minsize(480,450)
        self.env=MentorEnv();self.replay=Replay(self.env,task)
        self.native=NativeViewport(self.env);self.monitor=GuidanceMonitor(root,self.env,self.camera)
        self.running=False;self.closed=False;self.queue=[]
        self.method=tk.StringVar(value="pose");self.seed=tk.StringVar(value="20000");self.height=tk.StringVar(value="80");self.steps=tk.StringVar(value="300")
        self.status=tk.StringVar();self.loaded=tk.StringVar(value="No model loaded")
        p=ttk.Frame(root,padding=12);p.pack(fill="both",expand=True)
        ttk.Label(p,text="Policy replay",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text=TASKS[task],style="Section.TLabel").pack(anchor="w")
        ttk.Button(p,text="Load checkpoint (.pt)",command=self.pick).pack(fill="x")
        ttk.Label(p,textvariable=self.loaded,wraplength=600).pack(anchor="w",pady=4)
        for method,label in (("pose","Classical pose"),("predictive","Predictive physics"),("learned","Learned arm policy + contact guard"),("hybrid","Hybrid (explicit fallback if no phase model)")):
            ttk.Radiobutton(p,text=label,value=method,variable=self.method).pack(anchor="w")
        for label,var in (("Seed",self.seed),("Table height cm",self.height),("Step budget",self.steps)):
            row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text=label).pack(side="left");ttk.Entry(row,textvariable=var,width=10).pack(side="right")
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        for label,fn in (("Reset",self.reset),("Run",self.run),("Pause",self.pause),("Step",self.step),("RGB-D",self.show_camera)):
            ttk.Button(row,text=label,command=fn).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Compare all four on same seed",command=self.compare,style="Accent.TButton").pack(fill="x",pady=4)
        ttk.Label(p,textvariable=self.status,wraplength=600).pack(anchor="w",pady=6)
        self.table=ttk.Treeview(p,columns=("method","ok","phase","steps","reason"),show="headings",height=8)
        for k,w in (("method",78),("ok",62),("phase",80),("steps",50),("reason",210)):
            self.table.heading(k,text=k.title());self.table.column(k,width=w)
        self.table.pack(fill="both",expand=True)
        ttk.Button(p,text="Export measured results JSON",command=self.save).pack(fill="x")
        ttk.Label(p,text="Matched sequential experiments, not simultaneous simulation. Finger closure remains scripted. Learned arm mode stops when a required model is absent.",wraplength=600).pack(anchor="w",pady=4)
        if checkpoint:self.load(checkpoint)
        self.refresh();root.protocol("WM_DELETE_WINDOW",self.close);root.after(30,self.tick)
    def load(self,path):
        self.replay.load(path);self.loaded.set(str(path)+" | phase models: "+", ".join(self.replay.bank.models if self.replay.bank else []))
    def pick(self):
        path=filedialog.askopenfilename(filetypes=[("Policy checkpoint","*.pt")])
        if path:
            try:self.load(path)
            except Exception as exc:messagebox.showerror("Checkpoint",str(exc))
    def reset(self,keep_queue=False):
        self.running=False
        if not keep_queue:self.queue=[]
        try:
            with self.native.guard():self.replay.reset(self.method.get(),float(self.height.get())/100,int(self.seed.get()),int(self.steps.get()))
            self.refresh();return True
        except Exception as exc:messagebox.showerror("Reset",str(exc));return False
    def run(self):
        if self.replay.method!=self.method.get() or self.replay.finished:
            if not self.reset():return
        self.running=True
    def pause(self):self.running=False
    def step(self):
        self.running=False
        if self.replay.method!=self.method.get():
            if not self.reset():return
        self.advance()
    def compare(self):
        if not self.replay.full and not self.replay.bank:messagebox.showinfo("Model needed","Load a checkpoint first.");return
        self.queue=list(METHODS);self.next_method()
    def next_method(self):
        if not self.queue:self.running=False;return
        self.method.set(self.queue.pop(0));self.running=self.reset(keep_queue=True)
    def advance(self):
        with self.native.guard():self.replay.step()
        self.refresh()
        if self.replay.finished:
            self.running=False
            if self.queue:self.next_method()
    def camera(self):
        if self.monitor.window.winfo_viewable():
            with self.native.guard():self.monitor.update(self.replay.obs)
    def show_camera(self):self.monitor.show();self.root.update_idletasks();self.camera()
    def refresh(self):
        r=self.replay;self.status.set(f"{r.method} | {r.env.phase} | {r.env.step_count}/{r.steps}\n{r.reason}\nSelected: {r.info.get('selected','—')}")
        for item in self.table.get_children():self.table.delete(item)
        for row in r.rows:self.table.insert("","end",values=(row["method"],"PASS" if row["success"] else "FAIL",row["phase"],row["steps"],row["reason"]))
        self.camera()
    def save(self):
        path=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("Results","*.json")])
        if path:self.replay.save(path)
    def tick(self):
        if self.closed:return
        t=time.monotonic()
        try:
            if self.running:self.advance()
            self.native.draw()
        except Exception as exc:self.running=False;self.status.set(str(exc))
        self.root.after(max(10,int(50-1000*(time.monotonic()-t))),self.tick)
    def close(self):
        self.closed=True;self.native.close();self.monitor.close();self.env.close();self.root.destroy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--task",default="button");p.add_argument("--checkpoint");a=p.parse_args()
    task=compile_task(a.task)["task"];enable_dpi();root=tk.Tk();Player(root,task,a.checkpoint);root.mainloop()
if __name__=="__main__":main()
