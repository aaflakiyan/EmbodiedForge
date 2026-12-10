"""PRISM workbench: approved data, immediate replay, verified variations and training."""
import argparse,json,time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import numpy as np
import torch
from .prism import load_approved,Trial,train,limits,Policy
from .prism_methods import METHODS,COMPARE
from .prism_domains import SCENARIOS,scenario
from .prism_recipe import Recipe
from .mentor import MentorEnv
from .skills import phases
from .native import NativeViewport
from .guidance import GuidanceMonitor
from .desktop import style_ui,ScrollPage
from .workstation import enable_dpi

class Workbench:
    def __init__(self,root,session,env=None,native=None,on_close=None):
        self.root=root;self.session=Path(session);self.task,self.records=load_approved(session)
        if not self.records:raise ValueError("No approved completed phases. Accept a human demonstration in Teacher first.")
        self.owned=env is None;self.on_close=on_close;self.env=env if env is not None else MentorEnv();self.out=self.session/"prism"/datetime.now().strftime("%Y%m%d-%H%M%S-%f");self.out.mkdir(parents=True)
        self.policy=None;self.research_recipe=None;self.research_scope=None;self.generated=[];self.results=[];self.trial=None;self.jobs=[];self.running=False;self.closed=False;self.auto=False;self.auto_reproduce=False;self.variation_seed=1000;self.eval_seed=20000
        self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.progress="";self.obs=self.env.reset_task(self.task,.8,0) if self.owned else self.env.obs
        self.native=native if native is not None else NativeViewport(self.env);self.monitor=GuidanceMonitor(root,self.env,self.camera)
        root.title("EmbodiedForge | PRISM learning");style_ui(root,1.);root.geometry("660x840")
        self.source=tk.StringVar(value=self.records[-1]["source"]);self.scope=tk.StringVar(value=self.records[-1]["phase"])
        self.seed=tk.StringVar();self.height=tk.StringVar();self.epochs=tk.StringVar(value="40");self.n=tk.StringVar(value="5");self.steps=tk.StringVar(value="1000")
        self._last_camera_tick=0.;self.status=tk.StringVar(value="Ready");self.method=tk.StringVar(value="adaptive");self.detail=tk.StringVar()
        self.condition=tk.StringVar(value="nominal");self.method_label=tk.StringVar(value=METHODS["adaptive"]);self.compare_flags={k:tk.BooleanVar(value=k in ("pose","relative","nearest","bc","chunk","adaptive")) for k in COMPARE}
        p=ScrollPage(root);p.pack(fill="both",expand=True,padx=10,pady=8);p=p.body
        ttk.Label(p,text="PRISM | Learn from me",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text="Approved human data → physical replay → verified variations → arm and finger learning",wraplength=570).pack(anchor="w")
        self.data_label=ttk.Label(p,wraplength=570);self.data_label.pack(anchor="w",pady=5)
        ttk.Label(p,text="Source recording").pack(anchor="w")
        cb=ttk.Combobox(p,textvariable=self.source,values=tuple(dict.fromkeys(r["source"] for r in self.records)),state="readonly");cb.pack(fill="x");cb.bind("<<ComboboxSelected>>",lambda _:self.defaults())
        ttk.Label(p,text="Scope (whole task requires approved phases)").pack(anchor="w")
        ttk.Combobox(p,textvariable=self.scope,values=("Whole task",*phases(self.task)),state="readonly").pack(fill="x")
        for name,var in (("Scene seed",self.seed),("Table height cm",self.height),("Max control steps",self.steps),("Autonomous variations",self.n),("Training epochs",self.epochs)):
            row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text=name).pack(side="left");ttk.Entry(row,textvariable=var,width=9).pack(side="right")
        ttk.Button(p,text="Load trained PRISM checkpoint",command=self.load).pack(fill="x",pady=3)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Try researched recipe JSON",command=self.load_recipe).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Original adaptive",command=self.clear_recipe).pack(side="left",expand=True,fill="x")
        self.recipe_label=tk.StringVar(value="Adaptive: original recipe")
        ttk.Label(p,textvariable=self.recipe_label,wraplength=570).pack(anchor="w")
        ttk.Button(p,text="1. Reproduce approved recording (uses recorded context)",command=lambda:self.run("recorded"),style="Accent.TButton").pack(fill="x",pady=4)
        ttk.Button(p,text="Replay selected skill from recorded start (isolated)",command=self.isolate).pack(fill="x",pady=3)
        ttk.Button(p,text="Play learned skill from recorded start (isolated)",command=lambda:self.isolate("chunk")).pack(fill="x",pady=3)
        ttk.Button(p,text="2. Practise verified variations",command=self.augment).pack(fill="x",pady=3)
        ttk.Button(p,text="3. Train arm + finger policy",command=self.fit).pack(fill="x",pady=3)
        row=ttk.Frame(p);row.pack(fill="x")
        for method,label in (("chunk","4. Play learned"),("hybrid","Play hybrid"),("relative","Object-relative"),("pose","Classical")):
            ttk.Button(row,text=label,command=lambda m=method:self.run(m)).pack(side="left",expand=True,fill="x")
        ttk.Label(p,text="Evaluation condition (not used for augmentation)").pack(anchor="w")
        ttk.Combobox(p,textvariable=self.condition,values=tuple(k for k in SCENARIOS if k!="heavier" or self.task not in ("button","drawer")),state="readonly").pack(fill="x")
        ttk.Label(p,text="Choose any controller — same task, same data").pack(anchor="w")
        ttk.Combobox(p,textvariable=self.method_label,values=tuple(METHODS.values()),state="readonly").pack(fill="x")
        ttk.Button(p,text="Run selected controller",command=lambda:self.run(next(k for k,v in METHODS.items() if v==self.method_label.get()))).pack(fill="x",pady=3)
        group=ttk.LabelFrame(p,text="Include in matched comparison");group.pack(fill="x",pady=3)
        for i,k in enumerate(COMPARE):
            ttk.Checkbutton(group,text=METHODS[k],variable=self.compare_flags[k]).grid(row=i//2,column=i%2,sticky="w",padx=3)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Quick methods",command=lambda:self.select_methods(False)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="All methods",command=lambda:self.select_methods(True)).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Compare selected on same fresh seed",command=self.compare).pack(fill="x",pady=3)
        ttk.Button(p,text="Automatic practice → train → compare",command=self.automatic,style="Accent.TButton").pack(fill="x",pady=5)
        row=ttk.Frame(p);row.pack(fill="x")
        for label,fn in (("Pause",self.pause),("Continue",self.resume),("Step",self.step),("Stop batch",self.stop),("RGB-D",self.show_camera)):
            ttk.Button(row,text=label,command=fn).pack(side="left",expand=True,fill="x")
        ttk.Label(p,textvariable=self.status,wraplength=570).pack(anchor="w",pady=5)
        ttk.Label(p,textvariable=self.detail,wraplength=570).pack(anchor="w")
        self.table=ttk.Treeview(p,columns=("method","condition","scope","seed","ok","reason"),show="headings",height=9)
        for name,width in (("method",70),("condition",78),("scope",75),("seed",55),("ok",45),("reason",195)):
            self.table.heading(name,text=name.title());self.table.column(name,width=width)
        self.table.pack(fill="x",pady=5)
        ttk.Label(p,text="Only approved phases and verified variations enter training. Methods share training data. Phase-only comparisons use a classical prefix. The compact Transformer and diffusion are reference implementations, not official checkpoints. Old recordings may lack wrist rotation or table height; use original height for replay.",wraplength=570).pack(anchor="w")
        self.defaults();self.refresh();root.protocol("WM_DELETE_WINDOW",self.close);root.after(30,self.tick)
    def defaults(self):
        rows=[r for r in self.records if r["source"]==self.source.get()]
        if not rows:return
        self.seed.set(str(rows[0]["seed"]));self.height.set(str(100*(rows[0]["height"] if rows[0]["height"] is not None else .8)))
        self.scope.set("Whole task" if all(r["full"] for r in rows) else next((r["phase"] for r in rows if r["human"].any()),rows[-1]["phase"]))
    def config(self):
        height=float(self.height.get())/100;seed=int(self.seed.get());steps=int(self.steps.get());scope=None if self.scope.get()=="Whole task" else self.scope.get()
        if not .70<=height<=.94 or seed<0 or not 1<=steps<=5000:raise ValueError("Invalid height, seed or step limit")
        return height,seed,steps,scope
    def begin(self,method,seed,height,steps,scope,source,augment=False,condition="nominal",isolated=False):
        if self.future:raise ValueError("Training in progress")
        if method in ("chunk","hybrid","bc","nearest","transformer","act","diffusion") and not self.policy:raise ValueError("Train first")
        recipe=None
        if method=="adaptive" and not augment and self.research_recipe is not None:
            if scope!=self.research_scope:raise ValueError("Recipe scope differs; select its evaluated scope or reset to original adaptive")
            recipe=self.research_recipe
        with self.native.guard():self.trial=Trial(self.env,self.task,self.records,method,seed,height,steps,scope,self.policy,source,condition,isolated,recipe=recipe)
        self.obs=self.trial.o;self.augmenting=augment;self.running=True
    def clear_recipe(self):
        if self.future:return
        self.stop();self.research_recipe=None;self.research_scope=None;self.recipe_label.set("Adaptive: original recipe")
    def load_recipe(self):
        if self.future:return
        path=filedialog.askopenfilename(filetypes=[("Researched recipe","*.json")])
        if not path:return
        try:
            data=json.loads(Path(path).read_text(encoding="utf-8"))
            if data["task"]!=self.task:raise ValueError("Recipe is for a different task")
            scope=data["scope"]
            if scope is not None and scope not in phases(self.task):raise ValueError("Unknown scope")
            recipe=Recipe(**data["recipe"]);self.stop();self.research_recipe=recipe;self.research_scope=scope
            self.scope.set(scope or "Whole task")
            self.recipe_label.set("Adaptive: exploratory recipe/program transfer (not inherited qualification) | "+str(recipe.config()))
            self.status.set("Recipe loaded. Select Adaptive PRISM and run. Use matching shared-policy.pt if applicable.")
        except Exception as exc:messagebox.showerror("Research recipe",str(exc))
    def load(self):
        if self.future:return
        path=filedialog.askopenfilename(filetypes=[("PRISM checkpoint","*.pt")])
        if path:
            try:
                d=torch.load(path,map_location="cpu",weights_only=True)
                if d.get("task")!=self.task:raise ValueError("Checkpoint is for another task")
                self.stop();self.policy=Policy(d);self.status.set("Loaded "+str(path))
            except Exception as e:messagebox.showerror("Checkpoint",str(e))
    def select_methods(self,all_methods):
        for k,v in self.compare_flags.items():v.set(all_methods or k in ("pose","relative","nearest","bc","chunk","adaptive"))
    def isolate(self,method="recorded"):
        try:
            h,s,n,p=self.config()
            if p is None:raise ValueError("Select an individual skill, not Whole task")
            rows=[r for r in self.records if r["source"]==self.source.get() and r["phase"]==p]
            if not rows:raise ValueError("Selected recording has no approved "+p+" phase")
            r=rows[0];self.stop()
            self.begin(method,r["seed"],r["height"] if r["height"] is not None else h,n,p,r["source"],isolated=True)
        except Exception as e:messagebox.showerror("Isolated replay",str(e))
    def automatic(self):
        if self.future:return
        try:
            h,s,n,p=self.config();self.jobs=[]
            rows=[r for r in self.records if r["source"]==self.source.get()]
            self.auto=False;self.auto_reproduce=True
            self.begin("recorded",rows[0]["seed"],rows[0]["height"] if rows[0]["height"] is not None else h,n,p,self.source.get(),isolated=bool(p and any(r["phase"]==p and r.get("context") is not None for r in rows)))
        except Exception as e:self.auto_reproduce=False;messagebox.showerror("Automatic",str(e))
    def run(self,method):
        try:
            h,s,n,p=self.config();self.jobs=[];self.auto=False;self.auto_reproduce=False
            self.begin(method,s,h,n,p,self.source.get() if method in ("recorded","relative","hybrid","adaptive") else None,False,"nominal" if method=="recorded" else self.condition.get())
        except Exception as e:messagebox.showerror("Run",str(e))
    def augment(self,automatic=False):
        try:
            self.auto=bool(automatic)
            h,s,n,p=self.config();k=int(self.n.get())
            if not 1<=k<=50:raise ValueError("Choose 1–50 variations")
            # Separate training variation seeds from fresh evaluation seeds.
            self.jobs=[("relative" if i%2==0 else "adaptive",self.variation_seed+i,float(np.clip(h+(.0,.01,-.01,.02,-.02)[i%5],.70,.94)),n,p,self.source.get(),True) for i in range(k)]
            if self.variation_seed+k>=10000:raise ValueError("Augmentation seed budget exhausted")
            self.variation_seed+=k
            self.next_job()
        except Exception as e:self.auto=False;messagebox.showerror("Practice",str(e))
    def compare(self):
        try:
            h,s,n,p=self.config()
            if not self.policy:raise ValueError("Train first")
            selected=[m for m in COMPARE if self.compare_flags[m].get()]
            if not selected:raise ValueError("Select at least one controller")
            scenario(self.task,h,self.condition.get())
            self.jobs=[(m,self.eval_seed,h,n,p,self.source.get() if m in ("relative","hybrid","adaptive") else None,False,self.condition.get()) for m in selected]
            self.eval_seed+=1
            self.next_job()
        except Exception as e:messagebox.showerror("Compare",str(e))
    def next_job(self):
        if self.jobs:self.begin(*self.jobs.pop(0))
        else:
            self.running=False
            if self.auto:self.fit(automatic=True)
    def fit(self,automatic=False):
        if self.future:return
        try:
            epochs=int(self.epochs.get())
            if not 1<=epochs<=300:raise ValueError("Choose 1–300 epochs")
            self.stop();self.auto=bool(automatic);lo,hi=limits(self.env)
            data=list(self.records)+list(self.generated)
            extra=tuple(k for k in ("nearest","bc","transformer","act","diffusion") if self.compare_flags[k].get() or self.method_label.get()==METHODS[k])
            self.future=self.pool.submit(train,data,lo,hi,epochs,0,lambda p,i,n,l:setattr(self,"progress",f"{p} | epoch {i}/{n} | loss {l:.5f}"),extra)
        except Exception as e:messagebox.showerror("Training",str(e))
    def pause(self):self.running=False
    def resume(self):
        if self.trial and not self.trial.done and not self.future:self.running=True
    def stop(self):self.running=False;self.jobs=[];self.auto=False;self.auto_reproduce=False
    def step(self):
        self.pause()
        if self.trial and not self.trial.done:self.advance()
    def advance(self):
        with self.native.guard():self.trial.step();self.obs=self.trial.o
        if self.trial.done:
            r=self.trial.result;self.results.append(r)
            if self.augmenting and r["success"]:
                self.generated.extend(x for x in self.trial.generated if self.trial.scope is None or x["phase"]==self.trial.scope)
                for i,x in enumerate(self.generated):
                    np.savez_compressed(self.out/f"variation-{i:03d}.npz",states=x["s"],actions=x["a"],next_states=x["next"],phase=x["phase"],seed=x["seed"],height=x["height"])
            self.table.insert("","end",values=(r["method"],r["condition"],r["scope"]+(" [isolated]" if r.get("start_mode")=="recorded phase reset" else ""),r["seed"],"PASS" if r["success"] else "FAIL",r["reason"]))
            (self.out/"results.json").write_text(json.dumps(self.results,indent=2),encoding="utf-8")
            if self.auto_reproduce:
                self.auto_reproduce=False
                if r["success"]:self.augment(automatic=True)
                else:
                    self.running=False;self.status.set("Reproduction failed — inspect the failed phase before collecting variations")
            else:self.next_job()
    def camera(self):
        if self.monitor.window.winfo_viewable():
            with self.native.guard():self.monitor.update(self.obs)
    def show_camera(self):self.monitor.show();self.root.update_idletasks();self.camera()
    def refresh(self):
        self.data_label.configure(text=f"Approved phases: {len(self.records)} | human intervals: {sum(int(r['human'].sum()) for r in self.records)} | verified generated phases: {len(self.generated)}\nSelected recording: "+", ".join(f"{r['phase']} ({int(r['human'].sum())} human steps)" for r in self.records if r["source"]==self.source.get()))
        if self.future:self.status.set("TRAINING | "+self.progress)
        elif self.trial:self.status.set(f"{self.trial.method} | {self.env.phase} | {self.env.step_count} steps | "+(self.trial.result["reason"] if self.trial.done else "running" if self.running else "paused"))
        self.detail.set("Trained phases: "+(", ".join(self.policy.nets) if self.policy else "none")+" | Evidence: "+str(self.out)+(("\nSelected action: "+self.trial.trace[-1]["selected"]) if self.trial and self.trial.trace else "")+(("\nRecorded replay tip error: %.2f mm; finger error: %.4f rad"%(1000*self.trial.trace[-1]["replay_tip_error_m"],self.trial.trace[-1]["replay_finger_error_rad"])) if self.trial and self.trial.trace and "replay_tip_error_m" in self.trial.trace[-1] else ""))
        if time.monotonic()-self._last_camera_tick>=.1:
            self.camera();self._last_camera_tick=time.monotonic()
    def tick(self):
        if self.closed:return
        t=time.monotonic()
        try:
            if self.future and self.future.done():
                f=self.future;self.future=None;d=f.result()
                d["task"]=self.task;torch.save(d,self.out/"prism.pt");self.policy=Policy(d)
                (self.out/"training.json").write_text(json.dumps({p:{k:r[k] for k in ("loss","segments","human_steps","steps","approved_segments","generated_segments")} for p,r in d["bank"].items()},indent=2))
                self.trial=None;self.status.set("Training finished — play learned policy on a fresh seed")
                if self.auto:self.auto=False;self.compare()
            if self.running and self.trial and not self.trial.done:self.advance()
            self.refresh();self.native.draw()
        except Exception as e:self.running=False;self.jobs=[];self.status.set(str(e))
        self.root.after(max(10,int(50-1000*(time.monotonic()-t))),self.tick)
    def close(self):
        self.closed=True;self.running=False;self.pool.shutdown(wait=True,cancel_futures=True)
        self.monitor.close()
        if self.owned:self.native.close();self.env.close()
        self.root.destroy()
        if self.on_close:self.on_close()

def main():
    p=argparse.ArgumentParser();p.add_argument("--session",required=True);p.add_argument("--smoke",action="store_true");a=p.parse_args()
    enable_dpi();root=tk.Tk()
    try:app=Workbench(root,a.session)
    except Exception as e:
        if a.smoke:raise
        messagebox.showerror("PRISM",str(e));root.destroy();return
    errors=[]
    if a.smoke:
        def check():
            try:
                app.run("recorded");app.pause();app.step();assert app.trial.env.step_count==1
                app.show_camera();root.update_idletasks();app.camera();assert app.monitor.last is not None
                print("PRISM replay controls and RGB-D passed",flush=True)
            except Exception as e:errors.append(e)
            finally:app.close()
        root.after(500,check)
    root.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
