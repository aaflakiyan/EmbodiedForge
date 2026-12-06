"""Native MuJoCo contact lab; experiment controls and real training in a worker."""
import argparse,json,sys,subprocess,threading,time
from datetime import datetime
from pathlib import Path
from queue import SimpleQueue,Empty
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import numpy as np
import torch
from .hands import HandEnv as ContactEnv,TASKS
from .suite import choose_action
from .plans import CONTROLLERS,LEARNED
from .lab import load_model
from .native import NativeViewport,place_native_windows
from .guidance import GuidanceMonitor
from .desktop import style_ui,ScrollPage
from .workstation import enable_dpi,layout,state_snapshot,restore_state
from .dashboard import plot
from .assist import with_targets
from .studio_help import bind_help

PROTOCOL="contact-hands-v2"

class Lab:
    def __init__(self,root,smoke=False):
        self.root=root;style_ui(root,1.)
        root.title("EmbodiedForge | Contact manipulation lab")
        self.rect,panel=layout(root.winfo_screenwidth(),root.winfo_screenheight())
        root.geometry("%dx%d+%d+%d"%panel);root.minsize(440,420)
        self.env=ContactEnv();self.obs=self.env.reset_task()
        self.native=NativeViewport(self.env);self.monitor=GuidanceMonitor(root,self.env,self.camera)
        self.paused=True;self.closed=False;self.worker=None;self.events=SimpleQueue()
        self.models={};self.paths={};self.saved=None;self.preview=False
        self.task=tk.StringVar(value="pick_left");self.method=tk.StringVar(value="pose")
        self.base=tk.StringVar(value="act");self.height=tk.DoubleVar(value=80)
        self.seed=tk.StringVar(value="10000");self.limit=tk.StringVar(value="240")
        self.status=tk.StringVar();self.job=tk.StringVar(value="No job")
        self.progress=tk.DoubleVar(value=0);self.losses={};self.last_info={}
        self.demos=tk.StringVar(value="5");self.epochs=tk.StringVar(value="15");self.trials=tk.StringVar(value="1")
        self.learn=tk.StringVar(value="act")
        self.train_tasks={k:tk.BooleanVar(value=k=="pick_left") for k in TASKS}
        self.test_tasks={k:tk.BooleanVar(value=k=="pick_left") for k in TASKS}
        self.test_methods={k:tk.BooleanVar(value=k in ("pose","predictive","act","hybrid")) for k in CONTROLLERS}
        self._build();bind_help(root);self.refresh()
        root.protocol("WM_DELETE_WINDOW",self.close)
        if not smoke:root.after(500,self.arrange)
        root.after(30,self.tick)

    def _build(self):
        p=ttk.Frame(self.root,padding=8);p.pack(fill="x")
        ttk.Label(p,text="Contact manipulation lab",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,textvariable=self.status,wraplength=480,justify="left").pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        for t,fn in (("Run",self.run),("Pause",self.pause),("Step",self.step),("Reset",self.reset)):
            ttk.Button(row,text=t,command=fn).pack(side="left",expand=True,fill="x",padx=2)
        row=ttk.Frame(p);row.pack(fill="x")
        for t,fn in (("RGB-D",self.show_camera),("Arrange",self.arrange),("Help",self.help),("MuJoCo",self.open_native),("Legacy force",self.open_adaptation),("Teach",self.open_teacher)):
            ttk.Button(row,text=t,command=fn).pack(side="left",expand=True,fill="x")
        tabs=ttk.Notebook(self.root);tabs.pack(fill="both",expand=True,padx=8,pady=5)
        pages={n:ScrollPage(tabs) for n in ("Tasks","Train / compare","Results")}
        for n,p in pages.items():tabs.add(p,text=n)
        p=pages["Tasks"].body
        ttk.Label(p,text="1. Choose a physical task",style="Section.TLabel").pack(anchor="w")
        for k,label in TASKS.items():ttk.Radiobutton(p,text=label,value=k,variable=self.task).pack(anchor="w",pady=2)
        ttk.Button(p,text="Load task (reset)",command=self.reset).pack(fill="x",pady=4)
        ttk.Label(p,text="2. Choose controller",style="Section.TLabel").pack(anchor="w")
        for k in CONTROLLERS:ttk.Radiobutton(p,text=k.upper(),variable=self.method,value=k,command=self.switch).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Label(row,text="Hybrid base").pack(side="left");ttk.Combobox(row,textvariable=self.base,values=LEARNED,state="readonly",width=10).pack(side="left")
        ttk.Button(row,text="Load weights",command=self.pick_weights).pack(side="right")
        ttk.Label(p,text="Table height (cm) — applied at reset").pack(anchor="w",pady=(8,0))
        ttk.Scale(p,from_=70,to=94,variable=self.height).pack(fill="x")
        for label,var in (("Seed",self.seed),("Max steps",self.limit)):
            row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text=label).pack(side="left");ttk.Entry(row,textvariable=var,width=10).pack(side="right")
        ttk.Label(p,text="3. Inspect physical feedback",style="Section.TLabel").pack(anchor="w",pady=5)
        self.detail=tk.StringVar();ttk.Label(p,textvariable=self.detail,wraplength=440,justify="left").pack(anchor="w")
        ttk.Label(p,text="Native articulated G1 hands; physical friction grasps. Oracle object pose for mechanics qualification.",wraplength=440).pack(anchor="w",pady=8)
        p=pages["Train / compare"].body
        ttk.Label(p,text="Train on successful expert episodes; compare matched held-out seeds.",wraplength=440).pack(anchor="w")
        for title,flags in (("Training tasks",self.train_tasks),("Evaluation tasks",self.test_tasks),("Evaluation controllers",self.test_methods)):
            group=ttk.LabelFrame(p,text=title);group.pack(fill="x",pady=4)
            for k,v in flags.items():ttk.Checkbutton(group,text=TASKS.get(k,k.upper()),variable=v).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Label(row,text="Learner").pack(side="left");ttk.Combobox(row,values=LEARNED,textvariable=self.learn,state="readonly",width=10).pack(side="right")
        for label,var in (("Demos per task",self.demos),("Epochs",self.epochs),("Trials per task/method",self.trials)):
            row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text=label).pack(side="left");ttk.Entry(row,textvariable=var,width=8).pack(side="right")
        row=ttk.Frame(p);row.pack(fill="x",pady=5)
        ttk.Button(row,text="Train + compare",command=lambda:self.start_job(True)).pack(side="left")
        ttk.Button(row,text="Evaluate only",command=lambda:self.start_job(False)).pack(side="left")
        ttk.Button(row,text="Stop",command=self.stop).pack(side="right")
        ttk.Progressbar(p,maximum=100,variable=self.progress).pack(fill="x")
        ttk.Label(p,textvariable=self.job,wraplength=440).pack(anchor="w")
        self.lossplot=tk.Canvas(p,height=190,bg="white",highlightthickness=0);self.lossplot.pack(fill="x")
        p=pages["Results"].body
        self.results=tk.Text(p,width=35,height=22,wrap="word");self.results.pack(fill="x")
        ttk.Button(p,text="Open saved results",command=self.open_results).pack(anchor="w")

    def open_teacher(self):
        self.paused=True
        subprocess.Popen([sys.executable,'-m','embodiedforge.mentor_ui'])
    def open_adaptation(self):
        self.paused=True
        subprocess.Popen([sys.executable,'-m','embodiedforge.force_lab'])
    def help(self):
        messagebox.showinfo("Contact lab quick start","1. Select a task, Load task (reset), select POSE and Run.\n2. RGB-D: inspect the actual camera and projected subgoals.\n3. Select other controllers; learned models need contact-hands-v2 weights.\n4. Train / compare: choose training/test tasks separately. Training accepts successful expert episodes only.\n5. Results: inspect real completion, pad contact, lift and mechanism travel.\nTable height changes require reset in this lab. No live scene teleportation.",parent=self.root)
    def arrange(self):
        self.rect,panel=layout(self.root.winfo_screenwidth(),self.root.winfo_screenheight());self.root.geometry("%dx%d+%d+%d"%panel)
        try:place_native_windows(self.rect)
        except Exception:pass
    def open_native(self):self.native.show();self.root.after(300,self.arrange)
    def camera(self):
        if self.monitor.window.winfo_viewable():
            with self.native.guard():self.monitor.update(self.obs,preview=self.preview)
    def show_camera(self):self.monitor.show();self.root.update_idletasks();self.camera()
    def config(self,key=None):
        k=key or self.method.get();c=dict(CONTROLLERS[k])
        if k=="hybrid":c["sources"]=["pose",self.base.get()]
        return c
    def switch(self):
        self.paused=True;self.last_info={};self.refresh()
    def reset(self):
        if self.worker:return
        try:
            with self.native.guard():self.obs=self.env.reset_task(self.task.get(),self.height.get()/100,int(self.seed.get()))
            self.paused=True;self.last_info={};self.refresh()
        except Exception as e:messagebox.showerror("Reset",str(e))
    def run(self):
        if self.worker:return
        if self.env.done or self.env.failure:
            messagebox.showinfo("Run","Reset task before a new trial.");return
        missing=[s for s in self.config()["sources"] if s in LEARNED and s not in self.models]
        if missing:messagebox.showinfo("Model needed","Train or load contact-hands-v2 "+", ".join(missing));return
        try:
            if int(self.limit.get())<1:raise ValueError
        except ValueError:messagebox.showerror("Steps","Enter positive maximum steps.");return
        self.paused=False
    def pause(self):self.paused=True;self.refresh()
    def step(self):
        if self.worker:return
        self.run()
        if not self.paused:self.advance();self.paused=True
    def advance(self):
        try:
            with self.native.guard():
                a,self.last_info=choose_action(self.env,self.obs,self.config(),self.models)
                if self.last_info["blocked"]:self.env.failure=self.last_info["selected"]
                else:self.obs,_=self.env.step_task(a)
            if self.env.done or self.env.failure or self.env.step_count>=int(self.limit.get()):self.paused=True
            self.refresh()
        except Exception as e:self.paused=True;self.status.set(str(e))
    def refresh(self):
        e=self.env
        if not self.preview:
            self.status.set(f"{TASKS[e.task]} | {e.phase.upper()} | {'SUCCESS' if e.done else e.failure or ('PAUSED' if self.paused else 'RUNNING')}\n{e.step_count} steps | table {e.height*100:.1f} cm | {self.method.get()}")
            self.detail.set(f"Contact L/R: {self.obs['contact'].tolist()}\nFinger contact force N: {self.obs['finger_force'].round(2).tolist()}\nFinger closure command: {e.grip.tolist()}\nLifted: {e.lifted.tolist()} | dual lift: {e.dual_lift}\nButton travel: {e.max_press*1000:.1f} mm\nDrawer travel: {e.max_drawer*1000:.1f} mm\nSelected action: {self.last_info.get('selected','—')}")
        self.camera()
    def load(self,path):
        data=torch.load(path,map_location="cpu",weights_only=True)
        if data.get("config",{}).get("protocol")!=PROTOCOL:raise ValueError("Use contact-hands-v2 checkpoint, not v3 reaching weights")
        m,model=load_model(path);self.models[m]=model;self.paths[m]=str(Path(path).resolve())
    def pick_weights(self):
        if self.worker:return
        path=filedialog.askopenfilename(filetypes=[("Contact weights","*.pt")])
        if path:
            try:self.load(path);self.job.set("Loaded "+", ".join(self.models))
            except Exception as e:messagebox.showerror("Weights",str(e))
    def start_job(self,train):
        if self.worker:return
        try:
            tasks=[k for k,v in self.test_tasks.items() if v.get()]
            tr=[k for k,v in self.train_tasks.items() if v.get()]
            methods=[k for k,v in self.test_methods.items() if v.get()]
            avail=set(self.models)|({self.learn.get()} if train else set())
            missing=[k for k in methods if any(s in LEARNED and s not in avail for s in self.config(k)["sources"])]
            if missing:raise ValueError("Train/load required models or deselect: "+", ".join(missing))
            if not tasks or not methods or (train and not tr):raise ValueError("Select tasks and methods")
            vals=[int(v.get()) for v in (self.limit,self.demos,self.epochs,self.trials)]
            if min(vals)<1:raise ValueError("Counts must be positive")
            out=Path("runs/contact-lab")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            cmd=[sys.executable,"-u","-m","embodiedforge.contact_bench","--out",str(out),"--tasks",*tasks,"--methods",*methods,
                 "--steps",str(vals[0]),"--demos",str(vals[1]),"--epochs",str(vals[2]),"--trials",str(vals[3]),"--height",str(self.height.get()/100),"--hybrid-base",self.base.get(),"--preview"]
            if train:cmd+=["--train",self.learn.get(),"--train-tasks",*tr]
            if self.paths:cmd+=["--checkpoints",*self.paths.values()]
            self.paused=True;self.progress.set(0);self.losses={};self.job.set("Starting job")
            with self.native.guard():self.saved=(state_snapshot(self.env),self.env.model.body_pos.copy())
            self.worker=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace")
            proc=self.worker
            def reader():
                for line in proc.stdout:
                    try:self.events.put(json.loads(line))
                    except ValueError:self.events.put({"kind":"log","message":line.strip()})
                proc.stdout.close();self.events.put({"kind":"exit","code":proc.wait()})
            threading.Thread(target=reader,daemon=True).start()
        except Exception as e:messagebox.showerror("Experiment",str(e))
    def stop(self):
        if self.worker and self.worker.poll() is None:self.worker.terminate()
    def poll(self):
        frame=None
        for i in range(200):
            try:d=self.events.get_nowait()
            except Empty:break
            k=d.get("kind","trial")
            if k=="frame":frame=d;continue
            if k in ("demo","epoch","trial"):
                self.progress.set(100*d["done"]/d["total"])
                self.job.set(k.upper()+" "+str(d["done"])+"/"+str(d["total"])+(f" loss {d['loss']:.5f}" if k=="epoch" else ""))
                if k=="epoch":
                    self.losses.setdefault(d["method"],[]).append(d["loss"]);plot(self.lossplot,self.losses,True)
                if k=="trial":self.results.insert("end",json.dumps(d["row"],indent=2)+"\n")
            elif k=="checkpoint":self.load(d["path"])
            elif k=="exit":
                frame=None
                if self.saved is not None:
                    with self.native.guard():
                        self.env.model.body_pos[:]=self.saved[1];restore_state(self.env,self.saved[0])
                self.preview=False;self.worker=None;self.saved=None;self.job.set("Completed" if d["code"]==0 else f"Failed/stopped: {d['code']}; see results");self.refresh()
            elif k=="log":self.results.insert("end",d["message"]+"\n")
        if frame is not None and self.worker:
            with self.native.guard():
                self.env.model.body_pos[:]=frame["body_pos"];self.env.data.qpos[:]=frame["qpos"];self.env.data.qvel[:]=frame["qvel"]
                self.env.data.ctrl[:]=frame["ctrl"];self.env.data.mocap_pos[:]=frame["mocap"]
                import mujoco
                mujoco.mj_forward(self.env.model,self.env.data)
            self.preview=True;self.status.set("WORKER PREVIEW | "+frame["label"]);self.camera()
    def open_results(self):
        path=filedialog.askopenfilename(filetypes=[("Contact results","*.json")])
        if path:self.results.delete("1.0","end");self.results.insert("end",Path(path).read_text())
    def tick(self):
        if self.closed:return
        t=time.monotonic()
        try:
            self.poll()
            if not self.paused and not self.worker:self.advance()
            self.native.draw()
        finally:self.root.after(max(10,int(50-1000*(time.monotonic()-t))),self.tick)
    def close(self):
        self.closed=True
        if self.worker:
            self.worker.terminate()
            try:self.worker.wait(timeout=3)
            except subprocess.TimeoutExpired:self.worker.kill()
        self.native.close();self.monitor.close();self.env.close();self.root.destroy()

def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");a=p.parse_args()
    enable_dpi();torch.set_num_threads(2);r=tk.Tk();app=Lab(r,a.smoke);errors=[]
    if a.smoke:
        def check():
            try:
                for k in TASKS:
                    app.task.set(k);app.reset();app.step();assert app.env.task==k and app.env.step_count==1
                app.show_camera();r.update_idletasks();app.camera();assert app.monitor.last is not None
                print("All contact task GUI selectors, single-step and camera passed",flush=True)
            except Exception as e:errors.append(e)
            finally:app.close()
        r.after(500,check)
    r.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
