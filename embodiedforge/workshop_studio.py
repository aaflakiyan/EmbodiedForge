"""The original Teacher UI, with a navigation layer and shared PRISM windows."""
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import mujoco
from .workshop import Workshop,STATIONS
from .workshop_docked import DockedEnv
from .mentor_ui import Studio
from .mentor import compile_task,TASKS
from .native import NativeViewport

class WorkshopStudio(Studio):
    def __init__(self,root,smoke=False):
        self.workshop=Workshop(supported=True);env=DockedEnv(self.workshop);native=NativeViewport(env)
        self.pending_task=None;self.child=None;self.last_sessions={};self.nav_speed=tk.IntVar(value=4);self.nav_status=tk.StringVar(value="Select a task, then Teach yourself")
        super().__init__(root,smoke,env,native)
        root.title("EmbodiedForge | Complete workshop Teacher")
        self.overview()
    def _build(self):
        p=ttk.Frame(self.root,padding=8);p.pack(fill="x")
        ttk.Label(p,text="WORKSHOP  /  Walk → Dock → Teach",style="Title.TLabel").pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x")
        for label,fn in (("Overview",self.overview),("Focus station",self.focus),("Retry navigation",self.retry_nav)):
            ttk.Button(row,text=label,command=fn).pack(side="left",expand=True,fill="x")
        ttk.Label(p,textvariable=self.nav_status,wraplength=440).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text="Navigation simulation speed").pack(side="left")
        ttk.Combobox(row,textvariable=self.nav_speed,values=(1,2,4,8),state="readonly",width=5).pack(side="right")
        for i,(task,label) in enumerate(TASKS.items()):
            if i%2==0:row=ttk.Frame(p);row.pack(fill="x")
            ttk.Button(row,text=task.replace("_"," ").title(),command=lambda t=task:self.choose(t)).pack(side="left",expand=True,fill="x",padx=2,pady=2)
        ttk.Button(p,text="Open saved PRISM session at current station",command=self.saved_prism).pack(fill="x",pady=2)
        super()._build()
    def open_workshop(self):self.overview()
    def choose(self,task):
        self.instruction.set(TASKS[task]);self.start()
    def overview(self):
        with self.native.guard():
            c=self.native.handle.cam;c.type=mujoco.mjtCamera.mjCAMERA_FREE;c.lookat[:]=[0,0,.55];c.distance=8.6;c.azimuth=140;c.elevation=-54
    def focus(self):
        with self.native.guard():
            c=self.native.handle.cam;c.type=mujoco.mjtCamera.mjCAMERA_FREE;c.lookat[:]=self.workshop.data.qpos[:3];c.lookat[2]+=.10;c.distance=2.15;c.azimuth=140 if self.workshop.data.qpos[0]>0 else -40;c.elevation=-22
    def retry_nav(self):
        if self.child:return
        if self.workshop.fallen:
            messagebox.showinfo("Navigation","The robot fell. Close/relaunch to explicitly reset the scene.");return
        if self.pending_task:
            with self.native.guard():self.workshop.select(self.pending_task)
    def start(self):
        if self.child:messagebox.showinfo("Workshop","Close the policy comparison panel before changing tasks.");return
        try:task=compile_task(self.instruction.get())["task"]
        except Exception as exc:messagebox.showerror("Task",str(exc));return
        if self.session and self.session.stage in ("review","learning"):
            messagebox.showinfo("Workshop","Finish the current review or training job before switching tasks.");return
        if self.session and self.session.stage=="human":
            messagebox.showinfo("Workshop","Finish and review the active human demonstration before switching tasks.");return
        if self.session and self.session.task==task:
            messagebox.showinfo("Session","Use New session for a new experiment at this table.");return
        if self.session:
            self.last_sessions[self.session.task]=str(self.session.out);self.new()
        self.pending_task=task;self.running=False
        if self.workshop.stage=="docked" and self.workshop.arrived==task:
            self.pending_task=None
            if self.env.task!=task:
                with self.native.guard():self.env.activate(task)
            super().start();return
        try:
            with self.native.guard():self.workshop.select(task)
            self.obs=None;self.nav_status.set(self.workshop.status);self.overview()
        except Exception as exc:messagebox.showerror("Navigation",str(exc))
    def new(self):
        if self.child:return
        if self.session:self.last_sessions[self.session.task]=str(self.session.out)
        super().new()
    def call(self,fn,*args):
        if not self.child and self.pending_task is None:super().call(fn,*args)
    def step(self):
        if not self.child and self.pending_task is None:super().step()
    def resume(self):
        if not self.child and self.pending_task is None:super().resume()
    def camera(self):
        if self.child or self.obs is None:return
        super().camera()
    def _child_closed(self):
        self.child=None
        # Child trials reset the shared physics; do not resume stale Teacher state.
        self.running=False
        if self.session:
            self.last_sessions[self.session.task]=str(self.session.out);self.session.close();self.session=None
        self.obs=self.env.obs;self.status.set("Docked — start a new Teacher session or reopen a recording")
    def saved_prism(self):
        if self.child:return
        path=filedialog.askdirectory(title="Choose a recorded Teacher session")
        if path:self.prism(path)
    def prism(self,path=None):
        if self.child:return
        path=path or (str(self.session.out) if self.session else self.last_sessions.get(self.env.task) or filedialog.askdirectory(title="Choose a recorded docked Teacher session"))
        if not path:return
        if self.workshop.stage!="docked":messagebox.showinfo("PRISM","Dock at the task first.");return
        if self.session and self.session.stage in ("learning","review","human"):
            messagebox.showinfo("PRISM","Finish the current teaching, review or training first.");return
        try:
            from .prism import load_approved
            task,records=load_approved(path)
            if task!=self.env.task:raise ValueError("Recording belongs to another station")
            if not records:raise ValueError("No approved completed phases")
            self.running=False
            from .prism_ui import Workbench
            win=tk.Toplevel(self.root);self.child=Workbench(win,path,self.env,self.native,self._child_closed)
        except Exception as exc:
            if "win" in locals():win.destroy()
            messagebox.showerror("PRISM",str(exc))
    def play(self):
        if self.child:return
        if self.workshop.stage!="docked":messagebox.showinfo("Playback","Dock at a station first.");return
        if self.session and self.session.stage in ("learning","review","human"):
            messagebox.showinfo("Playback","Finish the current teaching, review or training first.");return
        path=None
        if self.session:
            for p in (self.session.out/"qualified.pt",self.session.out/f"candidate-{self.session.cycle}.pt",self.session.out/"skills.pt"):
                if p.is_file():path=str(p);break
        if not path:path=filedialog.askopenfilename(filetypes=[("Checkpoint","*.pt")])
        if not path:return
        try:
            from .skill_player import Player
            self.running=False;win=tk.Toplevel(self.root)
            self.child=Player(win,self.env.task,path,env=self.env,native=self.native,on_close=self._child_closed)
        except Exception as exc:
            if "win" in locals():win.destroy()
            messagebox.showerror("Playback",str(exc))
    def tick(self):
        if self.closed:return
        if self.child:
            self.root.after(30,self.tick);return
        if self.pending_task is not None:
            try:
                with self.native.guard():
                    if self.workshop.stage in ("navigate","undock"):
                        for _ in range(self.nav_speed.get()):
                            self.workshop.step()
                            if self.workshop.stage not in ("navigate","undock") or self.workshop.fallen:break
                    if self.workshop.stage=="docked" and self.workshop.arrived==self.pending_task:
                        self.env.activate(self.pending_task);self.pending_task=None
                        self.instruction.set(TASKS[self.env.task])
                self.nav_status.set(self.workshop.status)
                if self.workshop.fallen or self.workshop.stage=="idle":
                    self.status.set("Navigation stopped — retry or explicitly reset")
                if self.pending_task is None:
                    self.focus();super().start()
                self.native.draw()
            except Exception as exc:self.pending_task=None;self.nav_status.set(str(exc))
            self.root.after(20,self.tick);return
        super().tick()
    def close(self):
        if self.child:self.child.close()
        super().close()
