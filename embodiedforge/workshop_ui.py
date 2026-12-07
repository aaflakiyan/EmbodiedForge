"""One continuous workshop viewer, navigation and manipulation controls."""
import argparse,json,time
import tkinter as tk
from tkinter import ttk,messagebox
from pathlib import Path
import mujoco
from .workshop import Workshop,STATIONS,TASKS
from .native import NativeViewport
from .desktop import style_ui,ScrollPage
from .g1 import JOINTS
from .hands import FINGERS
from .workstation import enable_dpi

class UI:
    def __init__(self,root,smoke=False):
        self.root=root;self.env=Workshop();self.native=NativeViewport(self.env);self.closed=False;self.paused=False
        self.smoke=smoke;self.t0=time.monotonic();self.manual_window=None;self.review_window=None;self.last_stage=None;style_ui(root,1.);root.title("EmbodiedForge | Physical workshop")
        root.geometry("530x780");root.minsize(430,550)
        page=ScrollPage(root);page.pack(fill="both",expand=True,padx=10,pady=8);p=page.body
        ttk.Label(p,text="EmbodiedForge workshop",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text="Six permanent stations · walk, turn, work · one continuous physics scene",wraplength=480).pack(anchor="w",pady=5)
        self.status=tk.StringVar(value="Standing");self.station=tk.StringVar(value="pick_left")
        for key in STATIONS:
            ttk.Button(p,text=TASKS[key],command=lambda k=key:self.select(k)).pack(fill="x",pady=3)
        ttk.Label(p,textvariable=self.status,wraplength=480).pack(anchor="w",pady=8)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Overview",command=self.overview).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Follow robot",command=self.follow).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Pause / resume",command=self.pause).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Reset walking scene",command=self.reset).pack(fill="x",pady=3)
        ttk.Label(p,text="Station learning",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        ttk.Button(p,text="Teach yourself (3 practice attempts)",command=lambda:self.call(self.env.teaching.practice)).pack(fill="x",pady=3)
        ttk.Button(p,text="Take control / teach difficult phase",command=self.take_human,style="Accent.TButton").pack(fill="x",pady=3)
        ttk.Button(p,text="Review demonstration",command=self.review).pack(fill="x",pady=3)
        self.method=tk.StringVar(value="retrieval")
        ttk.Combobox(p,textvariable=self.method,values=("analytical","recorded","retrieval","bc"),state="readonly").pack(fill="x")
        ttk.Button(p,text="Retry / play selected method",command=lambda:self.call(self.retry_selected)).pack(fill="x",pady=3)
        ttk.Button(p,text="Compare four methods from same recorded start",command=lambda:self.call(self.env.teaching.compare)).pack(fill="x",pady=3)
        self.speed=tk.IntVar(value=4)
        row=ttk.Frame(p);row.pack(fill="x");ttk.Label(row,text="Navigation speed (simulation)").pack(side="left")
        ttk.Combobox(row,textvariable=self.speed,values=(1,2,4,8),state="readonly",width=5).pack(side="right")
        self.arm=tk.IntVar(value=0);self.inc=tk.DoubleVar(value=1.);self.joint=tk.StringVar(value=JOINTS[0]);self.finger_joint=tk.StringVar(value=FINGERS[0])
        self.learning=tk.StringVar(value="")
        ttk.Label(p,textvariable=self.learning,wraplength=480).pack(anchor="w",pady=4)
        ttk.Label(p,text="Practice/replay explicitly restores the recorded station start in this same scene. Ordinary task switching never resets physics. Learned methods use approved workshop experience only.",wraplength=480).pack(anchor="w",pady=4)
        self.following=False;self.overview();root.protocol("WM_DELETE_WINDOW",self.close);root.after(20,self.tick)
    def select(self,k):
        try:
            with self.native.guard():self.env.select(k)
            self.station.set(k);self.paused=False;self.follow()
        except Exception as exc:messagebox.showerror("Navigation",str(exc))
    def overview(self):
        self.following=False
        with self.native.guard():
            cam=self.native.handle.cam;cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[0,0,.55];cam.distance=8.6;cam.azimuth=140;cam.elevation=-54
    def follow(self):
        self.following=True
        with self.native.guard():
            cam=self.native.handle.cam;cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.distance=2.8;cam.azimuth=150;cam.elevation=-22
    def pause(self):self.paused=not self.paused
    def reset(self):
        with self.native.guard():self.env.reset()
        self.paused=False;self.last_stage=None
    def call(self,fn):
        try:
            with self.native.guard():fn()
            self.paused=False
        except Exception as exc:messagebox.showerror("Control",str(exc))
    def retry_selected(self):
        self.env.teaching.batch=[];self.env.teaching.evaluating=False
        self.env.teaching.retry(self.method.get())
    def take_human(self):
        try:
            with self.native.guard():self.env.take_human()
            self.paused=False;self.arm.set(self.env.worker.active[0]);self.focus_station();self.show_manual()
        except Exception as exc:messagebox.showerror("Manual control",str(exc))
    def focus_station(self):
        self.following=True
        with self.native.guard():
            cam=self.native.handle.cam;cam.type=mujoco.mjtCamera.mjCAMERA_FREE
            cam.distance=1.95;cam.azimuth=140 if self.env.data.qpos[0]>0 else -40;cam.elevation=-23
    def show_manual(self):
        if self.manual_window and self.manual_window.winfo_exists():
            self.manual_window.deiconify();self.manual_window.lift();return
        win=tk.Toplevel(self.root);self.manual_window=win;win.title("Workshop | Manual teaching");win.geometry("540x710")
        page=ScrollPage(win);page.pack(fill="both",expand=True,padx=8,pady=6);p=page.body
        ttk.Label(p,text="Direct simulation control",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,textvariable=self.status,wraplength=470).pack(anchor="w")
        ttk.Label(p,text="Select a hand. Cartesian movements are relative to the current station; physical contacts remain active.",wraplength=470).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x")
        for k,label in enumerate(("Left","Right")):ttk.Radiobutton(row,text=label,variable=self.arm,value=k).pack(side="left",padx=4)
        ttk.Combobox(row,textvariable=self.inc,values=(.2,.5,1.,2.,5.),state="readonly",width=6).pack(side="right")
        ttk.Label(row,text="cm").pack(side="right")
        for axis,label in enumerate(("Forward","Lateral","Vertical")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            for sign in (-1,1):ttk.Button(row,text=label+(" −" if sign<0 else " +"),command=lambda a=axis,k=sign:self.call(lambda:self.env.worker.jog(self.arm.get(),a,k*self.inc.get()))).pack(side="left",expand=True,fill="x")
        for axis,label in enumerate(("Roll","Pitch","Yaw")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            for sign in (-1,1):ttk.Button(row,text=label+(" −5°" if sign<0 else " +5°"),command=lambda a=axis,k=sign:self.call(lambda:self.env.worker.rotate(self.arm.get(),a,k*5))).pack(side="left",expand=True,fill="x")
        for var,values,fn,inc in ((self.joint,JOINTS,"joint_jog",3),(self.finger_joint,FINGERS,"finger",.1)):
            row=ttk.Frame(p);row.pack(fill="x",pady=3)
            ttk.Combobox(row,textvariable=var,values=values,state="readonly",width=19).pack(side="left")
            for sign in (-1,1):ttk.Button(row,text=f"{sign*inc:+g}",command=lambda v=var,vs=values,f=fn,k=sign*inc:self.call(lambda:getattr(self.env.worker,f)(self.arm.get(),vs.index(v.get()),k))).pack(side="left",expand=True,fill="x")
        row=ttk.Frame(p);row.pack(fill="x")
        for val,label in ((0.,"Open fingers"),(1.,"Close fingers")):ttk.Button(row,text=label,command=lambda v=val:self.call(lambda:self.env.worker.set_grip(self.arm.get(),v))).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Stop jog / measured targets",command=lambda:self.call(self.env.worker.stop_jog)).pack(fill="x",pady=3)
        ttk.Button(p,text="Escape upward +2 cm",command=lambda:self.call(lambda:self.env.worker.jog(self.arm.get(),2,2))).pack(fill="x",pady=3)
        ttk.Button(p,text="Return control to robot",command=lambda:self.call(self.env.resume_work)).pack(fill="x",pady=3)
        ttk.Button(p,text="Finish demonstration / review",command=self.finish_demo).pack(fill="x",pady=3)
        win.protocol("WM_DELETE_WINDOW",win.withdraw)
    def finish_demo(self):
        try:
            if self.env.stage!="working":raise ValueError("No active demonstration")
            with self.native.guard():
                self.env.worker.freeze();self.env.stage="finished";self.env.teaching.finish("Operator ended demonstration")
            self.review()
        except Exception as exc:messagebox.showerror("Review",str(exc))
    def review(self):
        pending=self.env.teaching.pending
        if pending is None:messagebox.showinfo("Review","No pending human demonstration");return
        if self.review_window and self.review_window.winfo_exists():self.review_window.lift();return
        row,_=pending;win=tk.Toplevel(self.root);self.review_window=win;win.title("Review workshop demonstration");win.geometry("540x480")
        p=ttk.Frame(win,padding=10);p.pack(fill="both",expand=True)
        ttk.Label(p,text=row["reason"],wraplength=480).pack(anchor="w")
        flags={}
        for r in row["skills"]:
            v=tk.BooleanVar(value=r["eligible"]);flags[r["id"]]=v
            ttk.Checkbutton(p,text=f"{r['phase']} | {r['human']} human steps | "+("verified" if r["eligible"] else "excluded"),variable=v,state="normal" if r["eligible"] else "disabled").pack(anchor="w")
        def decide(choice):
            try:
                with self.native.guard():self.env.teaching.review(choice,[i for i,v in flags.items() if v.get()])
                win.destroy();self.review_window=None;self.paused=False
            except Exception as exc:messagebox.showerror("Review",str(exc),parent=win)
        for choice,label in (("accept","Accept selected verified skills"),("redo","Reject and redo at same station"),("discard","Discard demonstration")):ttk.Button(p,text=label,command=lambda c=choice:decide(c)).pack(fill="x",pady=4)
        win.protocol("WM_DELETE_WINDOW",lambda:(win.destroy(),setattr(self,"review_window",None)))
    def tick(self):
        if self.closed:return
        try:
            with self.native.guard():
                if not self.paused:
                    for _ in range(self.speed.get() if self.env.stage=="navigate" else 1):
                        self.env.step()
                        if self.env.stage!="navigate":break
                if self.following:self.native.handle.cam.lookat[:]=self.env.data.qpos[:3]
            if self.env.stage=="working" and self.last_stage=="navigate":self.focus_station()
            if self.env.stage=="review" and self.last_stage!="review":self.root.after_idle(self.review)
            self.last_stage=self.env.stage
            self.learning.set(f"Method: {self.env.teaching.method} | approved skills: {sum(len(x) for x in self.env.teaching.approved.values())} | attempts: {len(self.env.teaching.rows)}")
            self.native.draw()
            r=self.env.report();self.status.set(f"{r['status']}\nPosition: {r['position'][0]:.2f}, {r['position'][1]:.2f} m | path: {r['travelled_m']:.2f} m")
        except Exception as exc:self.paused=True;self.status.set(str(exc))
        self.root.after(20,self.tick)
    def close(self):
        self.closed=True;self.native.close();self.root.destroy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--legacy-floating",action="store_true");p.add_argument("--dock-smoke",action="store_true");a=p.parse_args()
    enable_dpi();root=tk.Tk()
    try:
        if a.legacy_floating:app=UI(root,a.smoke)
        else:
            from .workshop_studio import WorkshopStudio
            app=WorkshopStudio(root,a.smoke)
    except Exception:
        root.destroy();raise
    errors=[]
    if a.dock_smoke:
        def check():
            try:
                from .workshop_gui_test import check_gui
                check_gui(app)
            except Exception as e:errors.append(e)
            finally:app.close()
        root.after(500,check)
    elif a.smoke:root.after(500,app.close)
    root.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
