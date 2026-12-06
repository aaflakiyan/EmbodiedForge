"""One continuous workshop viewer, navigation and manipulation controls."""
import argparse,json,time
import tkinter as tk
from tkinter import ttk,messagebox
from pathlib import Path
import mujoco
from .workshop import Workshop,STATIONS,TASKS
from .native import NativeViewport
from .desktop import style_ui
from .workstation import enable_dpi

class UI:
    def __init__(self,root,smoke=False):
        self.root=root;self.env=Workshop();self.native=NativeViewport(self.env);self.closed=False;self.paused=False
        self.smoke=smoke;self.t0=time.monotonic();style_ui(root,1.);root.title("EmbodiedForge | Physical workshop")
        root.geometry("530x780");root.minsize(430,550)
        p=ttk.Frame(root,padding=12);p.pack(fill="both",expand=True)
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
        ttk.Label(p,text="Manual assistance at current station",style="Section.TLabel").pack(anchor="w",pady=(8,2))
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Take control",command=lambda:self.call(self.env.take_human)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Resume task",command=lambda:self.call(self.env.resume_work)).pack(side="left",expand=True,fill="x")
        self.arm=tk.IntVar(value=0);row=ttk.Frame(p);row.pack(fill="x")
        for i,label in enumerate(("Left","Right")):ttk.Radiobutton(row,text=label,variable=self.arm,value=i).pack(side="left",padx=5)
        for axis,label in enumerate(("Forward","Lateral","Vertical")):
            row=ttk.Frame(p);row.pack(fill="x")
            for sign in (-1,1):ttk.Button(row,text=label+(" −1 cm" if sign<0 else " +1 cm"),command=lambda a=axis,s=sign:self.call(lambda:self.env.worker.jog(self.arm.get(),a,s))).pack(side="left",expand=True,fill="x")
        row=ttk.Frame(p);row.pack(fill="x")
        for val,label in ((0.,"Open fingers"),(1.,"Close fingers")):ttk.Button(row,text=label,command=lambda v=val:self.call(lambda:self.grip(v))).pack(side="left",expand=True,fill="x")
        ttk.Label(p,text="Experimental floating-base manipulation. The locomotion policy continues balancing while arm controllers work. Failures are reported; no teleport or attachment. These manual controls are not yet connected to PRISM training.",wraplength=480).pack(anchor="w",pady=8)
        self.following=False;self.overview();root.protocol("WM_DELETE_WINDOW",self.close);root.after(20,self.tick)
    def select(self,k):
        try:
            with self.native.guard():self.env.select(k)
            self.station.set(k);self.paused=False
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
        self.paused=False
    def call(self,fn):
        try:
            with self.native.guard():fn()
            self.paused=False
        except Exception as exc:messagebox.showerror("Control",str(exc))
    def grip(self,value):
        if not self.env.worker.manual:raise ValueError("Take control first")
        if self.arm.get() not in self.env.worker.active:raise ValueError("Select active hand")
        self.env.worker.grip[self.arm.get()]=value
    def tick(self):
        if self.closed:return
        try:
            with self.native.guard():
                if not self.paused:self.env.step()
                if self.following:self.native.handle.cam.lookat[:]=self.env.data.qpos[:3]
            self.native.draw()
            r=self.env.report();self.status.set(f"{r['status']}\nPosition: {r['position'][0]:.2f}, {r['position'][1]:.2f} m | path: {r['travelled_m']:.2f} m")
        except Exception as exc:self.paused=True;self.status.set(str(exc))
        self.root.after(20,self.tick)
    def close(self):
        self.closed=True;self.native.close();self.root.destroy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");a=p.parse_args()
    enable_dpi();root=tk.Tk()
    try:app=UI(root,a.smoke)
    except Exception:
        root.destroy();raise
    if a.smoke:root.after(500,app.close)
    root.mainloop()
if __name__=="__main__":main()
