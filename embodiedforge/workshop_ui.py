"""Multi-station physical walking viewer. Manipulation handoff is explicit."""
import argparse,json,sys,subprocess,time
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
        root.geometry("530x640");root.minsize(430,460)
        p=ttk.Frame(root,padding=12);p.pack(fill="both",expand=True)
        ttk.Label(p,text="EmbodiedForge workshop",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text="Six permanent stations · floating-base Unitree G1 · real policy-driven legs",wraplength=480).pack(anchor="w",pady=5)
        self.status=tk.StringVar(value="Standing");self.station=tk.StringVar(value="pick_left")
        for key in STATIONS:
            ttk.Button(p,text=TASKS[key],command=lambda k=key:self.select(k)).pack(fill="x",pady=3)
        ttk.Label(p,textvariable=self.status,wraplength=480).pack(anchor="w",pady=8)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Overview",command=self.overview).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Follow robot",command=self.follow).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Pause / resume",command=self.pause).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Reset walking scene",command=self.reset).pack(fill="x",pady=3)
        ttk.Button(p,text="Open arrived station in Teacher (separate simulation)",command=self.teach).pack(fill="x",pady=5)
        ttk.Label(p,text="Walking uses Unitree's published RL policy with this model. It can fail. The Teacher remains a separate fixed-pelvis manipulation experiment; opening it does not claim integrated walking and grasping.",wraplength=480).pack(anchor="w",pady=8)
        self.following=False;self.overview();root.protocol("WM_DELETE_WINDOW",self.close);root.after(20,self.tick)
    def select(self,k):
        try:self.env.select(k);self.station.set(k);self.paused=False
        except Exception as exc:messagebox.showerror("Navigation",str(exc))
    def overview(self):
        self.following=False
        with self.native.guard():
            cam=self.native.handle.cam;cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.lookat[:]=[.4,0,.50];cam.distance=8.8;cam.azimuth=165;cam.elevation=-50
    def follow(self):
        self.following=True
        with self.native.guard():
            cam=self.native.handle.cam;cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.distance=2.8;cam.azimuth=150;cam.elevation=-22
    def pause(self):self.paused=not self.paused
    def reset(self):
        with self.native.guard():self.env.reset()
        self.paused=False
    def teach(self):
        if self.env.arrived is None:messagebox.showinfo("Station","First navigate successfully to a station.");return
        self.paused=True;subprocess.Popen([sys.executable,"-m","embodiedforge.mentor_ui","--task",self.env.arrived])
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
