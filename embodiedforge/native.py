"""Native MuJoCo passive viewer and an optional real RGB-D camera monitor."""
from contextlib import nullcontext
import tkinter as tk
from tkinter import ttk
import numpy as np
import mujoco
from mujoco import viewer
from .desktop import image,fit_image

class NativeViewport:
    def __init__(self,env):
        self.env=env;self.handle=None
        self.show()

    def running(self):
        return self.handle is not None and self.handle.is_running()

    def guard(self):
        return self.handle.lock() if self.running() else nullcontext()

    def show(self):
        if self.running():return
        self.handle=viewer.launch_passive(self.env.model,self.env.data,show_left_ui=False,show_right_ui=False)
        self.preset("orbit")
        self.draw()

    def preset(self,name):
        if not self.running():return
        with self.handle.lock():
            cam=self.handle.cam
            if name in ("overhead","overview","torso_view"):
                cam.type=mujoco.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid=self.env.model.camera(name).id
            else:
                cam.type=mujoco.mjtCamera.mjCAMERA_FREE
                cam.lookat[:]=[.30,0,.82];cam.distance=2.35
                cam.azimuth,cam.elevation={"orbit":(135,-18),"front":(180,0),"side":(90,0)}[name]

    def draw(self):
        if self.running():self.handle.sync()

    def close(self):
        if self.handle is not None:self.handle.close()
        self.handle=None

def depth_rgb(depth):
    depth=np.nan_to_num(depth,nan=2.,posinf=2.,neginf=0.)
    gray=(np.clip((2-depth)/1.7,0,1)*255).astype(np.uint8)
    return np.repeat(gray[:,:,None],3,axis=2)

class CameraMonitor:
    def __init__(self,root):
        self.window=tk.Toplevel(root);self.window.title("EmbodiedForge | RGB-D camera monitor")
        self.window.geometry("760x420");self.window.minsize(380,230)
        self.window.protocol("WM_DELETE_WINDOW",self.window.withdraw)
        ttk.Label(self.window,text="POLICY SENSOR  •  Overhead RGB-D",style="Section.TLabel",padding=10).pack(anchor="w")
        self.body=ttk.Frame(self.window,padding=8);self.body.pack(fill="both",expand=True)
        self.labels=[]
        for title in ("RGB — actual observation","Depth — near = light"):
            panel=ttk.Frame(self.body);panel.pack(side="left",fill="both",expand=True,padx=4)
            ttk.Label(panel,text=title).pack(anchor="w")
            label=ttk.Label(panel,anchor="center");label.pack(fill="both",expand=True)
            self.labels.append(label)
        self.window.withdraw()

    def show(self):self.window.deiconify();self.window.lift()

    def update(self,obs):
        if not self.window.winfo_viewable():return
        width=max(80,(self.body.winfo_width()-30)//2)
        height=max(80,self.body.winfo_height()-40)
        for label,frame in zip(self.labels,(obs["rgb"],depth_rgb(obs["depth"]))):
            label.image=image(fit_image(frame,width,height))
            label.configure(image=label.image)

    def close(self):self.window.destroy()
