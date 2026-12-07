"""Calibrated camera guidance for the operator, never passed to a policy."""
import tkinter as tk
from tkinter import ttk
import numpy as np
from .desktop import image,fit_image
from .native import depth_rgb

CAMERAS={"Overhead (policy)":"overhead","Torso (robot)":"torso_view",
         "Left wrist (robot)":"left_wrist_view","Right wrist (robot)":"right_wrist_view",
         "Front (external)":"front_view"}

def project(model,data,name,points,width,height):
    cid=model.camera(name).id
    xyz=(np.asarray(points,float)-data.cam_xpos[cid])@data.cam_xmat[cid].reshape(3,3)
    depth=-xyz[:,2]
    f=height/(2*np.tan(np.deg2rad(model.cam_fovy[cid])/2))
    with np.errstate(divide="ignore",invalid="ignore"):
        uv=np.column_stack((width/2+f*xyz[:,0]/depth,height/2-f*xyz[:,1]/depth))
    return uv,(depth>0.01)&np.isfinite(uv).all(axis=1)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)

class GuidanceMonitor:
    def __init__(self,root,env,refresh):
        self.env=env;self.refresh=refresh
        self.window=tk.Toplevel(root);self.window.title("EmbodiedForge | Robot vision & guidance")
        self.window.geometry("920x540");self.window.minsize(420,300)
        self.window.protocol("WM_DELETE_WINDOW",self.window.withdraw)
        row=ttk.Frame(self.window,padding=8);row.pack(fill="x")
        self.camera=tk.StringVar(value="Torso (robot)")
        choice=ttk.Combobox(row,textvariable=self.camera,values=list(CAMERAS),state="readonly",width=20)
        choice.pack(side="left");choice.bind("<<ComboboxSelected>>",lambda _:refresh())
        self.overlay=tk.BooleanVar(value=True)
        ttk.Checkbutton(row,text="AR guidance",variable=self.overlay,command=refresh).pack(side="left",padx=8)
        self.note=tk.StringVar(value="Diagnostic overlay — not a learned policy input")
        ttk.Label(self.window,textvariable=self.note,wraplength=850,padding=8).pack(fill="x")
        body=ttk.Frame(self.window,padding=8);body.pack(fill="both",expand=True)
        self.canvases=[]
        for title in ("Actual RGB camera","Depth — near = light"):
            p=ttk.Frame(body);p.pack(side="left",fill="both",expand=True,padx=4)
            ttk.Label(p,text=title).pack(anchor="w")
            canvas=tk.Canvas(p,bg="#172637",highlightthickness=0,width=220,height=220)
            canvas.pack(fill="both",expand=True);self.canvases.append(canvas)
        self.last=None;self.pending=None
        body.bind("<Configure>",self.resize);self.window.withdraw()

    def resize(self,event):
        if self.pending is not None:self.window.after_cancel(self.pending)
        self.pending=self.window.after(120,self.redraw)

    def redraw(self):
        self.pending=None
        if self.last is not None:self.paint(*self.last)

    def show(self):self.window.deiconify();self.window.lift()

    def update(self,obs,preview=False,manual=None):
        if not self.window.winfo_viewable():return
        env=self.env;name=CAMERAS[self.camera.get()]
        if name=="overhead" and not preview and obs.get("rgb") is not None and obs.get("depth") is not None:rgb,depth=obs["rgb"],obs["depth"]
        else:
            env.renderer.update_scene(env.data,camera=name);rgb=env.renderer.render().copy()
            env.renderer.enable_depth_rendering()
            try:
                env.renderer.update_scene(env.data,camera=name);depth=env.renderer.render().copy()
            finally:env.renderer.disable_depth_rendering()
        annotations=[]
        if self.overlay.get() and not preview:
            targets=manual if manual is not None else obs["targets"]
            if obs["valid"] or manual is not None:
                for i,side in enumerate(("L","R")):
                    annotations.append((obs["tips"][i],targets[i],side+" target","#e879f9" if i==0 else "#22d3ee"))
                if env.task=="push" and env.block_est is not None:
                    annotations.append((env.block_est,np.array([*env.goal,env.height+.005]),"Block → goal","#a3e635"))
            pts=np.asarray([p for a,b,_,_ in annotations for p in (a,b)]).reshape(-1,3)
            if len(pts):
                uv,valid=project(env.model,env.data,name,env.world_points(pts) if hasattr(env,"world_points") else pts,rgb.shape[1],rgb.shape[0])
                annotations=[(uv[2*i],uv[2*i+1],label,color) for i,(_,_,label,color) in enumerate(annotations) if valid[2*i] and valid[2*i+1]]
            self.note.set("Projected measured tips → commanded subgoals; arrows are not planned collision-free paths. Off-screen arrows omitted.")
        else:self.note.set("Raw diagnostic camera; worker preview has no guidance overlay." if preview else "Raw camera — overlay disabled.")
        self.last=(rgb,depth,annotations);self.paint(*self.last)

    def paint(self,rgb,depth,annotations):
        for i,(canvas,frame) in enumerate(zip(self.canvases,(rgb,depth_rgb(depth)))):
            w=max(1,canvas.winfo_width());h=max(1,canvas.winfo_height())
            if w<10 or h<10:continue
            fitted=fit_image(frame,w,h);hh,ww=fitted.shape[:2];x=(w-ww)/2;y=(h-hh)/2
            canvas.delete("all");canvas.image=image(fitted);canvas.create_image(x,y,image=canvas.image,anchor="nw")
            if i==0:
                for a,b,label,color in annotations:
                    a=np.asarray(a)*[ww/rgb.shape[1],hh/rgb.shape[0]]+[x,y]
                    b=np.asarray(b)*[ww/rgb.shape[1],hh/rgb.shape[0]]+[x,y]
                    canvas.create_line(*a,*b,fill=color,width=3,arrow="last")
                    canvas.create_oval(b[0]-6,b[1]-6,b[0]+6,b[1]+6,outline=color,width=2)
                    canvas.create_text(b[0]+8,b[1]-10,text=label,fill=color,anchor="w")

    def close(self):
        if self.pending is not None:self.window.after_cancel(self.pending)
        self.window.destroy()
