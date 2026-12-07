"""Two-window desktop presentation helpers. No additional dependencies."""
import tkinter as tk
from tkinter import ttk, font
import numpy as np
import mujoco

BG="#edf1f6"
PANEL="#ffffff"
INK="#172637"
MUTED="#506477"
ACCENT="#176b73"

def window_layout(width,height):
    """Suggested side-by-side client geometries, including window-decoration margin."""
    width=max(640,int(width));height=max(480,int(height))
    gap=16; w=width-3*gap
    left=int(w*.54);right=w-left
    if width>=1500:right=max(680,right);left=w-right
    h=max(400,height-110)
    return (left,h,gap,30),(right,h,left+2*gap,30)

def render_size(width,height,limit=1440):
    width=max(1,int(width));height=max(1,int(height))
    factor=min(1.,limit/max(width,height))
    return max(1,int(width*factor)),max(1,int(height*factor))

def image(rgb):
    a=np.ascontiguousarray(rgb,dtype=np.uint8);h,w=a.shape[:2]
    return tk.PhotoImage(data=f"P6 {w} {h} 255\n".encode()+a.tobytes(),format="PPM")

def fit_image(rgb,width,height):
    h,w=rgb.shape[:2]
    f=min(max(1,width)/w,max(1,height)/h)
    oh,ow=max(1,int(h*f)),max(1,int(w*f))
    ys=np.minimum((np.arange(oh)*h/oh).astype(int),h-1)
    xs=np.minimum((np.arange(ow)*w/ow).astype(int),w-1)
    return rgb[ys[:,None],xs[None,:]]

def style_ui(root,scale=1.):
    # Tk named fonts respect the display's logical DPI. User scale is independent.
    for name in ("TkDefaultFont","TkTextFont","TkMenuFont","TkHeadingFont","TkCaptionFont","TkSmallCaptionFont","TkFixedFont"):
        f=font.nametofont(name);f.configure(size=max(9,round(11*scale)))
    root.configure(bg=BG)
    s=ttk.Style(root)
    if "clam" in s.theme_names():s.theme_use("clam")
    s.configure(".",font="TkDefaultFont",background=BG,foreground=INK)
    s.configure("TFrame",background=BG)
    s.configure("Card.TFrame",background=PANEL)
    s.configure("TLabel",background=BG,foreground=INK)
    s.configure("Title.TLabel",font=("TkDefaultFont",round(22*scale),"bold"),foreground=INK)
    s.configure("Section.TLabel",font=("TkDefaultFont",round(13*scale),"bold"))
    s.configure("Muted.TLabel",foreground=MUTED)
    s.configure("Metric.TLabel",font=("TkDefaultFont",round(15*scale),"bold"),foreground=ACCENT)
    s.configure("TButton",padding=(10,8))
    s.configure("Accent.TButton",background=ACCENT,foreground="white",padding=(12,9))
    s.map("Accent.TButton",background=[("active","#12535b"),("pressed","#10454c")])
    s.configure("TNotebook",borderwidth=0)
    s.configure("TNotebook.Tab",padding=(10,9))
    s.map("TNotebook.Tab",background=[("selected",PANEL)],foreground=[("selected",ACCENT)])
    s.configure("Treeview",rowheight=round(27*scale),background=PANEL,fieldbackground=PANEL)
    s.configure("Treeview.Heading",font=("TkDefaultFont",round(10*scale),"bold"))
    s.configure("TLabelframe",padding=8)
    s.configure("TLabelframe.Label",font=("TkDefaultFont",round(12*scale),"bold"),foreground=ACCENT)
    s.configure("Horizontal.TScale",sliderlength=26)

class ScrollPage(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent)
        self.canvas=tk.Canvas(self,bg=BG,highlightthickness=0)
        bar=ttk.Scrollbar(self,orient="vertical",command=self.canvas.yview)
        bar.pack(side="right",fill="y");self.canvas.pack(side="left",fill="both",expand=True)
        self.canvas.configure(yscrollcommand=bar.set)
        self.body=ttk.Frame(self.canvas,padding=12)
        self.item=self.canvas.create_window((0,0),anchor="nw",window=self.body)
        self.body.bind("<Configure>",lambda _:self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>",lambda e:self.canvas.itemconfigure(self.item,width=e.width))
        # Bind only when pointer is in this page, not globally or in the simulation window.
        self.bind_all("<MouseWheel>",self.wheel,add="+")
        self.bind_all("<Button-4>",self.wheel,add="+")
        self.bind_all("<Button-5>",self.wheel,add="+")
    def wheel(self,event):
        if not self.winfo_ismapped():return
        widget=self.winfo_containing(event.x_root,event.y_root)
        if widget is None or not str(widget).startswith(str(self)+"."):return
        if isinstance(widget,(tk.Text,ttk.Treeview,ttk.Combobox)):return
        delta=-1 if getattr(event,"num",0)==4 else 1 if getattr(event,"num",0)==5 else -int(event.delta/120) or (-1 if event.delta>0 else 1)
        self.canvas.yview_scroll(delta*3,"units")
        return "break"

class Viewport:
    """Resizable orbit/pan/zoom MuJoCo rendering on the same GUI thread and MjData."""
    def __init__(self,root,env,status,geometry,quality=1440):
        self.root=root;self.env=env;self.quality=quality;self.renderer=None
        self.pending=None;self.closed=False;self.drag_origin=None;self.shape=None
        self.camera=mujoco.MjvCamera();mujoco.mjv_defaultCamera(self.camera)
        self.window=tk.Toplevel(root);self.window.title("EmbodiedForge | Live MuJoCo simulation")
        self.window.geometry("%dx%d+%d+%d"%geometry)
        self.window.minsize(380,360);self.window.configure(bg="#101c29")
        self.window.protocol("WM_DELETE_WINDOW",self.hide)
        top=ttk.Frame(self.window,padding=(12,8));top.pack(fill="x")
        ttk.Label(top,text="UNITREE G1  /  LIVE SIMULATION",style="Section.TLabel").pack(side="left")
        bar=ttk.Frame(self.window,padding=(8,5));bar.pack(fill="x")
        for label,mode in (("Perspective","orbit"),("Front","front"),("Side","side"),("Overhead","overhead")):
            ttk.Button(bar,text=label,command=lambda m=mode:self.preset(m)).pack(side="left",padx=2)
        ttk.Button(bar,text="Fit",command=lambda:self.preset("orbit")).pack(side="right")
        self.canvas=tk.Canvas(self.window,bg="#101c29",highlightthickness=0)
        self.canvas.pack(fill="both",expand=True)
        self.picture=self.canvas.create_image(0,0,anchor="center")
        self.canvas.bind("<Configure>",self.resize)
        self.canvas.bind("<ButtonPress-1>",self.begin_drag);self.canvas.bind("<B1-Motion>",self.orbit)
        self.canvas.bind("<ButtonPress-3>",self.begin_drag);self.canvas.bind("<B3-Motion>",self.pan)
        self.canvas.bind("<MouseWheel>",self.zoom);self.canvas.bind("<Button-4>",self.zoom);self.canvas.bind("<Button-5>",self.zoom)
        ttk.Label(self.window,text="Left drag: orbit  •  Right drag: pan  •  Wheel: zoom",padding=(10,4)).pack(fill="x")
        ttk.Label(self.window,textvariable=status,justify="left",padding=(10,6)).pack(fill="x")
        self.preset("orbit",draw=False)
    def hide(self):self.window.withdraw()
    def show(self):
        self.window.deiconify();self.window.lift();self.window.after_idle(self.draw)
    def begin_drag(self,e):self.drag_origin=(e.x,e.y)
    def orbit(self,e):
        if self.drag_origin is None:return
        dx=e.x-self.drag_origin[0];dy=e.y-self.drag_origin[1];self.drag_origin=(e.x,e.y)
        self.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth=(self.camera.azimuth-.45*dx)%360
        self.camera.elevation=float(np.clip(self.camera.elevation+.45*dy,-89,89))
        self.draw()
    def pan(self,e):
        if self.drag_origin is None:return
        dx=e.x-self.drag_origin[0];dy=e.y-self.drag_origin[1];self.drag_origin=(e.x,e.y)
        self.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        a=np.deg2rad(self.camera.azimuth);el=np.deg2rad(self.camera.elevation)
        right=np.array([-np.sin(a),np.cos(a),0.])
        up=np.array([-np.sin(el)*np.cos(a),-np.sin(el)*np.sin(a),np.cos(el)])
        scale=self.camera.distance/max(1,self.canvas.winfo_height())
        self.camera.lookat[:]+=scale*(-dx*right+dy*up)
        self.draw()
    def zoom(self,e):
        direction=1 if getattr(e,"num",0)==4 else -1 if getattr(e,"num",0)==5 else 1 if e.delta>0 else -1
        self.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance=float(np.clip(self.camera.distance*(.87 if direction>0 else 1/.87),.35,7))
        self.draw();return "break"
    def preset(self,mode,draw=True):
        self.camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:]=[.30,0,.82];self.camera.distance=2.35
        self.camera.azimuth,self.camera.elevation={"orbit":(135,-18),"front":(180,0),"side":(90,0),"overhead":(90,-89)}[mode]
        if draw:self.draw()
    def resize(self,e):
        if self.pending is not None:self.window.after_cancel(self.pending)
        self.pending=self.window.after(120,self.resize_now)
    def resize_now(self):
        self.pending=None;self.draw()
    def draw(self):
        if self.closed or not self.window.winfo_viewable():return
        w,h=self.canvas.winfo_width(),self.canvas.winfo_height()
        if w<10 or h<10:return
        size=render_size(w,h,self.quality)
        if size!=self.shape:
            # Rebuild only when viewport changes; rendering buffers stay bounded.
            if self.renderer is not None:self.renderer.close()
            self.renderer=None
            self.renderer=mujoco.Renderer(self.env.model,height=size[1],width=size[0])
            self.shape=size
        self.renderer.update_scene(self.env.data,camera=self.camera)
        rgb=self.renderer.render().copy()
        self.canvas.image=image(fit_image(rgb,w,h))
        self.canvas.itemconfigure(self.picture,image=self.canvas.image)
        self.canvas.coords(self.picture,w//2,h//2)
    def close(self):
        self.closed=True
        if self.pending is not None:self.window.after_cancel(self.pending)
        if self.renderer is not None:self.renderer.close()
        self.window.destroy()
