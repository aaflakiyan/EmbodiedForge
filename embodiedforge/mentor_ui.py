"""One-screen autonomous robot teacher. Native MuJoCo + live sensor guidance."""
import argparse,json,time,subprocess,sys
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
import numpy as np
import webbrowser
from .mentor import Mentor,MentorEnv,TASKS,ALIASES
from .native import NativeViewport,place_native_windows
from .guidance import GuidanceMonitor
from .desktop import style_ui,ScrollPage
from .workstation import enable_dpi,layout

class Studio:
    def __init__(self,root,smoke=False,env=None,native=None):
        self.root=root;style_ui(root,1.);root.title("EmbodiedForge | Autonomous teacher")
        self.rect,panel=layout(root.winfo_screenwidth(),root.winfo_screenheight())
        root.geometry("%dx%d+%d+%d"%panel);root.minsize(460,450)
        self.env=env if env is not None else MentorEnv();self.obs=self.env.obs if env is not None else self.env.reset_task("button",.8,0)
        self.native=native if native is not None else NativeViewport(self.env);self.monitor=GuidanceMonitor(root,self.env,self.camera)
        self.session=None;self.running=False;self.closed=False
        self.instruction=tk.StringVar(value="press the button");self.status=tk.StringVar(value="Ready")
        self.detail=tk.StringVar(value="Choose a physical task and press Teach yourself.")
        self.count=tk.StringVar(value="");self.arm=tk.StringVar(value="left");self.finger_joint=tk.StringVar(value="thumb_0");self.arm_joint=tk.StringVar(value="shoulder_pitch");self.jog_increment=tk.DoubleVar(value=1.);self.manual_mode=tk.StringVar(value="assisted")
        self.height=tk.DoubleVar(value=80);self.attempts=tk.StringVar(value="5")
        self.steps=tk.StringVar(value="300");self.epochs=tk.StringVar(value="12");self.trials=tk.StringVar(value="2");self.reuse=tk.BooleanVar(value=True)
        self.last_summary=None;self._skill_cache=None;self._last_camera_tick=0.;self.review_window=None;self.review_id=None;self.manual_window=None;self.last_stage=None;self._build()
        root.protocol("WM_DELETE_WINDOW",self.close)
        if not smoke:root.after(500,self.arrange)
        root.after(30,self.tick)
    def _build(self):
        head=ttk.Frame(self.root,padding=10);head.pack(fill="x")
        ttk.Label(head,text="EmbodiedForge",style="Title.TLabel").pack(anchor="w")
        ttk.Label(head,text="AUTONOMOUS TEACHER  /  Task → Practice → Learn → Verify",wraplength=480,style="Muted.TLabel").pack(anchor="w")
        row=ttk.Frame(head);row.pack(fill="x",pady=4)
        for title,fn in (("RGB-D",self.show_camera),("Arrange",self.arrange),("MuJoCo",self.open_native),("Help",self.help)):
            ttk.Button(row,text=title,command=fn).pack(side="left",expand=True,fill="x",padx=2)
        row=ttk.Frame(head);row.pack(fill="x",pady=2)
        ttk.Button(row,text="Workshop",command=self.open_workshop).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Manual panel",command=self.show_manual,style="Accent.TButton").pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Direct control",command=lambda:self.call("set_manual_mode","direct")).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Stop jog",command=lambda:self.call("stop_jog")).pack(side="left",expand=True,fill="x")
        page=ScrollPage(self.root);page.pack(fill="both",expand=True,padx=8,pady=4);p=page.body
        ttk.Label(p,text="1. Tell the robot what to do",style="Section.TLabel").pack(anchor="w")
        ttk.Entry(p,textvariable=self.instruction).pack(fill="x",pady=5)
        combo=ttk.Combobox(p,values=[TASKS[k] for k in TASKS],state="readonly")
        combo.set("Choose a supported example");combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>",lambda _:self.instruction.set(combo.get()))
        ttk.Label(p,text="Supported task language only. No external API or model download is required.",wraplength=440).pack(anchor="w")
        params=ttk.LabelFrame(p,text="Experiment budget (change before starting)");params.pack(fill="x",pady=6)
        for title,var in (("Practice attempts",self.attempts),("Steps per episode",self.steps),("Training epochs",self.epochs),("Held-out trials per method",self.trials),("Table cm",self.height)):
            row=ttk.Frame(params);row.pack(fill="x");ttk.Label(row,text=title).pack(side="left");ttk.Entry(row,textvariable=var,width=8).pack(side="right")
        ttk.Checkbutton(p,text="Reuse a previously qualified skill",variable=self.reuse).pack(anchor="w")
        ttk.Button(p,text="Teach yourself",style="Accent.TButton",command=self.start).pack(fill="x",pady=5)
        row=ttk.Frame(p);row.pack(fill="x")
        for title,fn in (("Pause",self.pause),("Continue",self.resume),("Step",self.step),("New session",self.new)):
            ttk.Button(row,text=title,command=fn).pack(side="left",expand=True,fill="x",padx=2)
        ttk.Separator(p).pack(fill="x",pady=8)
        ttk.Label(p,text="2. Watch the reasoning and progress",style="Section.TLabel").pack(anchor="w")
        ttk.Label(p,textvariable=self.status,style="Metric.TLabel",wraplength=440).pack(anchor="w",pady=3)
        ttk.Label(p,textvariable=self.count,wraplength=440).pack(anchor="w")
        ttk.Label(p,textvariable=self.detail,wraplength=440,justify="left").pack(anchor="w",pady=5)
        ttk.Label(p,text="Skill competency — completed / attempted (autonomous)",wraplength=440).pack(anchor="w")
        self.skills=ttk.Treeview(p,columns=("phase","auto","human","status"),show="headings",height=9)
        for k,title,w in (("phase","Phase",95),("auto","Auto",55),("human","Human",55),("status","Status",130)):
            self.skills.heading(k,text=title);self.skills.column(k,width=w)
        self.skills.pack(fill="x",pady=4)
        self.log=tk.Text(p,height=7,width=36,wrap="word",bg="#172637",fg="#e2e8f0");self.log.pack(fill="x")
        ttk.Label(p,text="3. Human help, only when needed",style="Section.TLabel").pack(anchor="w",pady=(8,0))
        ttk.Button(p,text="Teach the difficult phase",command=self.take_human,style="Accent.TButton").pack(fill="x",pady=3)
        ttk.Button(p,text="Practise weak skill (2 attempts)",command=lambda:self.call("focus")).pack(fill="x")
        ttk.Button(p,text="Try two more autonomous episodes",command=self.retry).pack(fill="x")
        ttk.Label(p,text="Manual assistance — simulation only").pack(anchor="w",pady=(5,0))
        for mode,label in (("assisted","Assisted — predictive contact checks"),("direct","Direct — no predictive veto")):
            ttk.Radiobutton(p,text=label,variable=self.manual_mode,value=mode,command=self.change_mode).pack(anchor="w")
        ttk.Label(p,text="Direct still uses physics and motor limits. Bounded direct jogs continue through contact; use Stop jog to cancel.",wraplength=440).pack(anchor="w")
        ttk.Button(p,text="Stop jog / reset targets",command=lambda:self.call("stop_jog")).pack(fill="x",pady=3)
        row=ttk.Frame(p);row.pack(fill="x")
        for side in ("left","right"):ttk.Radiobutton(row,text=side.title(),variable=self.arm,value=side).pack(side="left",padx=6)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Label(row,text="Jog distance (cm)").pack(side="left");ttk.Combobox(row,textvariable=self.jog_increment,values=(.2,.5,1.,2.,5.),state="readonly",width=7).pack(side="right")
        for axis,title in enumerate(("X forward","Y lateral","Z up")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            for sign in (-1,1):ttk.Button(row,text=title+(" −" if sign<0 else " +"),command=lambda a=axis,s=sign:self.jog(a,s)).pack(side="left",fill="x",expand=True)
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Close fingers",command=lambda:self.grip(True)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Open fingers",command=lambda:self.grip(False)).pack(side="left",expand=True,fill="x")
        ttk.Label(p,text="Wrist orientation — world axes (5° increments)").pack(anchor="w",pady=(5,0))
        for axis,title in enumerate(("Roll X","Pitch Y","Yaw Z")):
            row=ttk.Frame(p);row.pack(fill="x")
            for sign in (-1,1):ttk.Button(row,text=title+(" −5°" if sign<0 else " +5°"),command=lambda a=axis,s=sign:self.rotate(a,s)).pack(side="left",expand=True,fill="x")
        from .g1 import JOINTS
        row=ttk.Frame(p);row.pack(fill="x",pady=4)
        ttk.Label(p,text="Direct arm joint jog (works around IK limitations)").pack(anchor="w")
        ttk.Combobox(row,textvariable=self.arm_joint,values=JOINTS,state="readonly",width=17).pack(side="left")
        ttk.Button(row,text="−3°",command=lambda:self.arm_jog(-3)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="+3°",command=lambda:self.arm_jog(3)).pack(side="left",expand=True,fill="x")
        from .hands import FINGERS
        row=ttk.Frame(p);row.pack(fill="x",pady=4)
        ttk.Combobox(row,textvariable=self.finger_joint,values=FINGERS,state="readonly",width=12).pack(side="left")
        ttk.Button(row,text="−0.1 rad",command=lambda:self.finger(-.1)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="+0.1 rad",command=lambda:self.finger(.1)).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Return control (review before learning)",command=self.return_control).pack(fill="x",pady=5)
        ttk.Button(p,text="Finish demonstration / review",command=lambda:self.call("finish_demonstration")).pack(fill="x",pady=4)
        ttk.Button(p,text="Review pending demonstration",command=self.show_review).pack(fill="x")
        ttk.Label(p,text="4. Inspect final evidence",style="Section.TLabel").pack(anchor="w",pady=(6,0))
        ttk.Button(p,text="Open session report",command=self.open_report).pack(fill="x")
        ttk.Button(p,text="Play learned policy / compare",command=self.play).pack(fill="x",pady=4)
        ttk.Button(p,text="PRISM — Learn from my demonstrations",command=self.prism,style="Accent.TButton").pack(fill="x",pady=5)
        ttk.Label(p,text="Fixed-pelvis G1, articulated three-finger hands and privileged object geometry. Structured learned predictor, not a pretrained foundation WAM.",wraplength=440,style="Muted.TLabel").pack(anchor="w",pady=8)
    def open_workshop(self):subprocess.Popen([sys.executable,"-m","embodiedforge.workshop_ui"])
    def help(self):
        messagebox.showinfo("Quick start","Choose a task and Teach yourself. The robot practises with alternative controller profiles, records real transitions, trains a small world/action model and compares held-out performance. If it asks for help, Teach the difficult phase replays a fresh practice episode to that phase. Jog the selected hand or operate its gripper, then Return control. Human attempts pause for explicit review. Select completed phases or reject and redo. Rejected human data never enters either model. Autonomous failure transitions can still train dynamics. RGB-D opens real camera views. Inspect the report for measured outcomes.",parent=self.root)
    def arrange(self):
        self.rect,panel=layout(self.root.winfo_screenwidth(),self.root.winfo_screenheight());self.root.geometry("%dx%d+%d+%d"%panel)
        try:place_native_windows(self.rect)
        except Exception:pass
    def open_native(self):self.native.show();self.root.after(300,self.arrange)
    def show_camera(self):self.monitor.show();self.root.update_idletasks();self.camera()
    def camera(self):
        if self.monitor.window.winfo_viewable():
            with self.native.guard():
                if self.obs is not None:self.monitor.update(self.obs,manual=self.session.manual_target if self.session and self.session.stage=="human" else None)
    def start(self):
        if self.session is not None:
            messagebox.showinfo("Session","Use New session first.");return
        try:
            from .mentor import compile_task
            compile_task(self.instruction.get())
            stamp=datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.session=Mentor(self.env,Path("runs/mentor")/stamp,int(self.attempts.get()),int(self.steps.get()),int(self.epochs.get()),int(self.trials.get()),library=getattr(self.env,"library_path","runs/mentor-library") if self.reuse.get() else None)
            with self.native.guard():self.session.start(self.instruction.get(),self.height.get()/100)
            self.running=True;self.refresh()
        except Exception as exc:
            if self.session:self.session.close();self.session=None
            messagebox.showerror("Task",str(exc))
    def pause(self):self.running=False
    def resume(self):
        if self.session and self.session.stage not in ("help","complete","review"):
            self.running=self.session.stage!="human" or self.session.jog_steps>0
    def step(self):
        self.running=False
        if self.session:
            with self.native.guard():self.session.advance()
            self.refresh()
    def new(self):
        if self.session and self.session.stage=="review":
            self.show_review();return
        if self.session and self.session.stage=="learning":
            messagebox.showinfo("Learning","Wait for the current bounded training job to finish before starting a new session.");return
        if self.session:
            self.running=False;self.session.close();self.session=None
        self.last_summary=None;self._skill_cache=None;self.review_id=None;self.last_stage=None;self.status.set("Ready");self.detail.set("Choose a task.");self.count.set("");self.log.delete("1.0","end")
        for item in self.skills.get_children():self.skills.delete(item)
    def call(self,fn,*args):
        if self.session is None:return
        try:
            with self.native.guard():getattr(self.session,fn)(*args)
            self.running=self.session.stage!="human" or self.session.jog_steps>0;self.refresh()
        except Exception as e:messagebox.showerror("Control",str(e))
    def show_manual(self):
        if self.manual_window and self.manual_window.winfo_exists():
            self.manual_window.deiconify();self.manual_window.lift();return
        win=tk.Toplevel(self.root);self.manual_window=win;win.title("EmbodiedForge | Manual teaching")
        win.geometry("540x710");win.minsize(420,380)
        page=ScrollPage(win);page.pack(fill="both",expand=True,padx=8,pady=6);p=page.body
        ttk.Label(p,text="Manual teaching — simulation",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,textvariable=self.status,wraplength=470).pack(anchor="w")
        ttk.Label(p,textvariable=self.detail,wraplength=470).pack(anchor="w",pady=3)
        for mode,label in (("direct","Direct (default for human teaching)"),("assisted","Assisted (predictive contact veto)")):
            ttk.Radiobutton(p,text=label,value=mode,variable=self.manual_mode,command=self.change_mode).pack(anchor="w")
        row=ttk.Frame(p);row.pack(fill="x",pady=3)
        ttk.Button(row,text="Escape upward +2 cm",command=lambda:self.call("escape_up",0 if self.arm.get()=="left" else 1)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Stop / reset targets",command=lambda:self.call("stop_jog")).pack(side="left",expand=True,fill="x")
        row=ttk.Frame(p);row.pack(fill="x")
        for side in ("left","right"):ttk.Radiobutton(row,text=side.title(),variable=self.arm,value=side).pack(side="left",padx=4)
        ttk.Combobox(row,textvariable=self.jog_increment,values=(.2,.5,1.,2.,5.),state="readonly",width=6).pack(side="right")
        ttk.Label(row,text="cm").pack(side="right")
        for axis,title in enumerate(("X forward","Y lateral","Z up")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            for sign in (-1,1):ttk.Button(row,text=title+(" −" if sign<0 else " +"),command=lambda a=axis,s=sign:self.jog(a,s)).pack(side="left",expand=True,fill="x")
        for axis,title in enumerate(("Roll X","Pitch Y","Yaw Z")):
            row=ttk.Frame(p);row.pack(fill="x",pady=2)
            for sign in (-1,1):ttk.Button(row,text=title+(" −5°" if sign<0 else " +5°"),command=lambda a=axis,s=sign:self.rotate(a,s)).pack(side="left",expand=True,fill="x")
        row=ttk.Frame(p);row.pack(fill="x")
        ttk.Button(row,text="Open fingers",command=lambda:self.grip(False)).pack(side="left",expand=True,fill="x")
        ttk.Button(row,text="Close fingers",command=lambda:self.grip(True)).pack(side="left",expand=True,fill="x")
        from .g1 import JOINTS
        from .hands import FINGERS
        for var,values,fn,inc in ((self.arm_joint,JOINTS,self.arm_jog,3),(self.finger_joint,FINGERS,self.finger,.1)):
            row=ttk.Frame(p);row.pack(fill="x",pady=3)
            ttk.Combobox(row,textvariable=var,values=values,state="readonly",width=18).pack(side="left")
            for sign in (-1,1):ttk.Button(row,text=f"{sign*inc:+g}",command=lambda f=fn,v=sign*inc:f(v)).pack(side="left",expand=True,fill="x")
        ttk.Button(p,text="Extend teaching budget",command=lambda:self.call("extend_manual")).pack(fill="x",pady=3)
        ttk.Button(p,text="Return control to robot",command=self.return_control).pack(fill="x",pady=3)
        ttk.Button(p,text="Finish demonstration / review",command=lambda:self.call("finish_demonstration")).pack(fill="x",pady=3)
        win.protocol("WM_DELETE_WINDOW",win.withdraw)
    def take_human(self):self.call("take_human")
    def retry(self):self.call("retry")
    def change_mode(self):
        self.call("set_manual_mode",self.manual_mode.get())
        if self.session:self.manual_mode.set(self.session.manual_mode)
    def arm_jog(self,degrees):
        from .g1 import JOINTS
        self.call("joint_jog",0 if self.arm.get()=="left" else 1,JOINTS.index(self.arm_joint.get()),degrees)
    def jog(self,axis,sign):self.call("jog",0 if self.arm.get()=="left" else 1,axis,sign*self.jog_increment.get())
    def grip(self,enabled):self.call("grip",0 if self.arm.get()=="left" else 1,enabled)
    def rotate(self,axis,sign):self.call("rotate",0 if self.arm.get()=="left" else 1,axis,sign*5)
    def finger(self,delta):
        from .hands import FINGERS
        self.call("finger",0 if self.arm.get()=="left" else 1,FINGERS.index(self.finger_joint.get()),delta)
    def prism(self):
        path=str(self.session.out) if self.session else filedialog.askdirectory(title="Choose a recorded mentor session")
        if path:
            self.running=False
            subprocess.Popen([sys.executable,"-m","embodiedforge.prism_ui","--session",path])
    def play(self):
        from .mentor import compile_task
        try:task=self.session.task if self.session else compile_task(self.instruction.get())["task"]
        except Exception as exc:messagebox.showerror("Task",str(exc));return
        path=None
        if self.session:
            for p in [self.session.out/"qualified.pt",self.session.out/f"candidate-{self.session.cycle}.pt",self.session.out/"skills.pt"]:
                if p.is_file():path=str(p);break
        if path is None:path=filedialog.askopenfilename(filetypes=[("Checkpoint","*.pt")])
        if path:
            self.running=False
            subprocess.Popen([sys.executable,"-m","embodiedforge.skill_player","--task",task,"--checkpoint",path])
    def show_review(self):
        m=self.session
        if m is None or m.pending_review is None:
            messagebox.showinfo("Demonstration review","No pending demonstration.");return
        self.running=False
        if self.review_window and self.review_window.winfo_exists():
            self.review_window.lift();return
        row,_,_=m.pending_review
        win=tk.Toplevel(self.root);self.review_window=win;win.title("Review teaching demonstration")
        win.geometry("620x620");win.minsize(430,380)
        page=ScrollPage(win);page.pack(fill="both",expand=True,padx=12,pady=10);p=page.body
        ttk.Label(p,text="Choose what the robot learns",style="Title.TLabel").pack(anchor="w")
        ttk.Label(p,text=f"Attempt {row['data']} | {row['steps']} steps | {row['human_steps']} human steps",wraplength=500).pack(anchor="w")
        ttk.Label(p,text=("Whole task passed" if row["success"] else "Physical goal reached; not qualified for training" if row.get("physical_task_completed") else "Whole task incomplete")+" — "+row["reason"],wraplength=500).pack(anchor="w",pady=6)
        ttk.Label(p,text="Only verified completed phases can be selected. Unchecked or rejected data never enters either training head. View the final state in MuJoCo / RGB-D before deciding.",wraplength=500).pack(anchor="w")
        flags={}
        for skill in row["skills"]:
            v=tk.BooleanVar(value=skill["eligible"]);flags[skill["id"]]=v
            label=f"{skill['phase']} | {skill.get('human_steps',0)} human steps / {skill['steps']} total | "+("eligible" if skill["eligible"] else skill.get("exclusion_reason","incomplete"))
            ttk.Checkbutton(p,text=label,variable=v,state="normal" if skill["eligible"] else "disabled").pack(anchor="w",pady=4)
        def decide(decision,open_prism=False):
            try:
                ids=[i for i,v in flags.items() if v.get()]
                with self.native.guard():m.review_demo(decision,ids)
                win.destroy();self.review_window=None;self.running=True;self.refresh()
                if open_prism:self.prism()
            except Exception as exc:messagebox.showerror("Review",str(exc),parent=win)
        ttk.Button(p,text="Accept selected phases",command=lambda:decide("accept"),style="Accent.TButton").pack(fill="x",pady=6)
        ttk.Button(p,text="Accept and open PRISM learning",command=lambda:decide("accept",True)).pack(fill="x",pady=3)
        ttk.Button(p,text="Reject and redo same scene",command=lambda:decide("redo")).pack(fill="x",pady=4)
        ttk.Button(p,text="Discard and continue",command=lambda:decide("discard")).pack(fill="x",pady=4)
        ttk.Label(p,text="Closing this window keeps the attempt pending. No training begins until you decide.",wraplength=500).pack(anchor="w",pady=6)
        win.protocol("WM_DELETE_WINDOW",lambda:(win.destroy(),setattr(self,"review_window",None)))
    def return_control(self):self.call("resume_practice")
    def refresh(self):
        m=self.session
        if not m:return
        self.obs=m.obs;self.status.set(m.stage.upper()+" | "+self.env.phase.upper())
        self.manual_mode.set(m.manual_mode)
        self.count.set(f"Practice: {len(m.practice)} recorded | Full training demos: {m.accepted_full_count()} | Evaluation: {len(m.evaluation)} | step {self.env.step_count}")
        text=m.message
        if m.stage=="human":text+=f"\nManual mode: {m.manual_mode} | jog: {m.jog_steps} | teaching budget left: {max(0,m.manual_deadline-self.env.step_count)} | contact intervals: {m.manual_contacts}"
        if m.reused:text+="\nSkill memory: "+("loaded a previous qualified model" if "source" in m.reused else "not loaded: "+m.reused.get("error",""))
        if m.stage=="learning" and m.fit_progress:
            n,total,loss=m.fit_progress;text+=f"\nTraining epoch {n}/{total} | loss {loss:.5f}"
        if m.info and m.stage in ("practice","evaluate","human"):
            text+="\nAction: "+m.info.get("selected","—")
            for rec in m.info.get("scores",[])[:6]:text+=f"\n  {rec['name']}: {rec['predicted_error_m']*1000:.1f}mm predicted error"+(" / reject contact" if rec["contact"] else "")
        if m.stage=="help":
            d=m.help_request;text+="\nFailed phase: "+d["phase"]+" | "+d["reason"]
        if m.model:
            v=m.model.validation;text+=f"\nWorld prediction: {1000*v['tip_mae_m']:.2f} mm MAE vs {1000*v['persistence_tip_mae_m']:.2f} mm persistence"
        if m.stage=="complete":text+="\n"+str(m.verification["counts"])
        if m.obs is not None:text+="\nOpposing finger contact L/R: "+str(m.obs["secure_grasp"].tolist())+"\nThumb / middle / index force (N): "+str(m.obs["finger_force"].round(2).tolist())
        self.detail.set(text)
        rows=tuple((row["phase"],f"{row['successes']}/{row['attempts']}",f"{row['assisted_successes']}/{row['assisted_attempts']}",row["status"]+(" · model" if m.bank and m.bank.get(row["phase"]) else "")) for row in m.competency())
        if rows!=self._skill_cache:
            for item in self.skills.get_children():self.skills.delete(item)
            for values in rows:self.skills.insert("","end",values=values)
            self._skill_cache=rows
        key=(m.stage,m.message,len(m.practice),len(m.evaluation))
        if key!=self.last_summary:
            self.log.insert("end",m.stage.upper()+" — "+m.message+"\n");self.log.see("end");self.last_summary=key
        if time.monotonic()-self._last_camera_tick>=.1:
            self.camera();self._last_camera_tick=time.monotonic()
        if m.stage=="human" and self.last_stage!="human":self.root.after_idle(self.show_manual)
        self.last_stage=m.stage
        if m.stage=="review" and m.pending_review:
            self.running=False
            ident=m.pending_review[0]["data"]
            if self.review_id!=ident:
                self.review_id=ident;self.root.after_idle(self.show_review)
    def open_report(self):
        if self.session:
            from .mentor_report import write
            p=write(self.session.out);webbrowser.open(p.resolve().as_uri())
    def tick(self):
        if self.closed:return
        t=time.monotonic()
        try:
            if self.session and (self.running or self.session.stage=="learning"):
                with self.native.guard():self.session.advance()
                self.refresh()
                if self.session.stage in ("help","complete","review") or (self.session.stage=="human" and self.session.jog_steps==0):self.running=False
            self.native.draw()
        except Exception as e:
            self.running=False;self.detail.set(str(e))
        self.root.after(max(10,int(50-1000*(time.monotonic()-t))),self.tick)
    def close(self):
        self.closed=True;self.running=False
        if self.session:self.session.close()
        self.native.close();self.monitor.close();self.env.close();self.root.destroy()
def main():
    p=argparse.ArgumentParser();p.add_argument("--smoke",action="store_true");p.add_argument("--task",choices=list(TASKS));a=p.parse_args()
    enable_dpi();r=tk.Tk();app=Studio(r,a.smoke);errors=[]
    if a.task:app.instruction.set(TASKS[a.task])
    if a.smoke:
        def check():
            try:
                app.attempts.set("3");app.steps.set("3");app.epochs.set("1");app.trials.set("1")
                app.start();app.pause();app.step();assert app.session.env.step_count==1
                app.take_human();assert app.session.stage=="human"
                assert app.session.manual_mode=="direct"
                app.show_manual();r.update_idletasks();assert app.manual_window.winfo_exists()
                app.manual_mode.set("assisted");app.change_mode()
                old_predict=app.env.predict_candidate
                app.env.predict_candidate=lambda *args:dict(contact=True,score=1.,predicted_error_m=.1)
                old=app.env.step_count
                app.jog(0,1);app.pause();app.step()
                assert app.env.step_count==old and app.session.jog_steps==0
                assert app.session.stage=="human"
                app.call("escape_up",0);app.pause()
                assert app.session.manual_mode=="direct"
                q=app.env.data.qpos[app.env.qids].copy()
                for _ in range(4):app.step()
                assert app.env.step_count==old+4 and app.session.stage=="human"
                assert np.linalg.norm(app.env.data.qpos[app.env.qids][:7]-q[:7])>1e-5
                app.env.predict_candidate=old_predict
                app.call("stop_jog");app.arm_jog(3);app.pause();app.step()
                assert app.session.stage=="human"
                app.call("stop_jog")
                # Contact may be legitimate in direct mode; do not hide a failed return-to-autonomy.
                if not app.env.table_contact(app.env.data):
                    app.return_control();assert app.session.stage=="practice"
                else:
                    app.call("finish_demonstration");assert app.session.stage=="review"
                app.pause();app.show_camera();r.update_idletasks();app.camera()
                assert app.monitor.last is not None
                print("GUI: rejected assisted jog, direct escape, measured arm movement, manual joint control and camera passed",flush=True)
            except Exception as e:errors.append(e)
            finally:app.close()
        r.after(500,check)
    r.mainloop()
    if errors:raise errors[0]
if __name__=="__main__":main()
