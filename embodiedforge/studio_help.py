"""Contextual Studio help; right-click or focus and press F1 for instructions."""
import tkinter as tk
from tkinter import ttk,messagebox

HELP={
"Run":"Start or resume the selected controller. Load a task first. Learned methods need a matching checkpoint.",
"Pause":"Stop advancing physics. The scene and cameras remain available.",
"Step":"Execute exactly one control interval, then pause.",
"Reset":"Restart the selected task at the requested height and seed. This discards current progress.",
"Load / reset":"Load the selected task from its initial state. Use Switch LIVE to preserve arm position and clock.",
"Switch LIVE":"Replace the task without resetting arm positions or simulation time. Existing block remains in the scene.",
"Move table (2 mm per step)":"Request a new table height. Press Run if paused. The table moves incrementally, subject to an intersection check.",
"Apply target offsets":"Apply X/Y/Z offsets to the current reaching targets. The original plan is not rewritten.",
"Move push goal":"Move the physical object's goal. The robot re-approaches the existing object.",
"Load weights":"Load a composable-v3 checkpoint produced by this Studio. Earlier protocols are incompatible.",
"Train + compare":"Collect expert demonstrations, train selected learners, then evaluate the chosen task-controller matrix. Read the stage and loss display.",
"Evaluate only":"Compare selected controllers without training. Load any required learned weights first; unavailable methods are reported and omitted.",
"Stop":"Terminate the current training/evaluation worker. Partial results remain on disk.",
"RGB-D":"Open camera feedback. Select overhead, torso, left wrist, right wrist or front camera; toggle guidance arrows.",
"MuJoCo":"Open the native simulation viewer if it was closed.",
"Arrange":"Place the dashboard and viewer side by side where supported. You may also move or maximise them yourself.",
"Top":"Select the fixed overhead viewpoint in MuJoCo.",
"3D":"Restore the orbitable perspective viewpoint.",
"Add reach":"Append a stage with separate left/right XYZ targets. Z is relative to the table surface.",
"Add push":"Append a physical push stage. Consecutive pushes reuse the block.",
"Copy selected preset":"Copy the selected task into the editable JSON area.",
"Validate and select":"Check task coordinates and stage definitions, then select your custom task. Load or switch it in Live.",
"Save JSON":"Save the task definition for reproducible experiments.",
"Open JSON":"Open an existing task definition. Validate and select before execution.",
"Apply custom controller":"Validate selected sources, combination strategy and horizon. Missing models pause the robot.",
"Open visual report":"Open measured experiment results in a browser after an evaluation.",
"Open saved summary":"Load a previously saved compatible summary.json.",
"Explore / recover":"Try bounded alternative approaches without resetting the task. Actual contact or lost vision requires operator attention.",
"Start recording":"Begin recording manual task observations and executed joint commands. Start from a reset scene.",
"Save recording":"Save a demonstration NPZ, with task, seed and completion metadata. Recording is not automatically used for training.",
"Take manual control":"Pause autonomous execution and initialise Cartesian hand targets from measured proprioception.",
"Return to autonomy":"Stop manual jogging and leave the current task ready to resume using the selected controller.",
"Quick start":"Show a short guided workflow through the main features."
}
GUIDE="""1. LIVE: select Bimanual reach and Pose-aware classical; Load / reset, then Run.
2. CAMERAS: click RGB-D; choose overhead (policy sensor), torso or either wrist. Toggle AR guidance.
3. DISTURB: set table height, click Move table and Run if paused. Change task with Switch LIVE.
4. TELEOP: select arm and use X/Y/Z jog buttons (or W/S, A/D, R/F while the Teleop tab has focus). Each jog uses bounded Cartesian feedback.
5. RECOVERY: choose Explore / recover after a stall. It tries alternate approaches; collision or lost vision is not silently overridden.
6. LEARNING: choose training tasks, ACT/BC/diffusion and evaluation methods in Train / test. Train + compare. During optimisation the loss updates, not robot motion.
7. EVIDENCE: inspect actual success counts and failures; open the visual report. Right-click controls for help."""
def bind_help(root):
    def walk(w):
        try:
            label=str(w.cget("text"))
            if label:
                detail=HELP.get(label)
                if detail is None and isinstance(w,ttk.Button):
                    detail="Use this control in the current tab. See Quick start for the overall workflow."
                if detail is None and isinstance(w,ttk.Radiobutton):
                    detail="Select this option. Live tasks require Load / reset or Switch LIVE; controller selections apply immediately."
                if detail is None and isinstance(w,ttk.Checkbutton):
                    detail="Toggle this option for the current experiment. Review the surrounding section before running."
                if detail:
                    w.bind("<Button-3>",lambda e,t=label,d=detail:messagebox.showinfo(t,d,parent=root),add="+")
                    w.bind("<F1>",lambda e,t=label,d=detail:(messagebox.showinfo(t,d,parent=root),"break")[1],add="+")
        except tk.TclError:pass
        for child in w.winfo_children():walk(child)
    walk(root)
