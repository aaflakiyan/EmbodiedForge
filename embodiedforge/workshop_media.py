"""Real MuJoCo captures only: six task setups and walking/tray-attempt GIFs."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image,ImageDraw,ImageFont
from .workshop import Workshop,STATIONS
from .workshop_docked import DockedEnv

ORDER=("pick_left","pick_right","dual_pick","tray","button","drawer")
ROUTE=("pick_right","dual_pick","tray","button","drawer","pick_left")
LABELS=dict(zip(ORDER,("Left-hand pick","Right-hand pick","Dual pick","Bimanual tray","Button press","Drawer pull")))

def save_gif(frames,path,duration):
    if len(frames)<2:raise RuntimeError("Capture must contain actual motion frames")
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=duration,loop=0,optimize=True)

def montage(images,path):
    # Layout and text only; all six image areas are original renderer frames.
    width,height=640,360;gutter=8;label=46
    canvas=Image.new("RGB",(3*width+4*gutter,2*(height+label)+3*gutter),"#111b25")
    draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype("DejaVuSans.ttf",23)
    except OSError:font=ImageFont.load_default()
    for i,task in enumerate(ORDER):
        x=gutter+(i%3)*(width+gutter);y=gutter+(i//3)*(height+label+gutter)
        canvas.paste(images[task].resize((width,height),Image.Resampling.LANCZOS),(x,y))
        draw.text((x+14,y+height+9),LABELS[task],font=font,fill="#f2f5f8")
    canvas.save(path,optimize=True)

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    e=Workshop(supported=True);v=DockedEnv(e,render=False)
    e.model.vis.global_.offwidth=960;e.model.vis.global_.offheight=540
    renderer=mujoco.Renderer(e.model,height=540,width=960)
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    def frame():
        renderer.update_scene(e.data,camera=cam)
        return Image.fromarray(renderer.render().copy())
    def follow():
        cam.lookat[:]=e.data.qpos[:3];cam.lookat[2]=.65
        cam.distance=3.6;cam.azimuth=140;cam.elevation=-27
    def focus(task):
        cam.lookat[:]=e.data.qpos[:3]+.38*v.R[:,0]
        cam.lookat[2]=.95
        cam.distance=2.35;cam.azimuth=140 if STATIONS[task][0]>0 else -40;cam.elevation=-22
    def gif_frame():
        return frame().resize((640,360),Image.Resampling.LANCZOS)
    images={};reports=[];walking=[];walk_ticks=[];tray_frames=[];tray_steps=[]
    try:
        for task in ROUTE:
            start=e.ticks;start_distance=e.travelled
            e.select(task)
            if task=="pick_right":
                follow();walking.append(gif_frame());walk_ticks.append(0)
            for _ in range(14500):
                e.step()
                if task=="pick_right" and (e.ticks-start)%20==0:
                    follow();walking.append(gif_frame());walk_ticks.append(e.ticks-start)
                if e.stage=="docked" or e.fallen or e.stage=="idle":break
            if e.stage!="docked" or e.fallen or e.arrived!=task:
                raise RuntimeError("Actual navigation failed: "+task+" | "+e.status)
            if task=="pick_right":
                follow();walking.append(gif_frame());walk_ticks.append(e.ticks-start)
                save_gif(walking,out/"walk-to-station.gif",100)
                walk_report=dict(task=task,arrived=e.arrived,fallen=e.fallen,simulated_seconds=(e.ticks-start)*.02,
                    distance_m=e.travelled-start_distance,frame_sample_ticks=walk_ticks,playback_speed_approx=4)
            v.activate(task);o=v.reset_task(task,.8,2);focus(task)
            # Show actual docked setup and five original-controller intervals,
            # matching the supported-route regression rather than posing the robot.
            for _ in range(5):
                o,hit=v.step_task(v.pose_action(o))
                if hit or v.failure or v.done:break
            images[task]=frame()
            reports.append(dict(task=task,phase=v.phase,steps=v.step_count,success=bool(v.done),
                failure=v.failure,nav_seconds=(e.ticks-start)*.02,stationary_support=bool(e.data.eq_active[e.support_id])))
            if task=="tray":
                # Explicit same-dock experiment reset, not a navigation shortcut.
                # Record the full actual attempt, including failure if it happens.
                o=v.reset_task(task,.8,2);focus(task)
                tray_frames.append(gif_frame());tray_steps.append(0)
                for _ in range(300):
                    o,hit=v.step_task(v.pose_action(o))
                    if v.step_count%3==0 or hit or v.failure or v.done:
                        tray_frames.append(gif_frame());tray_steps.append(v.step_count)
                    if hit or v.failure or v.done:break
                if tray_steps[-1]!=v.step_count:
                    tray_frames.append(gif_frame());tray_steps.append(v.step_count)
                save_gif(tray_frames,out/"tray-attempt.gif",100)
                tray_report=dict(task=task,method="classical pose",seed=2,height_m=.8,
                    phase=v.phase,steps=v.step_count,success=bool(v.done),failure=v.failure or ("" if v.done else "step budget exhausted"),
                    dual_lift=bool(v.dual_lift),object_height_change_m=float(v.position("tray")[2]-v.start["tray"][2]),
                    stationary_support=bool(e.data.eq_active[e.support_id]),frame_sample_steps=tray_steps,
                    playback_speed_approx=1.5)
                print("Tray attempt:",json.dumps(tray_report),flush=True)
                # Restore the known docked episode start before leaving after the
                # separately labelled attempt. No object or robot pose is assigned for footage.
                o=v.reset_task(task,.8,2)
                for _ in range(5):
                    o,hit=v.step_task(v.pose_action(o))
                    if hit or v.failure or v.done:break
            print("Captured:",json.dumps(reports[-1]),flush=True)
        montage(images,out/"six-tasks.png")
        report=dict(source="actual MuJoCo renderer",montage=reports,walking=walk_report,tray=tray_report)
        (out/"capture.json").write_text(json.dumps(report,indent=2)+"\n")
        print("Actual media captured:",json.dumps(report),flush=True)
    finally:renderer.close();v.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="docs/media");a=p.parse_args();run(a.out)
