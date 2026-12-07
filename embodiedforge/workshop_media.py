"""Capture genuine MuJoCo visuals from a measured supported docking rollout."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
from .workshop import Workshop
from .workshop_docked import DockedEnv

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    e=Workshop(supported=True);v=DockedEnv(e,render=False)
    e.model.vis.global_.offwidth=1280;e.model.vis.global_.offheight=720
    renderer=mujoco.Renderer(e.model,height=720,width=1280)
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:]=[0,0,.55];cam.distance=8.6;cam.azimuth=140;cam.elevation=-54
    def frame():
        renderer.update_scene(e.data,camera=cam)
        return Image.fromarray(renderer.render().copy())
    try:
        frame().save(out/"workshop-overview.png",optimize=True)
        e.select("pick_right");frames=[];sample_ticks=[]
        for _ in range(14500):
            e.step()
            if e.ticks%20==0:
                # Real simulated motion; follow the robot, not a prescribed path.
                cam.lookat[:]=e.data.qpos[:3];cam.lookat[2]=.65
                cam.distance=3.1;cam.azimuth=140;cam.elevation=-24
                frames.append(frame().resize((640,360),Image.Resampling.LANCZOS));sample_ticks.append(e.ticks)
            if e.stage=="docked" or e.fallen or e.stage=="idle":break
        if e.stage!="docked" or e.fallen or e.arrived!="pick_right":raise RuntimeError(e.status)
        v.activate("pick_right");o=v.reset_task("pick_right",.8,0)
        cam.lookat[:]=e.data.qpos[:3];cam.lookat[2]+=.12;cam.distance=2.05;cam.azimuth=-40;cam.elevation=-22
        frame().save(out/"docked-station.png",optimize=True)
        for _ in range(80):
            if v.phase!="clearance":break
            o,hit=v.step_task(v.pose_action(o))
            if hit or v.failure:break
        frame().save(out/"physical-practice.png",optimize=True)
        if len(frames)<2:raise RuntimeError("Not enough genuine navigation frames")
        # 20 locomotion intervals at 50 Hz = 0.4 s simulated per frame.
        # 100 ms GIF frame duration gives 4x playback speed.
        frames[0].save(out/"walk-to-station.gif",save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=True)
        report=dict(source="actual MuJoCo renderer",task=e.arrived,fallen=e.fallen,simulated_seconds=e.ticks*.02,
            distance_m=e.travelled,frame_sample_ticks=sample_ticks,gif_playback_speed=4,phase=v.phase,physical_task_complete=bool(v.done))
        (out/"capture.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report),flush=True)
    finally:renderer.close();v.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="docs/media");a=p.parse_args();run(a.out)
