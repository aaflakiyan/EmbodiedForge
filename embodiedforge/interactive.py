"""Persistent desktop viewer; no training or benchmarking on launch."""
import argparse
from pathlib import Path
from queue import Empty, SimpleQueue
import time
import numpy as np
import mujoco
from mujoco import viewer
from .g1 import G1Env, RATE
from .policies import ACT, classical, hybrid

HELP = """
EmbodiedForge | Unitree G1 interactive experiment
1 = Classical     2 = ACT     3 = Hybrid
[ / ] = Lower / raise tabletop by 5 cm (pauses)
P = Pause / resume    R = Reset at current height
V = Toggle overhead camera / overview
Close the window to exit. Controls work when the MuJoCo window has focus.
A table contact or success pauses the robot, but NEVER closes the window.
ACT and Hybrid require a trained checkpoint. No training is done here.
"""

def change_height(height, direction):
    return round(float(np.clip(height + direction * .05, .60, 1.02)), 2)

def launch(env, height=.80, seed=10000, method="classical", learned=None):
    if method != "classical" and learned is None:
        raise ValueError("ACT and hybrid require a trained checkpoint")
    obs = env.reset(height, seed)
    commands = SimpleQueue()
    def on_key(key):
        commands.put(key)
    paused = False
    stable = 0
    status = "running"
    camera_overhead = False
    last_report = -float("inf")
    choice = "-"
    print(HELP, flush=True)
    with viewer.launch_passive(env.model, env.data, key_callback=on_key) as window:
        with window.lock():
            window.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            window.cam.lookat[:] = [.30, 0, .82]
            window.cam.distance = 2.3
            window.cam.azimuth = 135
            window.cam.elevation = -18
        while window.is_running():
            begin = time.monotonic()
            with window.lock():
                while True:
                    try:
                        key = commands.get_nowait()
                    except Empty:
                        break
                    if key in (ord("1"), ord("2"), ord("3")):
                        requested = ("classical", "act", "hybrid")[key-ord("1")]
                        if requested != "classical" and learned is None:
                            print("No trained ACT checkpoint. Run benchmark separately.", flush=True)
                            continue
                        method = requested
                        # Matched initial condition for manual comparison.
                        obs = env.reset(height, seed)
                        stable, paused, status, choice = 0, False, "running", "-"
                        print("Controller:", method, flush=True)
                    elif key in (ord("["), ord("]")):
                        height = change_height(height, -1 if key == ord("[") else 1)
                        env.set_height(height)
                        obs = env.observe()
                        stable, paused, status = 0, True, "height changed; P resumes, R resets"
                        print(f"Table height: {height:.2f} m | {status}", flush=True)
                    elif key == ord("R"):
                        obs = env.reset(height, seed)
                        stable, paused, status, choice = 0, False, "running", "-"
                    elif key == ord("P"):
                        if paused and env.contact():
                            print("Table contact: reset or change height before resuming.", flush=True)
                        else:
                            paused = not paused
                            stable = 0
                            status = "paused" if paused else "running"
                    elif key == ord("V"):
                        camera_overhead = not camera_overhead
                        window.cam.type = (mujoco.mjtCamera.mjCAMERA_FIXED if camera_overhead
                                           else mujoco.mjtCamera.mjCAMERA_FREE)
                        if camera_overhead:
                            window.cam.fixedcamid = env.camera
                if not paused:
                    if env.contact():
                        paused, status = True, "table contact; reset or change height"
                    else:
                        if method == "classical":
                            action, choice = classical(env, obs), "classical"
                        elif method == "act":
                            action, choice = learned.action(obs), "act"
                        else:
                            action, choice = hybrid(env, obs, learned)
                        obs, touched = env.step(action)
                        error = env.truth_error()
                        stable = stable + 1 if np.max(error) < .045 else 0
                        if touched:
                            paused, status = True, "table contact; reset or change height"
                        elif stable >= 3:
                            paused, status = True, "target reached; change height or reset"
                if begin-last_report >= 1:
                    errors = env.truth_error()
                    print(f"{method} | {height:.2f} m | {status} | vision={obs['valid']} | "
                          f"left/right error={errors.round(3)} m | choice={choice}", flush=True)
                    print("  q(rad):", obs["q"].round(2), " dq(rad/s):", obs["dq"].round(2), flush=True)
                    last_report = begin
            window.sync()
            time.sleep(max(0, 1/RATE - (time.monotonic()-begin)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--height", type=float, default=.80)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--method", choices=("classical","act","hybrid"), default="classical")
    p.add_argument("--checkpoint", type=Path, default=Path("runs/g1/act.pt"))
    args = p.parse_args()
    if not .60 <= args.height <= 1.02:
        p.error("height must be between .60 and 1.02 m")
    model = None
    if args.checkpoint.is_file():
        import torch
        torch.set_num_threads(2)
        model = ACT()
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
        model.eval()
        print("Loaded ACT checkpoint:", args.checkpoint, flush=True)
    elif args.method != "classical":
        p.error(f"Missing trained checkpoint: {args.checkpoint}. Run benchmark or choose classical.")
    env = G1Env()
    try:
        launch(env, args.height, args.seed, args.method, model)
    finally:
        env.close()

if __name__ == "__main__":
    main()
