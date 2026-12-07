# Simulation media

The images and GIF for the README are captured from the actual MuJoCo workshop. No AI-generated scene, object attachment or synthetic task success is used.

To reproduce the capture:

```bash
python -m pip install pillow
python -m embodiedforge.workshop_media --out docs/media
```

The script renders an overview, performs a measured walk to the right-hand station, captures the docked robot and executes a short physical clearance practice. The GIF uses actual navigation frames sampled at 0.4 simulated-second intervals and played at 4× speed. It does not show a successful grasp. `capture.json` records the outcome and sampling information.

The [media workflow](https://github.com/aaflakiyan/EmbodiedForge/actions/workflows/media.yml) renders and publishes the files only if the actual docking succeeds. It updates the README media block after the images exist. 
