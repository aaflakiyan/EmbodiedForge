# README simulation media

All visuals are either actual MuJoCo renderer frames or the original user-provided desktop screenshot. No generated illustration is used.

The requested display order is the complete desktop platform screenshot, a labelled 3×2 montage of all six actual docked task setups, then two side-by-side GIFs: physical walking and a bimanual tray attempt. The tray attempt is recorded until completion, failure or the step budget; unsuccessful manipulation is not disguised.

To reproduce:

```bash
python -m pip install pillow
python -m embodiedforge.workshop_media --out docs/media
python scripts/publish_workshop_media.py
```

The montage uses a measured continuous supported route across six stations, with five physical manipulation intervals per setup. The tray clip uses a separately reset same-dock episode (seed 2, 80 cm table, classical pose, 300-step budget), captured through real MuJoCo integration. Before leaving that station, the explicit practice reset restores the starting state. Navigation is not teleported. Walking is sampled every 20 policy intervals (about 4× playback); tray motion is sampled every three manipulation intervals (about 1.5× playback). `capture.json` records the actual outcomes.

Place the original desktop screenshot at `docs/media/platform-screenshot.webp` without editing it. Its expected SHA-256 is `bf2753764a7eac90db26b17e72c6561e433cd895c7855502aef4a1d4369f42c7`. The publishing script displays it first if present; otherwise it explicitly states that the screenshot is missing. The simulation media workflow publishes captures after successful docking. A separate lightweight screenshot workflow verifies the original SHA-256 and inserts the screenshot first without repeating the simulation.
