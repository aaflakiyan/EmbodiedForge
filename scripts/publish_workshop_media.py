"""Publish only verified existing media, preserving the original uploaded screenshot."""
from pathlib import Path
import json,hashlib

def main():
    p=Path("README.md");s=p.read_text(encoding="utf-8");folder=Path("docs/media")
    required=("six-tasks.png","walk-to-station.gif","tray-attempt.gif","capture.json")
    if not all((folder/n).is_file() for n in required):raise RuntimeError("Missing actual simulation captures")
    r=json.loads((folder/"capture.json").read_text())
    if r["walking"]["fallen"] or r["walking"]["arrived"]!="pick_right" or len(r["montage"])!=6:raise RuntimeError("Incomplete capture")
    tray=r["tray"];outcome="Task completed" if tray["success"] else "Approach and engagement attempt; completion not verified"
    screenshot=folder/"platform-screenshot.webp"
    if screenshot.exists() and hashlib.sha256(screenshot.read_bytes()).hexdigest()!="bf2753764a7eac90db26b17e72c6561e433cd895c7855502aef4a1d4369f42c7":raise RuntimeError("Original screenshot checksum mismatch")
    hero='<p align="center"><img src="docs/media/platform-screenshot.webp" alt="Original EmbodiedForge desktop screenshot: simulator and Teacher interface" width="100%"></p>\n<p align="center"><em>Original desktop screenshot of the full platform.</em></p>' if (folder/"platform-screenshot.webp").is_file() else ''
    block=f"""
{hero}

<p align="center">
  <img src="docs/media/six-tasks.png" alt="Six actual MuJoCo task setups: left pick, right pick, dual pick, tray, button and drawer" width="100%">
</p>
<p align="center"><em>Six manipulation workstations in the same MuJoCo environment.</em></p>

<table>
<tr><th>Physical walking and docking</th><th>Bimanual tray attempt</th></tr>
<tr><td width="50%"><img src="docs/media/walk-to-station.gif" alt="Actual physical navigation"></td><td width="50%"><img src="docs/media/tray-attempt.gif" alt="Actual tray manipulation attempt"></td></tr>
<tr><td>Measured station arrival · approximately 4× playback</td><td>{outcome} · supported stance · approximately 1.5× playback</td></tr>
</table>

[Capture provenance](docs/media/capture.json) · [Reproduce the simulation visuals](docs/media/README.md)
"""
    a="<!-- MEDIA:BEGIN -->";b="<!-- MEDIA:END -->"
    i=s.index(a)+len(a);j=s.index(b,i)
    p.write_text(s[:i]+"\n"+block.strip()+"\n"+s[j:],encoding="utf-8")
if __name__=="__main__":main()
