"""Fetch a pinned upstream model (including its original licence)."""
import pathlib
import subprocess

REV = "526cc497b73413ecd990200b926be9357c6e6b26"
ROOT = pathlib.Path(__file__).resolve().parents[1] / "vendor" / "mujoco_menagerie"

if __name__ == "__main__":
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    if not (ROOT / ".git").exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout",
                        "https://github.com/google-deepmind/mujoco_menagerie.git", str(ROOT)], check=True)
    subprocess.run(["git", "-C", str(ROOT), "sparse-checkout", "set", "unitree_g1"], check=True)
    subprocess.run(["git", "-C", str(ROOT), "checkout", "--detach", REV], check=True)
    assert (ROOT / "unitree_g1/g1.xml").is_file()
    assert (ROOT / "unitree_g1/g1_with_hands.xml").is_file()
    print("Unitree G1 assets:", ROOT, REV)
