"""Fetch the pinned upstream Unitree RL Lab locomotion checkpoint."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
REV="4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
BASE=f"https://raw.githubusercontent.com/unitreerobotics/unitree_rl_lab/{REV}/"
ROOT=Path(__file__).resolve().parents[1]/"vendor"/"g1-walk"
FILES={
 "policy.onnx":("deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx","c50bb5f6b11d7f464ff6799a78987a12ce68fb97"),
 "deploy.yaml":("deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml","54ebf64ef59121d7507a75c7dc4dce97313285cd"),
 "LICENCE":("LICENCE","7b72d429a403d760f5ca0e260ea324dbb35854c9"),
}
def git_hash(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,(path,sha) in FILES.items():
        out=ROOT/name
        if out.is_file() and git_hash(out.read_bytes())==sha:continue
        with urlopen(BASE+path,timeout=60) as response:data=response.read()
        if git_hash(data)!=sha:raise RuntimeError("Upstream blob checksum mismatch: "+name)
        out.write_bytes(data)
    print("Verified upstream Unitree RL Lab policy assets:",ROOT,REV)
if __name__=="__main__":main()
