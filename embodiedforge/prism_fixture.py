"""Generate a real, approved clearance example for CI, not a grasp success claim."""
import argparse
from pathlib import Path
from .mentor import Mentor,MentorEnv

def make(out):
    env=MentorEnv();m=Mentor(env,out,3,100,1,1)
    try:
        m.start("move the orange block to the green goal")
        m.take_human();m.grip(0,False);m.advance();m.stop_jog();m.resume_practice()
        for _ in range(80):
            m.advance()
            if env.phase!="clearance":break
        assert env.phase=="approach" and not env.failure
        m.take_human();m.finish_demonstration()
        ids=[r["id"] for r in m.pending_review[0]["skills"] if r["eligible"] and r["phase"]=="clearance"]
        assert ids
        m.review_demo("accept",ids)
        print("Approved real clearance recording:",out)
    finally:m.close();env.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();make(Path(a.out))
