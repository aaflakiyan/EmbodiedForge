"""Headless task-to-learning entry point; stops on targeted human request."""
import argparse,time,json
from .mentor import Mentor,MentorEnv,TASKS
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",required=True);p.add_argument("--out",required=True)
    p.add_argument("--attempts",type=int,default=5);p.add_argument("--steps",type=int,default=300)
    p.add_argument("--epochs",type=int,default=12);p.add_argument("--trials",type=int,default=2)
    p.add_argument("--height",type=float,default=.8);p.add_argument("--library");a=p.parse_args()
    env=MentorEnv();m=Mentor(env,a.out,a.attempts,a.steps,a.epochs,a.trials,a.library)
    try:
        m.start(a.task,a.height);last=None
        while m.stage not in ("help","complete"):
            m.advance()
            key=(m.stage,m.message,len(m.practice),len(m.evaluation))
            if key!=last:
                print(json.dumps(dict(stage=m.stage,message=m.message,practice=len(m.practice),evaluation=len(m.evaluation))),flush=True);last=key
            if m.stage=="learning":time.sleep(.05)
        print(json.dumps(dict(stage=m.stage,message=m.message,verification=getattr(m,"verification",None),
            model_validation=m.model.validation if m.model else None,
            practice_successes=sum(r["success"] for r in m.practice),
            practice=len(m.practice),evaluation=len(m.evaluation))),flush=True)
    finally:m.close();env.close()
if __name__=="__main__":main()
