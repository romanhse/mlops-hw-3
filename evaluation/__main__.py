import argparse
import json
import os
from nimbus import CONFIGURATIONS

from .runner import Journal, jsonl, run


def main():
    parser = argparse.ArgumentParser(description="NimbusDesk reproducible evaluation")
    commands=parser.add_subparsers(dest="command",required=True)
    for action in ("run","load","summary","review","gate","demo"):
        p=commands.add_parser(action)
        if action in ("run","load","demo"):
            p.add_argument("--base",default=os.environ.get("NIMBUS_AGENT_URL",os.getenv("NIMBUS_BASE_URL","http://127.0.0.1:8000")))
            p.add_argument("--config",default="baseline",choices=CONFIGURATIONS)
        if action in ("run","load","review","demo"):
            p.add_argument("--output",required=True)
        if action=="run":
            p.add_argument("--split",choices=["all","eval","dev","extra"],default="all")
            p.add_argument("--case",action="append")
            p.add_argument("--repeats",type=int,default=2)
            p.add_argument("--workers",type=int,default=2)
        if action=="load":
            p.add_argument("--concurrency",type=int,choices=[1,4,8],required=True)
        if action=="demo":
            p.add_argument("--stream-json",action="store_true",help="Печатать результаты шагов по мере выполнения")
        if action in ("summary","review","gate"):
            p.add_argument("raw",nargs="+")
        if action in ("summary","gate"):
            p.add_argument("--challenger", choices=CONFIGURATIONS[1:], default="candidate")
            p.add_argument("--load",nargs="*",default=[])
            p.add_argument("--junit")
    args=parser.parse_args()
    if args.command=="run":
        if args.workers<1 or args.repeats<1:
            parser.error("workers and repeats must be positive")
        run(args)
    elif args.command=="load":
        from .load import load
        load(args)
    elif args.command=="demo":
        from .demo import demo
        demo(args)
    else:
        from .summary import review_rows,summarize
        attempts=[r for p in args.raw for r in jsonl(p)]
        if args.command=="review":
            out=Journal(args.output)
            try:
                for r in review_rows(attempts):
                    out.write(r)
            finally:
                out.close()
        else:
            result=summarize(attempts,[r for p in args.load for r in jsonl(p)],args.junit,args.challenger)
            print(json.dumps(result,ensure_ascii=False,indent=2))
            if args.command=="gate" and not result["candidate_release"]:
                raise SystemExit(2)


if __name__=="__main__":
    main()
