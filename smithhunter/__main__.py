"""Command line.

  python -m smithhunter run JOB_DIR [--param value ...]   run the pipeline on a prepared job folder
  python -m smithhunter run-job JOB_DIR                    used by the interface (status, e-mail, zip)
  python -m smithhunter run-stage JOB_DIR                  stages run again from the page (rerun.json)
  python -m smithhunter tools                              external programs found
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path


def main(argv=None):
    from .pipeline import Params
    ap = argparse.ArgumentParser(prog="smithhunter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("job_dir")
    for f in fields(Params):
        v = getattr(Params(), f.name)
        conv = ((lambda x: x.lower() in ("1", "true", "yes")) if isinstance(v, bool) else
                (lambda x: [t for t in x.split(",") if t]) if isinstance(v, list) else type(v))
        pr.add_argument(f"--{f.name.replace('_', '-')}", type=conv,
                        help="comma-separated" if isinstance(v, list) else None)
    pj = sub.add_parser("run-job")
    pj.add_argument("job_dir")
    ps = sub.add_parser("run-stage")
    ps.add_argument("job_dir")
    sub.add_parser("tools")
    a = ap.parse_args(argv)
    if a.cmd == "tools":
        from .config import detect_tools
        for t in detect_tools():
            print(f"{t.name:14} {t.path or '-- not found --'}")
    elif a.cmd == "run-job":
        from .jobs import run_job
        run_job(a.job_dir)
    elif a.cmd == "run-stage":
        from .jobs import run_stage_job
        run_stage_job(a.job_dir)
    else:
        from .pipeline import run
        p = Params(**{f.name: getattr(a, f.name) for f in fields(Params) if getattr(a, f.name) is not None})
        s = run(Path(a.job_dir), p, progress=lambda f, m: print(f"[{f:4.0%}] {m}", flush=True))
        print(json.dumps({k: v for k, v in s.items() if k not in ("figures", "params")}, indent=1, default=str))


if __name__ == "__main__":
    main()
