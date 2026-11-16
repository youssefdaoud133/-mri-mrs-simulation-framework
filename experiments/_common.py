import argparse
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402


def setup(name, description=""):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="reduced iterations / sizes for a fast smoke run")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=os.path.join(ROOT, "results"))
    args = p.parse_args()
    args.outdir = os.path.join(args.out, name)
    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(0)
    print(f"=== {name} (device={args.device}, quick={args.quick}) ===", flush=True)
    args.t0 = time.time()
    return args


def path(args, fname):
    return os.path.join(args.outdir, fname)


def done(args):
    print(f"=== finished in {time.time() - args.t0:.1f} s ===", flush=True)
