"""Run the test suite and every experiment. Figures and metrics go to results/.

    python run_all.py            # full quality (~15 min on a laptop GPU)
    python run_all.py --quick    # smoke run (~3 min)
    python run_all.py --only 03 07
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--only", nargs="*", help="experiment number prefixes, e.g. 01 05")
    p.add_argument("--skip-tests", action="store_true")
    a = p.parse_args()

    status = []
    if not a.skip_tests:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "run_tests.py")])
        status.append(("tests", r.returncode, time.time() - t0))
    for script in sorted(glob.glob(os.path.join(ROOT, "experiments", "[0-9][0-9]_*.py"))):
        name = os.path.basename(script)
        if a.only and not any(name.startswith(o) for o in a.only):
            continue
        cmd = [sys.executable, script] + (["--quick"] if a.quick else []) + (["--device", a.device] if a.device else [])
        print(f"\n{'=' * 78}\n{name}\n{'=' * 78}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=os.path.join(ROOT, "experiments"))
        status.append((name, r.returncode, time.time() - t0))

    print("\nSummary")
    for name, rc, dt in status:
        print(f"  {'OK  ' if rc == 0 else 'FAIL'} {name:40s} {dt:7.1f} s")
    sys.exit(0 if all(rc == 0 for _, rc, _ in status) else 1)


if __name__ == "__main__":
    main()
