"""
SwarmScout experiments: run every configuration over several random seeds with
sim/run_swarm.py --headless, then aggregate the results into tables and plots for the report.

  python experiments\\run_experiments.py --list                  # show the configurations
  python experiments\\run_experiments.py --quick                 # 3 seeds each (~2-3 h)
  python experiments\\run_experiments.py                         # 8 seeds each (overnight)
  python experiments\\run_experiments.py --only full no_plate     # just some configurations
  python experiments\\run_experiments.py --aggregate             # rebuild tables/plots only

* Resumable: a run whose summary.json exists is skipped, so re-running continues where it stopped.
* If a run crashes or hangs, CARLA is restarted automatically and the run is retried once.
* CARLA must be on Town10HD; start it first (or let the script start it with --carla).

Modules: configs.py (what to run), carla_ctl.py (CARLA up / restart), stats.py (Wilson CI,
Fisher test), aggregate.py (tables + plots). Add a configuration by adding one line to configs.py.

Outputs: runs/experiments/<config>/seed_<n>/summary.json
         results/runs.csv, results/summary.csv, results/summary.md, results/*.png
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.aggregate import aggregate  # noqa: E402
from experiments.carla_ctl import carla_up, restart_carla  # noqa: E402
from experiments.configs import CONFIGS, ORDER  # noqa: E402

RUN_DURATION = "380"         # s of simulated time per run (> the 360 s deadline, so every run gets a verdict)


def run_one(cfg, seed, args):
    out = ROOT / "runs" / "experiments" / cfg / f"seed_{seed}"
    if (out / "summary.json").exists():
        if json.loads((out / "summary.json").read_text()).get("outcome"):
            return "skip"
        (out / "summary.json").unlink()                 # no verdict (stopped early): run it again
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / args.runner), "--headless", "--seed", str(seed), "--out", str(out),
           "--duration", RUN_DURATION] \
        + CONFIGS[cfg][1] + args.extra
    if args.multiprocess:
        cmd.append("--multiprocess")
    for attempt in (1, 2):
        t0 = time.time()
        try:
            with open(out / "stdout.log", "w") as log:
                p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout, cwd=str(ROOT))
            ok = p.returncode == 0 and (out / "summary.json").exists()
        except subprocess.TimeoutExpired:
            ok = False
        if ok:
            s = json.loads((out / "summary.json").read_text())
            print(f"   {cfg:13s} seed {seed:2d}: {s.get('outcome')} @ {s.get('outcome_t')}s  lock {s.get('t_lock')}  "
                  f"shot {s.get('drones_shot')}  ({time.time() - t0:.0f}s wall)", flush=True)
            return "ok"
        print(f"   {cfg:13s} seed {seed:2d}: run failed (attempt {attempt}) - see {out / 'stdout.log'}", flush=True)
        if args.runner != "sim/run_swarm.py":
            continue                                   # test runner: just retry
        if args.carla and not args.no_restart:
            restart_carla(args.carla)
        elif not carla_up():
            print("   CARLA is not responding. Start it and re-run (finished runs are kept).", flush=True)
            sys.exit(1)
    return "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=100)
    ap.add_argument("--quick", action="store_true", help="3 seeds per configuration")
    ap.add_argument("--only", nargs="+", choices=ORDER)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--aggregate", action="store_true", help="only rebuild tables and plots")
    ap.add_argument("--carla", default=r"C:\carla\WindowsNoEditor\CarlaUE4.exe", help="CARLA exe for auto-restart")
    ap.add_argument("--no-restart", action="store_true")
    ap.add_argument("--timeout", type=float, default=1800, help="wall seconds before a run is considered hung")
    ap.add_argument("--multiprocess", action="store_true", help="run drones as separate processes")
    ap.add_argument("--runner", default="sim/run_swarm.py")
    ap.add_argument("extra", nargs="*", help="extra args passed to every run (after --)")
    args = ap.parse_args()
    configs = args.only or ORDER

    if args.list:
        for k in ORDER:
            print(f"{k:13s} {CONFIGS[k][0]:62s} {' '.join(CONFIGS[k][1])}")
        return
    if not args.aggregate:
        seeds = list(range(args.first_seed, args.first_seed + (3 if args.quick else args.seeds)))
        if args.runner == "sim/run_swarm.py" and not carla_up():
            if args.carla and Path(args.carla).exists() and not args.no_restart:
                restart_carla(args.carla)
            else:
                sys.exit("CARLA is not running. Start it first.")
        total = len(configs) * len(seeds)
        print(f"{len(configs)} configurations x {len(seeds)} seeds = {total} runs\n", flush=True)
        t0, done = time.time(), 0
        for seed in seeds:                       # seed-major order: every config gets results early
            for cfg in configs:
                st = run_one(cfg, seed, args)
                done += 1
                if st != "skip":
                    el = time.time() - t0
                    print(f"   progress {done}/{total}  elapsed {el / 60:.0f} min", flush=True)
    aggregate(configs)


if __name__ == "__main__":
    main()
