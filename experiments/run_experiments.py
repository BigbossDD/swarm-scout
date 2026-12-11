"""
Phase 6 - SwarmScout experiments.

Runs every configuration over several random seeds with sim/run_swarm.py --headless,
then aggregates the results into tables and plots for the report.

  python experiments\\run_experiments.py --list                  # show the configurations
  python experiments\\run_experiments.py --quick                 # 3 seeds each (~2-3 h)
  python experiments\\run_experiments.py                         # 8 seeds each (overnight)
  python experiments\\run_experiments.py --only full no_plate     # just some configurations
  python experiments\\run_experiments.py --aggregate             # rebuild tables/plots only

* Resumable: a run whose summary.json exists is skipped, so re-running continues where it stopped.
* If a run crashes or hangs, CARLA is restarted automatically and the run is retried once.
* CARLA must be on Town10HD; start it first (or let the script start it with --carla).

Outputs: runs/experiments/<config>/seed_<n>/summary.json
         results/runs.csv, results/summary.csv, results/summary.md, results/*.png
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name: (description, extra args). Everything else = the default realistic mission
# (plates, 3 twins, evasive suspect, GPS noise, 10 % packet loss, dropouts, shoot-down risk,
#  weather change, 6 min deadline, 60 s handover).
CONFIGS = {
    "full":         ("Full system, realistic conditions (4 drones, plates)", []),
    "no_plate":     ("Appearance-only verification (no plate check)", ["--no-plate"]),
    "drones_2":     ("2 drones", ["--drones", "2"]),
    "drones_1":     ("1 drone", ["--drones", "1"]),
    "ideal":        ("Ideal conditions (no noise, loss, dropouts, threats, weather)", ["--ideal"]),
    "radio_150":    ("Short radio range 150 m (relays + gossip)", ["--radio-range", "150"]),
    "no_intercept": ("No junction interception", ["--no-intercept"]),
    "kill_tracker": ("Tracker destroyed 20 s after lock", ["--kill", "tracker+20"]),
}
ORDER = list(CONFIGS)


# ----------------------------------------------------------------------------- CARLA control
def carla_up(timeout=10):
    try:
        import carla
        c = carla.Client("localhost", 2000)
        c.set_timeout(timeout)
        return c.get_world().get_map().name
    except Exception:
        return None


def restart_carla(exe, wait=70):
    print(f"   [carla] restarting ({exe}) ...", flush=True)
    for name in ("CarlaUE4-Win64-Shipping.exe", "CarlaUE4.exe"):
        subprocess.run(["taskkill", "/F", "/IM", name], capture_output=True)
    time.sleep(5)
    subprocess.Popen([exe, "-RenderOffScreen", "-quality-level=Low"], cwd=str(Path(exe).parent))
    t0 = time.time()
    while time.time() - t0 < wait + 60:
        time.sleep(10)
        name = carla_up()
        if name:
            print(f"   [carla] up: {name} ({time.time() - t0:.0f}s)", flush=True)
            time.sleep(5)
            return True
    print("   [carla] did not come back", flush=True)
    return False


# ----------------------------------------------------------------------------- running
def run_one(cfg, seed, args):
    out = ROOT / "runs" / "experiments" / cfg / f"seed_{seed}"
    if (out / "summary.json").exists():
        if json.loads((out / "summary.json").read_text()).get("outcome"):
            return "skip"
        (out / "summary.json").unlink()                 # no verdict (stopped early): run it again
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / args.runner), "--headless", "--seed", str(seed), "--out", str(out),
           "--duration", "380"] \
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


# ----------------------------------------------------------------------------- aggregation
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def aggregate(configs):
    import pandas as pd
    rows = []
    for cfg in configs:
        for f in sorted((ROOT / "runs" / "experiments" / cfg).glob("seed_*/summary.json")):
            s = json.loads(f.read_text())
            st = s.get("agent_stats", {})
            re = s.get("reacquire_s") or []
            rows.append({
                "config": cfg, "seed": s.get("seed"), "success": s.get("outcome") == "SUCCESS",
                "outcome": s.get("outcome"), "outcome_t": s.get("outcome_t"),
                "fail_reason": None if s.get("outcome") == "SUCCESS" else
                ("escaped" if s.get("outcome_t") and s.get("outcome_t") < s.get("deadline", 360) - 1 else "deadline"),
                "t_lock": s.get("t_lock"), "lock_correct": s.get("lock_correct"),
                "ground_delay": (s["ground_aware_t"] - s["t_lock"]) if s.get("ground_aware_t") and s.get("t_lock") else None,
                "track_on_target": s.get("track_on_target"), "candidates": s.get("candidates"),
                "plate_rejects": s.get("plate_rejects"), "losses": s.get("losses"),
                "reacquire_med": sorted(re)[len(re) // 2] if re else None, "drones_shot": s.get("drones_shot"),
                "swaps_caught": st.get("swaps_caught", 0), "evasions": s.get("evasions"),
                "relayed": s.get("relayed_msgs"), "perception_ms": s.get("perception_ms_mean"),
            })
    if not rows:
        print("no finished runs yet"); return
    df = pd.DataFrame(rows)
    aborted = df[df.outcome == "ABORTED"]
    if len(aborted):
        print(f"{len(aborted)} run(s) aborted by the simulator (target vehicle removed) - excluded from statistics")
    df_all, df = df, df[df.outcome != "ABORTED"]
    res = ROOT / "results"
    res.mkdir(exist_ok=True)
    df_all.to_csv(res / "runs.csv", index=False)

    summ = []
    for cfg in [c for c in ORDER if c in set(df.config)]:
        d = df[df.config == cfg]
        n, k = len(d), int(d.success.sum())
        lo, hi = wilson(k, n)
        med = lambda col: d[col].dropna().median() if d[col].notna().any() else None
        summ.append({
            "config": cfg, "description": CONFIGS[cfg][0], "runs": n, "success": k,
            "success_rate": k / n, "ci95_low": lo, "ci95_high": hi,
            "median_success_time_s": d[d.success].outcome_t.median() if k else None,
            "median_lock_s": med("t_lock"),
            "correct_first_lock": f"{int(d.lock_correct.fillna(False).sum())}/{int(d.t_lock.notna().sum())}",
            "mean_on_target": d.track_on_target.dropna().mean() if d.track_on_target.notna().any() else None,
            "median_reacquire_s": med("reacquire_med"), "drones_shot_per_run": d.drones_shot.mean(),
            "plate_rejects_per_run": d.plate_rejects.mean(), "escapes": int((d.fail_reason == "escaped").sum()),
            "median_ground_delay_s": med("ground_delay"),
            "aborted": int((df_all[df_all.config == cfg].outcome == "ABORTED").sum()),
        })
    S = pd.DataFrame(summ)
    S.to_csv(res / "summary.csv", index=False)

    def fmt(v, p=1):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "-"
        return f"{v:.{p}f}" if isinstance(v, float) else str(v)
    lines = ["| Configuration | Valid runs | Mission success (95% CI) | Median time to success (s) | Median lock (s) | "
             "Correct first lock | Time on target | Drones shot / run | Median re-acquire (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summ:
        lines.append(f"| {r['description']} | {r['runs']} | **{r['success']}/{r['runs']}** "
                     f"({r['ci95_low'] * 100:.0f}-{r['ci95_high'] * 100:.0f}%) | {fmt(r['median_success_time_s'], 0)} | "
                     f"{fmt(r['median_lock_s'], 0)} | {r['correct_first_lock']} | {fmt(r['mean_on_target'], 2)} | "
                     f"{fmt(r['drones_shot_per_run'], 2)} | {fmt(r['median_reacquire_s'], 1)} |")
    n_ab = int((df_all.outcome == "ABORTED").sum())
    if n_ab:
        lines.append(f"\n_{n_ab} run(s) aborted by the simulator (target vehicle removed after a crash) and excluded._")
    (res / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["config"] for r in summ]
    rate = [r["success_rate"] * 100 for r in summ]
    err = [[(r["success_rate"] - r["ci95_low"]) * 100 for r in summ], [(r["ci95_high"] - r["success_rate"]) * 100 for r in summ]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(names, rate, yerr=err, capsize=4, color=["#2b6cb0" if n != "full" else "#c05621" for n in names])
    for b, r in zip(bars, summ):
        ax.text(b.get_x() + b.get_width() / 2, r["ci95_high"] * 100 + 2, f"{r['success']}/{r['runs']}",
                ha="center", color="black", fontsize=9)
    ax.set_ylabel("mission success (%)"); ax.set_ylim(0, 112)
    ax.set_title("Mission success by configuration (error bars: Wilson 95% CI)")
    plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(res / "success_rate.png", dpi=200); plt.close()

    for col, label, fname in (("t_lock", "time to lock (s)", "time_to_lock.png"),
                              ("outcome_t", "time to successful handover (s)", "time_to_success.png"),
                              ("track_on_target", "fraction of time on target after lock", "on_target.png")):
        data = [df[(df.config == n) & (df.success if col == "outcome_t" else True)][col].dropna().values for n in names]
        if not any(len(x) for x in data):
            continue
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.boxplot([x if len(x) else [float("nan")] for x in data], tick_labels=names, showmeans=True)
        for i, x in enumerate(data, 1):
            ax.scatter([i] * len(x), x, s=12, alpha=0.6, color="#c05621")
        ax.set_ylabel(label); ax.set_title(label.capitalize() + " by configuration")
        plt.xticks(rotation=20, ha="right"); plt.tight_layout(); plt.savefig(res / fname, dpi=200); plt.close()
    print(f"\nSaved results to {res}")


# ----------------------------------------------------------------------------- main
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
