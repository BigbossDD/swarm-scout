"""Aggregate finished runs into tables and plots for the report.

    runs/experiments/<config>/seed_<n>/summary.json  ->  results/runs.csv       one row per run
                                                         results/summary.csv    one row per configuration
                                                         results/summary.md     table + significance tests
                                                         results/*.png          success rate, timing plots
"""
import json
import math
from pathlib import Path

from .configs import COMPARISONS, CONFIGS, ORDER
from .stats import fisher_exact, wilson

ROOT = Path(__file__).resolve().parents[1]


def significance_lines(summ):
    """Markdown lines: Fisher's exact test of each configuration's success rate against its baseline."""
    by = {r["config"]: r for r in summ}
    pairs = [(a, b) for a, b in COMPARISONS if a in by and b in by]
    if not pairs:
        return []
    out = ["", "| Comparison | Success | p (Fisher, two-sided) |", "|---|---|---|"]
    for a, b in pairs:
        ra, rb = by[a], by[b]
        p = fisher_exact(ra["success"], ra["runs"], rb["success"], rb["runs"])
        out.append(f"| {a} vs {b} | {ra['success']}/{ra['runs']} vs {rb['success']}/{rb['runs']} | {p:.3f} |")
    return out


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
    lines += significance_lines(summ)
    (res / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    plot_results(df, summ, res)


def plot_results(df, summ, res):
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


