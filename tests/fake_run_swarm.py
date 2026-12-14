"""Stand-in for sim/run_swarm.py used to test experiments/run_experiments.py (writes a fake summary)."""
import argparse, json, random, sys
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true"); ap.add_argument("--seed", type=int); ap.add_argument("--out")
ap.add_argument("--drones", type=int, default=4); ap.add_argument("--no-plate", action="store_true")
ap.add_argument("--ideal", action="store_true"); ap.add_argument("--radio-range", type=float, default=0)
ap.add_argument("--no-intercept", action="store_true"); ap.add_argument("--kill", default="")
ap.add_argument("--deadline", type=float, default=360); ap.add_argument("--multiprocess", action="store_true")
a, _ = ap.parse_known_args()
if a.seed == 101 and a.drones == 2 and not Path(a.out, "crashed_once").exists():
    Path(a.out, "crashed_once").write_text("x"); sys.exit(3)          # simulate one crash
r = random.Random(a.seed * 7 + a.drones * 13 + a.no_plate * 5 + a.ideal * 3)
p = 0.65 + 0.25 * a.ideal - 0.35 * a.no_plate - 0.1 * (4 - a.drones) - 0.25 * (a.radio_range > 0) - 0.1 * a.no_intercept
succ = r.random() < p
lock = round(r.uniform(15, 90), 1)
s = {"seed": a.seed, "deadline": a.deadline, "outcome": "SUCCESS" if succ else "FAIL",
     "outcome_t": round(lock + r.uniform(60, 150), 1) if succ else (a.deadline if r.random() < .8 else 40.0),
     "t_lock": lock, "lock_correct": r.random() < (0.3 if a.no_plate else 0.9), "ground_aware_t": lock + r.uniform(0, 3),
     "track_on_target": round(r.uniform(0.4, 1.0), 3), "candidates": r.randint(1, 8), "plate_rejects": r.randint(0, 4),
     "losses": r.randint(0, 3), "reacquire_s": [round(r.uniform(3, 60), 1)], "drones_shot": r.randint(0, 2),
     "agent_stats": {"swaps_caught": r.randint(0, 1)}, "evasions": r.randint(1, 6), "relayed_msgs": 0, "perception_ms_mean": 22.0}
Path(a.out, "summary.json").write_text(json.dumps(s))
