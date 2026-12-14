"""Scoring a mission against ground truth (the drones never see any of this).

    LockScorer  when the swarm locked, whether the lock was the real target, time on target
    Referee     the mission rules: HANDOVER = the ground station's position is within 10 m of
                the real car for `handover` s (gaps <= 3 s tolerated) before `deadline`;
                FAIL if the deadline passes or the suspect leaves the district before the lock.
"""
import math

from agents.geometry import dist

LOCK_OK_M = 10.0             # a lock within this distance of the real car is correct
ON_TARGET_M = 8.0            # tracker's estimate within this distance counts as on target
HANDOVER_OK_M = 10.0
HANDOVER_GAP = 3.0           # s of bad/no track tolerated inside a handover streak
ESCAPE_AFTER = 15.0          # s outside the district before the lock = escaped
END_DELAY = 5.0              # s the simulation keeps running after the verdict


def new_metrics(weather):
    """Every metric written to summary.json (experiments/aggregate.py reads these keys)."""
    return {"t_lock": None, "lock_correct": None, "lock_err_m": None, "ground_aware_t": None,
            "t_first_cand": None, "candidates": 0, "rejects": 0, "plate_rejects": 0, "losses": 0,
            "reacquire_s": [], "evasions": 0, "killed": None, "tracker": None,
            "outcome": None, "outcome_t": None, "drones_shot": 0, "dropouts": 0, "weather": weather}


class LockScorer:
    def __init__(self, metrics):
        self.m = metrics
        self.hist = {}               # t -> real target (x, y), to judge the lock at the time it was made
        self.locked_ticks = self.on_ticks = 0

    def record(self, t, gt):
        self.hist[round(t, 1)] = gt

    def update(self, agents, t, gt):
        m = self.m
        if m["t_lock"] is None:
            li = [a.lock_info for a in agents if getattr(a, "lock_info", None)]
            if li:
                lt, lp = min(li)
                m["t_lock"] = round(lt, 1)
                m["lock_err_m"] = round(dist(lp, self.hist.get(round(lt, 1), gt)), 1)
                m["lock_correct"] = m["lock_err_m"] < LOCK_OK_M
        if m["t_lock"] is not None:
            self.locked_ticks += 1
            tr = next((a for a in agents if a.state == "TRACK"), None)
            if tr and tr.target and t - tr.target.get("t", -1e9) < 2 and dist(tr.target["pos"], gt) < ON_TARGET_M:
                self.on_ticks += 1

    def on_target(self):
        return round(self.on_ticks / self.locked_ticks, 3) if self.locked_ticks else None


class Referee:
    def __init__(self, args, district, metrics, log):
        self.args, self.district, self.m, self.log = args, district, metrics, log
        self.streak = self.gap = self.outside_t = 0.0
        self.verdict = None              # ("SUCCESS" | "FAIL", reason) for the displays
        self.end_at = math.inf

    def update(self, t, dt, est, gt):
        """est: the ground station's current target estimate (or None)."""
        a, m = self.args, self.m
        good = est is not None and dist(est, gt) < HANDOVER_OK_M
        self.gap = 0.0 if good else self.gap + dt
        self.streak = self.streak + dt if self.gap <= HANDOVER_GAP else 0.0
        self.outside_t = self.outside_t + dt if (m["t_lock"] is None and not self.district.contains(gt)) else 0.0
        if m["outcome"] is not None:
            return
        if self.streak >= a.handover:
            self._decide(t, "SUCCESS", f"handover to tactical team at t={t:.0f}s")
        elif t >= a.deadline:
            self._decide(t, "FAIL", "deadline passed without a handover")
        elif self.outside_t > ESCAPE_AFTER:
            self._decide(t, "FAIL", "suspect escaped the district before lock")

    def _decide(self, t, result, why):
        self.m["outcome"], self.m["outcome_t"] = result, round(t, 1)
        self.verdict = (result, why)
        self.log(f"{t:6.1f} ##### MISSION {result}: {why}")
        self.end_at = t + END_DELAY

    def abort(self, t):
        self.m["outcome"], self.m["outcome_t"] = "ABORTED", round(t, 1)
        self.log(f"{t:6.1f} ##### MISSION ABORTED: the target vehicle was removed by the simulator")

    def should_stop(self, t):
        return self.m["outcome"] is not None and not self.args.keep_running and t >= self.end_at
