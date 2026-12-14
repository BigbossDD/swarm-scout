"""Tracking and recovery.

    TRACK      follow the target, publish TRACK at 2 Hz; re-read the plate when a look-alike
               passes close (swap detection); auction the job when the battery runs low
    REACQUIRE  target lost: spiral search over where it could be, interceptors at junctions;
               a matching car is plate-checked (IDCHECK) before the track is claimed again
"""
import math
from collections import Counter

from .geometry import dist

REVERIFY_GIVE_UP = 25.0      # s to get a plate read during a re-verification before carrying on
HANDOFF_RETRY = 8.0          # s between handoff auctions while the battery is low


class TrackingBehavior:
    # ------------------------------------------------------------------ TRACK
    def _decide_track(self):
        c = self.cfg
        if (c.plate_check and not self.reverify and self.t - self.ambiguous_t < 1.0
                and self.t - self._reverify_done > c.reverify_cooldown):
            self._log("look-alike nearby: re-reading plate")
            self.reverify, self._reverify_done = True, self.t
            self.reads = Counter()
            self.scan = {"progress": 0.0, "plate": None, "result": None}
        if self.reverify and self.t - self._reverify_done > REVERIFY_GIVE_UP:
            self.reverify = False                         # could not get a read: carry on
        if self.last_seen is not None and self.t - self.last_seen > c.track_lost:
            self._log("target lost")
            self._handoff_lost(); return
        if (self.battery < c.battery_handoff and self.t >= self.retry_at.get("handoff", 0)
                and not any(a["open"] and a["kind"] == "handoff" for a in self.auctions.values())):
            self._auction("handoff", self.target["pos"])
            self.retry_at["handoff"] = self.t + HANDOFF_RETRY
        if self.t - self._last_track_pub >= c.track_pub:
            self._last_track_pub = self.t
            self._pub("TRACK", cid=self.target.get("cid"), pos=[round(v, 2) for v in self.target["pos"]],
                      vel=[round(v, 2) for v in self.target["vel"]], plate=self.target.get("plate"),
                      yielding=self.handing_off)

    def _perceive_track(self, obs, plate_reader):
        c = self.cfg
        pred = self._predict()
        hit = self._nearest(obs, pred, c.track_thr, gate=self._gate(self.last_seen))
        if not hit:
            return
        s, g, d = hit
        tg = self.target
        tg["vel"] = self._vel(tg["pos"], g, self.t - tg.get("t", self.t), tg.get("vel", (0, 0)))
        tg.update(pos=g, t=self.t, tracker=self.id)
        self.last_seen = self.t
        # another car matching the description close by -> the track may have swapped
        if c.plate_check and any(o is not hit and o[0] >= c.thr and dist(o[1], g) < 15 for o in obs):
            if self.t - self.ambiguous_t > 2:
                self.amb_pos = g                  # last point where the track was certainly right
            self.ambiguous_t = self.t
        if self.reverify:
            on_station = abs(self.z - c.scan_alt) < 2.5 and dist(self.pos, g) < 10
            if on_station and plate_reader is not None:
                plate = self._read_plate(plate_reader, d)          # verification.py
                if plate:
                    self._finish_reverify(plate, g)

    def _goal_track(self):
        if not self.target:
            return None
        c = self.cfg
        p, v = self._predict(), self.target.get("vel", (0, 0))
        return (p[0] + v[0] * 0.5, p[1] + v[1] * 0.5), (c.scan_alt if self.reverify else c.track_alt)

    def _finish_reverify(self, plate, g):
        self.stats["plates_read"] += 1
        self.reverify = False
        if plate == self.query.get("plate"):
            self.scan.update(result="MATCH", done_t=self.t)
            self._log(f"plate re-verified {plate}")
            self.stats["reverified"] += 1
        else:
            self.scan.update(result="NO MATCH", done_t=self.t)
            self._log(f"track swapped to {plate}! re-acquiring")
            self.stats["swaps_caught"] += 1
            tg = self.target
            self._pub("REJECT", cid=None, pos=list(g), vel=list(tg.get("vel", (0, 0))), plate=plate,
                      reason="track swapped to look-alike")
            self._on_REJECT({"pos": g, "vel": tg.get("vel", (0, 0)), "plate": plate, "t": self.t, "from": self.id})
            self._handoff_lost(pos=g if self.amb_pos is None else self.amb_pos, since=self._reverify_done)

    def _handoff_lost(self, pos=None, since=None):
        """I lost the target: tell everyone (HANDOFF) and start re-acquiring."""
        tg = self.target
        if pos is not None:                                   # restart the search from a known-good point
            tg.update(pos=pos, vel=(0.0, 0.0), t=self.t)
        since = since if since is not None else (self.last_seen or self.t)
        tg["lost_since"] = since
        self._pub("HANDOFF", reason="lost", pos=[round(v, 1) for v in tg["pos"]], vel=list(tg["vel"]), since=since)
        self.stats["losses"] += 1
        tg["tracker"] = None
        self.last_seen = None
        self._set("REACQUIRE")

    # ------------------------------------------------------------------ REACQUIRE / IDCHECK result
    def _perceive_reacquire(self, obs, plate_reader):
        if not self.target:
            return
        c = self.cfg
        pred = self._predict()
        cands = [o for o in obs if o[0] >= c.thr and not self._is_cleared(o[1]) and not self._being_checked(o[1])]
        hit = self._nearest(cands, pred, c.thr, gate=c.gate * 4) if cands else None
        if not hit:
            return
        self.idcheck = {"pos": hit[1], "vel": (0.0, 0.0), "t": self.t}
        tg = self.target
        warm = (tg.get("tracker") not in (None, self.id) and self.t - tg.get("t", -1e9) < 1.0
                and dist(hit[1], tg["pos"]) < 6)               # warm handoff: tracker still has it
        if c.plate_check and not warm:
            self._set("IDCHECK", goal=hit[1])
            self._pub("CHECKING", pos=[round(v, 1) for v in hit[1]], vel=[0, 0])
            self.reads, self.last_seen = Counter(), self.t
            self.scan = {"progress": 0.0, "plate": None, "result": None}
        else:
            self._resume_track(hit[1])

    def _resume_track(self, pos, vel=None):
        if vel is None:
            self.target.update(pos=pos, t=self.t, tracker=self.id)
        else:
            self.target.update(pos=pos, vel=vel, t=self.t, tracker=self.id)
        self.last_seen = self.t
        self._set("TRACK")
        self._last_track_pub = -1e9

    def _finish_idcheck(self, plate, ref, match):
        if match:
            self._log(f"re-acquired, plate {plate} MATCH")
            self._resume_track(ref["pos"], ref.get("vel", (0, 0)))
        else:
            self._pub("REJECT", cid=None, pos=list(ref["pos"]), vel=list(ref.get("vel", (0, 0))),
                      plate=plate, reason="look-alike during re-acquire")
            self._on_REJECT({"pos": ref["pos"], "vel": ref.get("vel", (0, 0)), "plate": plate,
                             "t": self.t, "from": self.id})
            self._set("REACQUIRE")

    def _goal_reacquire(self):
        if not (self.target and self.target.get("pos")):
            return None
        c = self.cfg
        p, v = self._predict(), self.target.get("vel", (0, 0))
        team = sorted(list(self.live_peers(("REACQUIRE",)).keys()) + [self.id])
        rank = team.index(self.id)
        js = self.next_junctions(self.target["pos"], v, k=2) if c.intercept else []     # support.py
        if 1 <= rank <= len(js):
            return js[rank - 1], c.search_alt
        # spiral that covers the whole disc the car could have reached since it was lost
        since = self.target.get("lost_since") or self.role_t
        r_max = min(max(20.0, 8.0 * (self.t - since)), 160.0)
        el = self.t - self.role_t
        frac = ((el / 40.0) + self.idx * 0.27) % 1.0
        r = max(8.0, r_max * frac)
        k = el * c.speed / max(r, 15.0) + self.idx * math.pi / 2
        return (p[0] + r * math.cos(k), p[1] + r * math.sin(k)), c.search_alt

