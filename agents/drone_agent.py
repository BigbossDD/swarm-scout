"""
DroneAgent v2 - one autonomous SwarmScout drone.

Each agent has its own camera + perception, its own radio, and only knows what it sees
and what peers tell it (no shared memory, no central controller).

States
  SEARCH     sweep unclaimed grid cells at search altitude
  VERIFY     reported a candidate; keeps it in view while a peer verifies it
  CONFIRM    won the verify auction: descends to scan_alt, reads the plate, climbs, reports
  TRACK      target locked; follows it and broadcasts its position
  OVERWATCH  supports the tracker in one of three roles:
               relay      - holds a point on the base->target line to keep the radio chain up
               intercept  - waits over the junction the target is predicted to reach next
               ring       - holds a slot on a ring around the target
  REACQUIRE  target lost: search around its predicted position and next junctions
  IDCHECK    re-acquired a look-alike: plate-check it before claiming the track
  RTB        returning to its charging pad
  CHARGING   on the pad; relaunches at relaunch_at %
  DEAD

Decentralized rules
  cells      nearest unsearched cell not claimed by a live peer; same cell -> lower id wins
  tasks      contract-net auctions (verify / handoff): bid = travel time + battery + role cost
  lock       reporter's sighting + a plate match read by a second drone at close range
  failures   a peer silent for hb_timeout is dead; its claims and roles are reassigned
"""
import math
import random
from collections import Counter
from dataclasses import dataclass

from .geometry import dist, pixel_to_ground


@dataclass
class SwarmConfig:
    search_alt: float = 40.0
    confirm_alt: float = 25.0      # appearance-only confirmation (when plate_check is off)
    scan_alt: float = 12.0         # plate-reading altitude
    scan_climb: float = 8.0        # m/s vertical speed for pop-down plate scans (less time exposed)
    reverify_cooldown: float = 20.0
    check_hold: float = 20.0       # s a peer's CHECKING claim on a car is respected
    gps_sigma: float = 0.0         # m, std of GPS position error (random walk)
    gps_tau: float = 30.0          # s, correlation time of the GPS error
    track_alt: float = 35.0
    overwatch_alt: float = 50.0
    overwatch_radius: float = 60.0
    speed: float = 15.0            # m/s
    climb: float = 5.0             # m/s
    cell: float = 60.0
    thr: float = 0.5               # appearance score to report a candidate
    track_thr: float = 0.3         # appearance score to keep following
    gate: float = 20.0
    votes_needed: int = 2
    plate_check: bool = True       # verify candidates by reading the plate up close
    plate_reads: int = 3           # consistent reads needed
    confirm_window: float = 10.0   # s on station without seeing the candidate -> REJECT
    confirm_timeout: float = 60.0
    verify_lost: float = 8.0
    reject_track: float = 25.0     # s a cleared car stays ignored (its position is extrapolated)
    track_lost: float = 3.0
    tracker_silent: float = 4.0
    auction_window: float = 0.6
    hb_period: float = 1.0
    hb_timeout: float = 3.5
    track_pub: float = 0.5
    battery_drain: float = 0.25    # % per s in flight
    battery_handoff: float = 30.0  # tracker auctions its job below this
    battery_rtb: float = 18.0
    charge_rate: float = 2.0       # % per s on the pad
    relaunch_at: float = 95.0
    radio_range: float = math.inf  # used only for relay planning (the radio itself is simulated by the bus)
    relay_margin: float = 0.75
    intercept: bool = True
    ground_z: float = 0.0
    width: int = 640
    height: int = 480
    fov: float = 90.0


AIRBORNE_SUPPORT = ("SEARCH", "OVERWATCH", "REACQUIRE")


class DroneAgent:
    def __init__(self, drone_id, idx, client, cfg, query, cells, base, battery=100.0, junctions=None):
        self.id, self.idx, self.bus, self.cfg, self.query = drone_id, idx, client, cfg, query
        self.cells, self.junctions = cells, junctions or []
        self.base = base
        self.pad = (base[0] + 6 * idx, base[1])
        self.x, self.y, self.z = self.pad[0], self.pad[1], cfg.search_alt
        self.yaw, self.pitch = 0.0, -90.0
        self.battery = battery
        self.state, self.role = "SEARCH", ""
        self.t = 0.0
        self.peers = {}
        self.searched, self.claims, self.my_cell = set(), {}, None
        self.cands, self.rejected, self.cleared_plates = {}, [], set()
        self.target = None
        self.goal, self.role_t, self.station_t = None, 0.0, None
        self.last_seen = None
        self.own_cid = self.confirm_cid = None
        self.idcheck, self.handing_off = None, False
        self.reverify, self.ambiguous_t = False, -1e9
        self.taking_over = False
        self.checks = {}                                    # peer -> CHECKING claim on a car
        self.gps_err = [0.0, 0.0]
        self._gps_rng = random.Random(1000 + idx)
        self.reads, self.scan = Counter(), None          # plate reads; scan status for the HUD
        self.auctions, self.retry_at = {}, {}
        self._last_hb = self._last_track_pub = -1e9
        self._n = 0
        self.events = []
        self.stats = Counter()

    # ------------------------------------------------------------------ helpers
    @property
    def pos(self):
        return (self.x, self.y)

    def pose(self):
        """Pose as the drone believes it (from its GPS). Used for all its own reasoning."""
        return (self.x, self.y, self.z, self.yaw, self.pitch)

    def true_pose(self):
        """Where the drone really is (GPS error removed). Used only by the simulator."""
        return (self.x - self.gps_err[0], self.y - self.gps_err[1], self.z, self.yaw, self.pitch)

    def _uid(self, kind):
        self._n += 1
        return f"{self.id}-{kind}{self._n}"

    def live_peers(self, states=None):
        out = {k: v for k, v in self.peers.items()
               if self.t - v["t"] <= self.cfg.hb_timeout and v["state"] not in ("DEAD", "RTB", "CHARGING")}
        return {k: v for k, v in out.items() if v["state"] in states} if states else out

    def _log(self, text):
        self.events.append((self.t, text)); self.events = self.events[-6:]

    def _set(self, state, goal=None):
        if state != self.state:
            self._log(f"{self.state} -> {state}")
        self.state, self.goal, self.role_t, self.station_t = state, goal, self.t, None
        if state not in ("CONFIRM", "IDCHECK"):
            self.scan = None
        if state != "TRACK":
            self.handing_off = False
            self.reverify = False
        if state not in ("REACQUIRE", "IDCHECK"):
            self.taking_over = False

    def _pub(self, mtype, **kw):
        self.bus.publish(mtype, self.t, **kw)

    def kill(self):
        self.state = "DEAD"
        self.bus.close()

    def scan_target(self):
        """Ground position of the car this drone is plate-scanning right now (for displays), or None."""
        ref = None
        if self.state == "CONFIRM":
            ref = self.cands.get(self.confirm_cid)
        elif self.state == "IDCHECK":
            ref = self.idcheck
        elif self.state == "TRACK" and self.reverify:
            ref = self.target
        return tuple(ref["pos"]) if ref and ref.get("pos") else None

    def snapshot(self):
        """Everything the simulator / displays need to know about this drone (multiprocess mode)."""
        tg = None
        if self.target and self.target.get("pos"):
            tg = {k: self.target.get(k) for k in ("pos", "vel", "t", "tracker", "plate")}
        relayed = getattr(self.bus, "stats", {}).get("relayed", 0) if self.bus else 0
        return {"id": self.id, "idx": self.idx, "x": self.x, "y": self.y, "z": self.z, "yaw": self.yaw,
                "pitch": self.pitch, "gps_err": list(self.gps_err), "state": self.state, "role": self.role,
                "battery": self.battery, "scan": dict(self.scan) if self.scan else None,
                "searched": sorted(self.searched), "target": tg, "lock_info": getattr(self, "lock_info", None),
                "stats": dict(self.stats), "relayed": relayed, "t": self.t, "pad": self.pad,
                "reverify": self.reverify, "scan_target_pos": self.scan_target(), "events": list(self.events)}

    # ------------------------------------------------------------------ main loop hooks
    def think(self, t):
        if self.state == "DEAD":
            return
        self.t = t
        for m in self.bus.receive():
            getattr(self, f"_on_{m['type']}", lambda _m: None)(m)
        if t - self._last_hb >= self.cfg.hb_period:
            self._last_hb = t
            tgt = None
            if self.target and self.target.get("pos"):
                tg = self.target
                tgt = {"pos": [round(v, 1) for v in tg["pos"]], "vel": [round(v, 2) for v in tg.get("vel", (0, 0))],
                       "t": round(tg.get("t", self.t), 2), "tracker": tg.get("tracker"), "plate": tg.get("plate"),
                       "cid": tg.get("cid"), "lost_since": tg.get("lost_since")}
            self._pub("HEARTBEAT", pos=[round(self.x, 1), round(self.y, 1), round(self.z, 1)],
                      state=self.state, role=self.role, battery=round(self.battery, 1), tgt=tgt)
        self._run_auctions()
        self._decide()

    # ------------------------------------------------------------------ message handlers
    def _on_HEARTBEAT(self, m):
        self.peers[m["from"]] = {"pos": tuple(m["pos"][:2]), "state": m["state"], "role": m.get("role", ""),
                                 "battery": m["battery"], "t": m["t"]}
        g = m.get("tgt")
        if not g:
            return
        # gossip: adopt newer target knowledge (spreads the LOCK to drones that were out of range)
        if self.target is None:
            self.target = {"pos": tuple(g["pos"]), "vel": tuple(g["vel"]), "t": g["t"], "tracker": g["tracker"],
                           "plate": g.get("plate"), "cid": g.get("cid"), "lost_since": g.get("lost_since")}
            self._log(f"learned of LOCK from {m['from']}")
            self.stats["gossip_locks"] += 1
            if g["tracker"] == self.id and self.state not in ("RTB", "CHARGING"):
                self.last_seen = self.t                          # I was named tracker but missed the LOCK
                self._set("TRACK")
            elif self.state in ("SEARCH", "VERIFY", "CONFIRM"):
                self._set("OVERWATCH")
        elif g["t"] > self.target.get("t", -1e9) and self.state != "TRACK":
            self.target.update(pos=tuple(g["pos"]), vel=tuple(g["vel"]), t=g["t"], tracker=g["tracker"])

    def _on_CLAIM(self, m):
        self.claims[m["cell"]] = (m["from"], m["t"])
        if self.my_cell == m["cell"] and m["from"] < self.id and self.state == "SEARCH":
            self.my_cell = None

    def _on_CELL_DONE(self, m):
        self.searched.add(m["cell"])
        if self.my_cell == m["cell"]:
            self.my_cell = None

    def _on_CANDIDATE(self, m):
        c = self.cands.setdefault(m["cid"], {})
        c.update(pos=tuple(m["pos"]), vel=(0.0, 0.0), t=m["t"], by=m["from"], status="open")
        if self.state == "VERIFY" and self.target is None:
            own = self.cands.get(self.own_cid)
            if own and dist(own["pos"], c["pos"]) < self.cfg.gate and m["from"] < self.id:
                own["status"] = "merged"                    # same car reported twice: lower id keeps it
                self._log("merged my candidate into " + m["cid"])
                self._set("SEARCH")

    def _on_CAND_UPDATE(self, m):
        c = self.cands.get(m["cid"])
        if c and m["t"] >= c.get("t", -1e9):
            c.update(pos=tuple(m["pos"]), vel=tuple(m.get("vel", (0, 0))), t=m["t"])
            if self.state == "CONFIRM" and self.confirm_cid == m["cid"]:
                self.goal = c["pos"]

    def _on_AUCTION(self, m):
        cost = self._bid_cost(m["kind"], tuple(m["pos"]))
        if cost is not None:
            self._pub("BID", aid=m["aid"], cost=round(cost, 2))

    def _on_BID(self, m):
        a = self.auctions.get(m["aid"])
        if a and a["open"]:
            a["bids"][m["from"]] = m["cost"]

    def _on_AWARD(self, m):
        if m["winner"] != self.id:
            return
        self._log(f"won {m['kind']} auction")
        self.stats["auctions_won"] += 1
        if m["kind"] == "verify" and self.target is None and self.state in ("SEARCH", "OVERWATCH", "VERIFY"):
            self._start_confirm(m["cid"], tuple(m["pos"]))
        elif m["kind"] == "handoff" and self.state in AIRBORNE_SUPPORT:
            if self.target is not None:
                self.target.update(pos=tuple(m["pos"]), t=m["t"])
            self.last_seen = None
            self._set("REACQUIRE")
            self.taking_over = True

    def _on_CONFIRM(self, m):
        c = self.cands.get(m["cid"])
        if c is None:
            return
        c["status"] = "confirmed"
        if c.get("by") == self.id and self.target is None:
            self._lock(m["cid"], tuple(m["pos"]), tracker=m["from"], plate=m.get("plate"))

    def _on_CHECKING(self, m):
        self.checks[m["from"]] = {"pos": tuple(m["pos"]), "vel": tuple(m.get("vel", (0, 0))), "t": m["t"]}
        if self.state == "IDCHECK" and self.idcheck and m["from"] < self.id \
                and dist(self._extrap(self.idcheck, cap=2), tuple(m["pos"])) < self.cfg.gate:
            self._log(f"{m['from']} already checking that car")
            self._set("REACQUIRE")

    def _on_REJECT(self, m):
        self.checks.pop(m["from"], None)
        self.rejected = [r for r in self.rejected if self.t - r["t"] < self.cfg.reject_track]
        self.rejected.append({"pos": tuple(m["pos"]), "vel": tuple(m.get("vel", (0, 0))), "t": m["t"]})
        if m.get("plate"):
            self.cleared_plates.add(m["plate"])
        c = self.cands.get(m.get("cid"))
        if c:
            c["status"] = "rejected"
        if self.state == "VERIFY" and self.own_cid == m.get("cid"):
            self._log(f"{m['cid']} cleared by {m['from']} ({m.get('reason', '')})")
            self._set("SEARCH")

    def _on_LOCK(self, m):
        if getattr(self, "lock_info", None) is None:
            self.lock_info = (m["t"], tuple(m["pos"]))
        self.target = {"pos": tuple(m["pos"]), "vel": (0.0, 0.0), "t": m["t"], "tracker": m["tracker"],
                       "cid": m["cid"], "plate": m.get("plate")}
        if m["tracker"] == self.id:
            self._log("I am tracker")
            self.last_seen = self.t
            self._set("TRACK")
        elif self.state not in ("RTB", "CHARGING"):
            self._set("OVERWATCH")

    def _on_TRACK(self, m):
        if self.target is None:
            self.target = {"cid": m.get("cid"), "plate": m.get("plate")}
        if self.state == "TRACK" and m["from"] != self.id:
            # two trackers: the one handing off yields; otherwise the lower id keeps it
            if m.get("yielding") and not self.handing_off:
                return
            if self.handing_off or m["from"] < self.id:
                self._log(f"track passed to {m['from']}")
                self._set("OVERWATCH")
            else:
                return
        self.checks.pop(m["from"], None)
        if m["t"] < self.target.get("t", -1e9) and m["from"] == self.target.get("tracker"):
            return                                            # out-of-order (delayed) older report
        self.target.update(pos=tuple(m["pos"]), vel=tuple(m["vel"]), t=m["t"], tracker=m["from"])
        if self.state in ("REACQUIRE", "IDCHECK") and not (self.taking_over and m.get("yielding")):
            self._set("OVERWATCH")

    def _on_HANDOFF(self, m):
        if self.target is None:
            self.target = {"cid": None, "plate": self.query.get("plate")}
        self.target.update(pos=tuple(m["pos"]), vel=tuple(m["vel"]), t=m["t"], tracker=None,
                           lost_since=m.get("since", m["t"]))
        if self.state in ("OVERWATCH", "SEARCH"):
            self._log(f"target lost by {m['from']}")
            self.last_seen = None
            self._set("REACQUIRE")

    # ------------------------------------------------------------------ auctions (contract net)
    def _auction(self, kind, pos, **extra):
        aid = self._uid("a")
        self.auctions[aid] = {"kind": kind, "pos": pos, "deadline": self.t + self.cfg.auction_window,
                              "bids": {}, "open": True, **extra}
        self._pub("AUCTION", aid=aid, kind=kind, pos=list(pos))
        self.stats["auctions"] += 1
        return aid

    def _bid_cost(self, kind, pos):
        c = self.cfg
        if self.state not in AIRBORNE_SUPPORT or self.target is not None and kind == "verify":
            return None
        need = c.battery_rtb + (25 if kind == "verify" else c.battery_handoff - c.battery_rtb + 15)
        if self.battery < need:
            return None
        cost = dist(self.pos, pos) / c.speed + 0.3 * (100 - self.battery)
        cost += {"SEARCH": 0, "OVERWATCH": 5, "REACQUIRE": 10}[self.state]
        if self.role == "relay":
            cost += 40                                       # pulling a relay breaks the radio chain
        return cost

    def _run_auctions(self):
        for aid, a in list(self.auctions.items()):
            if not a["open"] or self.t < a["deadline"]:
                continue
            a["open"] = False
            if not a["bids"]:
                self.retry_at[a["kind"]] = self.t + (3.0 if a["kind"] == "verify" else 5.0)
                self._log(f"no bids for {a['kind']}")
                continue
            winner = min(a["bids"], key=a["bids"].get)
            self._pub("AWARD", aid=aid, kind=a["kind"], winner=winner, pos=list(a["pos"]), cid=a.get("cid"))
            if a["kind"] == "handoff" and self.state == "TRACK":
                self.handing_off = True
            self._log(f"{a['kind']} -> {winner} ({len(a['bids'])} bids)")
            if a["kind"] == "verify" and a.get("cid") in self.cands:
                self.cands[a["cid"]].update(confirmer=winner, award_t=self.t)

    # ------------------------------------------------------------------ decisions
    def _decide(self):
        c = self.cfg
        pl = getattr(self, "_pending_lock", None)
        if pl is not None:
            if self.target is not None:
                self._pending_lock = None
            elif self.t - pl[0] > 3.0:                          # CONFIRM or LOCK lost: lock it myself
                self._log("no LOCK heard after my match -> locking")
                self._pending_lock = None
                self._lock(pl[1], pl[2], tracker=self.id, plate=pl[3])
                return
        if self.state not in ("RTB", "CHARGING", "DEAD") and self.battery < c.battery_rtb:
            if self.state == "TRACK":
                self._handoff_lost()
            self._log("battery low, RTB")
            self.role = ""
            self._set("RTB", goal=self.pad)
            return

        if self.state == "SEARCH":
            if self.target is not None:
                self._set("OVERWATCH"); return
            self._pick_cell()

        elif self.state == "VERIFY":
            cand = self.cands.get(self.own_cid)
            if cand is None or cand.get("status") != "open":
                self._set("OVERWATCH" if self.target else "SEARCH"); return
            if self.last_seen is not None and self.t - self.last_seen > c.verify_lost:
                self._log("lost my candidate")
                self._pub("REJECT", cid=self.own_cid, pos=list(cand["pos"]), vel=list(cand["vel"]), reason="lost")
                self._on_REJECT({"cid": self.own_cid, "pos": cand["pos"], "t": self.t, "from": self.id})
                return
            confirmer = cand.get("confirmer")
            pc = self.peers.get(confirmer)
            if confirmer and pc and self.t - cand.get("award_t", self.t) > 3 and pc["t"] > cand["award_t"] + 0.5 \
                    and pc["state"] not in ("CONFIRM",):
                self._log(f"{confirmer} never took the job (lost AWARD?) -> re-auction")
                cand["confirmer"] = confirmer = None                  # award was lost: sell it again
            open_auction = any(a["open"] and a.get("cid") == self.own_cid for a in self.auctions.values())
            confirmer_gone = confirmer is not None and confirmer not in self.live_peers()
            if not open_auction and (confirmer is None or confirmer_gone) and self.t >= self.retry_at.get("verify", 0):
                if self.live_peers(AIRBORNE_SUPPORT):
                    self._auction("verify", cand["pos"], cid=self.own_cid)
                elif c.plate_check:                          # nobody available: check it myself
                    self._log("no peers: scanning myself")
                    self.cands[self.own_cid]["self_check"] = True
                    self._start_confirm(self.own_cid, cand["pos"])

        elif self.state in ("CONFIRM", "IDCHECK"):
            ref = self.cands.get(self.confirm_cid) if self.state == "CONFIRM" else self.idcheck
            if self.state == "IDCHECK" and ref and self.t - getattr(self, "_check_pub", -1e9) > 2.0:
                self._check_pub = self.t                       # keep my claim on this car fresh
                self._pub("CHECKING", pos=[round(v, 1) for v in ref["pos"]], vel=[round(v, 2) for v in ref.get("vel", (0, 0))])
            if ref is None or (self.state == "CONFIRM" and ref.get("status") != "open"):
                self._set("OVERWATCH" if self.target else "SEARCH"); return
            if self.state == "CONFIRM" and self.target is not None:
                self._set("OVERWATCH"); return
            if self.station_t is None and dist(self.pos, ref["pos"]) < 10 and abs(self.z - self._scan_alt()) < 3:
                self.station_t = self.t
            unseen = self.last_seen is None or self.t - self.last_seen > c.confirm_window
            if (self.t - self.role_t > c.confirm_timeout) or (self.station_t is not None and unseen
                                                             and self.t - self.station_t > c.confirm_window):
                self._finish_scan(None, ref, reason="unreadable / lost")

        elif self.state == "TRACK":
            if (c.plate_check and not self.reverify and self.t - self.ambiguous_t < 1.0
                    and self.t - getattr(self, "_reverify_done", -1e9) > c.reverify_cooldown):
                self._log("look-alike nearby: re-reading plate")
                self.reverify, self._reverify_done = True, self.t
                self.reads = Counter()
                self.scan = {"progress": 0.0, "plate": None, "result": None}
            if self.reverify and self.t - self._reverify_done > 25:
                self.reverify = False                         # could not get a read: carry on
            if self.last_seen is not None and self.t - self.last_seen > c.track_lost:
                self._log("target lost")
                self._handoff_lost(); return
            if (self.battery < c.battery_handoff and self.t >= self.retry_at.get("handoff", 0)
                    and not any(a["open"] and a["kind"] == "handoff" for a in self.auctions.values())):
                self._auction("handoff", self.target["pos"])
                self.retry_at["handoff"] = self.t + 8.0
            if self.t - self._last_track_pub >= c.track_pub:
                self._last_track_pub = self.t
                self._pub("TRACK", cid=self.target.get("cid"), pos=[round(v, 2) for v in self.target["pos"]],
                          vel=[round(v, 2) for v in self.target["vel"]], plate=self.target.get("plate"),
                          yielding=self.handing_off)

        elif self.state == "OVERWATCH":
            if self.target and self.t - self.target.get("t", self.t) > c.tracker_silent:
                self._log("tracker silent -> reacquire")
                self.target["lost_since"] = self.target.get("t", self.t)
                self._set("REACQUIRE")

        elif self.state == "RTB":
            if dist(self.pos, self.pad) < 2 and self.z < 1:
                self._log("landed, charging")
                self.stats["charges"] += 1
                self._set("CHARGING")

        elif self.state == "CHARGING":
            if self.battery >= c.relaunch_at:
                self._log("relaunch")
                self._set("OVERWATCH" if self.target else "SEARCH")

    def _scan_alt(self):
        return self.cfg.scan_alt if self.cfg.plate_check else self.cfg.confirm_alt

    def _pick_cell(self):
        live = self.live_peers()
        if self.my_cell is not None and self.my_cell not in self.searched:
            return
        free = [i for i in range(len(self.cells)) if i not in self.searched
                and not (i in self.claims and self.claims[i][0] in live and self.claims[i][0] != self.id
                         and self.t - self.claims[i][1] < 60)]
        if not free:
            if len(self.searched) >= len(self.cells):
                self.searched.clear()
                self._log("sweep complete, restarting")
            return
        self.my_cell = min(free, key=lambda i: dist(self.pos, self.cells[i]))
        self.claims[self.my_cell] = (self.id, self.t)
        self._pub("CLAIM", cell=self.my_cell)

    def _start_confirm(self, cid, pos):
        self._set("CONFIRM", goal=tuple(pos))
        self.confirm_cid, self.reads = cid, Counter()
        self.last_seen = self.t
        self.scan = {"progress": 0.0, "plate": None, "result": None}

    def _finish_scan(self, plate, ref, reason=""):
        """End of a close-range check (CONFIRM or IDCHECK). plate=None means failed."""
        q = self.query.get("plate")
        if not self.cfg.plate_check:
            match = plate is not None                       # appearance-only confirmation
        else:
            match = plate is not None and (q is None or plate == q)
        if self.scan is not None:
            self.scan.update(plate=plate, result="MATCH" if match else "NO MATCH", done_t=self.t)
        self.stats["plates_read"] += plate is not None
        if self.state == "CONFIRM":
            cid = self.confirm_cid
            cand = self.cands.get(cid, {})
            if match:
                self._log(f"plate {plate} MATCH")
                self._pub("CONFIRM", cid=cid, pos=list(ref["pos"]), plate=plate)
                cand["status"] = "confirmed"
                if cand.get("self_check") or cand.get("by") in (None, self.id):
                    self._lock(cid, ref["pos"], tracker=self.id, plate=plate)
                else:
                    self.goal = ref["pos"]          # climb and wait for LOCK from the reporter
                    self._pending_lock = (self.t, cid, tuple(ref["pos"]), plate)
                    if cand.get("by") not in self.live_peers():
                        self._lock(cid, ref["pos"], tracker=self.id, plate=plate)
            else:
                why = f"plate {plate} is not the target" if plate else reason
                self._log(f"reject: {why}")
                self._pub("REJECT", cid=cid, pos=list(ref["pos"]), vel=list(ref.get("vel", (0, 0))),
                          plate=plate, reason=why)
                self._on_REJECT({"cid": cid, "pos": ref["pos"], "vel": ref.get("vel", (0, 0)), "plate": plate,
                                 "t": self.t, "from": self.id})
                self._set("OVERWATCH" if self.target else "SEARCH")
        else:  # IDCHECK
            if match:
                self._log(f"re-acquired, plate {plate} MATCH")
                self.target.update(pos=ref["pos"], vel=ref.get("vel", (0, 0)), t=self.t, tracker=self.id)
                self.last_seen = self.t
                self._set("TRACK")
                self._last_track_pub = -1e9
            else:
                self._pub("REJECT", cid=None, pos=list(ref["pos"]), vel=list(ref.get("vel", (0, 0))),
                          plate=plate, reason="look-alike during re-acquire")
                self._on_REJECT({"pos": ref["pos"], "vel": ref.get("vel", (0, 0)), "plate": plate,
                                 "t": self.t, "from": self.id})
                self._set("REACQUIRE")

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
            self._handoff_lost(pos=getattr(self, "amb_pos", g), since=self._reverify_done)

    def _lock(self, cid, pos, tracker, plate=None):
        if cid in self.cands:
            self.cands[cid]["status"] = "locked"
        self._pub("LOCK", cid=cid, pos=list(pos), tracker=tracker, plate=plate)
        self._log(f"LOCK {cid}, tracker {tracker}")
        self._on_LOCK({"cid": cid, "pos": pos, "tracker": tracker, "plate": plate, "t": self.t, "from": self.id})

    def _handoff_lost(self, pos=None, since=None):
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

    # ------------------------------------------------------------------ perception
    def perceive(self, t, dets, plate_reader=None):
        """dets: this drone's Perception output. plate_reader(det) -> plate str or None
        (simulated close-range plate reader; only works when the car is near)."""
        if self.state in ("DEAD", "RTB", "CHARGING"):
            return
        self.t = t
        c, q = self.cfg, self.query
        obs = []
        for d in dets:
            x0, y0, x1, y1 = d["box"]
            g = pixel_to_ground((x0 + x1) / 2, (y0 + y1) / 2, self.pose(), c.width, c.height, c.fov, c.ground_z)
            if g is None:
                continue
            s = d["make"].get(q["make"], 0) * d["color"].get(q["color"], 0) * d["type"].get(q["type"], 0)
            obs.append((s, g, d))
        if not obs:
            return

        if self.state == "SEARCH":
            for s, g, d in sorted(obs, key=lambda o: -o[0]):
                if s < c.thr:
                    break
                if self._is_cleared(g) or self._being_checked(g):
                    continue
                if any(v.get("status") == "open" and dist(v["pos"], g) < c.gate for v in self.cands.values()):
                    continue
                self.own_cid = self._uid("c")
                self.last_seen = self.t
                self.cands[self.own_cid] = {"pos": g, "vel": (0.0, 0.0), "t": self.t, "by": self.id, "status": "open"}
                self._set("VERIFY", goal=g)
                self._pub("CANDIDATE", cid=self.own_cid, pos=list(g), score=round(s, 3))
                self.stats["candidates"] += 1
                if c.votes_needed <= 1 and not c.plate_check:
                    self._lock(self.own_cid, g, tracker=self.id)     # single-view baseline
                return

        elif self.state == "VERIFY":
            cand = self.cands.get(self.own_cid)
            hit = self._nearest(obs, cand["pos"], c.track_thr, gate=self._gate(self.last_seen))
            if hit:
                g = hit[1]
                cand["vel"] = self._vel(cand["pos"], g, self.t - cand["t"], cand["vel"])
                cand.update(pos=g, t=self.t)
                self.last_seen, self.goal = self.t, g
                self._pub("CAND_UPDATE", cid=self.own_cid, pos=list(g), vel=list(cand["vel"]))

        elif self.state in ("CONFIRM", "IDCHECK"):
            ref = self.cands.get(self.confirm_cid) if self.state == "CONFIRM" else self.idcheck
            if ref is None:
                return
            hit = self._nearest(obs, self._extrap(ref), c.track_thr, gate=c.gate * 1.5)
            if not hit:
                return
            s, g, d = hit
            ref["vel"] = self._vel(ref["pos"], g, self.t - ref.get("t", self.t), ref.get("vel", (0, 0)))
            ref.update(pos=g, t=self.t)
            self.goal, self.last_seen = g, self.t
            on_station = abs(self.z - self._scan_alt()) < 2.5 and dist(self.pos, g) < 10
            if not c.plate_check:
                if on_station and s >= c.thr:
                    self._finish_scan("n/a", ref)
                return
            if on_station and plate_reader is not None:
                p = plate_reader(d)
                if p:
                    self.reads[p] += 1
                    best, n = self.reads.most_common(1)[0]
                    self.scan.update(progress=min(1.0, n / c.plate_reads), plate=best)
                    if n >= c.plate_reads:
                        self._finish_scan(best, ref)

        elif self.state == "TRACK":
            pred = self._predict()
            hit = self._nearest(obs, pred, c.track_thr, gate=self._gate(self.last_seen))
            if hit:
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
                        p = plate_reader(d)
                        if p:
                            self.reads[p] += 1
                            best, n = self.reads.most_common(1)[0]
                            self.scan.update(progress=min(1.0, n / c.plate_reads), plate=best)
                            if n >= c.plate_reads:
                                self._finish_reverify(best, g)

        elif self.state == "REACQUIRE" and self.target:
            pred = self._predict()
            cands = [o for o in obs if o[0] >= c.thr and not self._is_cleared(o[1]) and not self._being_checked(o[1])]
            hit = self._nearest(cands, pred, c.thr, gate=c.gate * 4) if cands else None
            if hit:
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
                    self.target.update(pos=hit[1], t=self.t, tracker=self.id)
                    self.last_seen = self.t
                    self._set("TRACK")
                    self._last_track_pub = -1e9

    def _gate(self, last_seen):
        age = self.t - (last_seen if last_seen is not None else self.t)
        return min(self.cfg.gate, 5.0 + 12.0 * age)          # tight right after a sighting

    @staticmethod
    def _vel(old, new, dt, prev):
        if dt <= 1e-3 or dt > 3:
            return prev
        v = ((new[0] - old[0]) / dt, (new[1] - old[1]) / dt)
        return (0.6 * prev[0] + 0.4 * v[0], 0.6 * prev[1] + 0.4 * v[1])

    def _extrap(self, ref, cap=4.0):
        age = min(cap, max(0.0, self.t - ref.get("t", self.t)))
        v = ref.get("vel", (0, 0))
        return (ref["pos"][0] + v[0] * age, ref["pos"][1] + v[1] * age)

    def _being_checked(self, g):
        for k, ch in self.checks.items():
            age = self.t - ch["t"]
            if age < self.cfg.check_hold and k in self.live_peers() and dist(g, self._extrap(ch, cap=age)) < 10 + 1.5 * age:
                return True
        return False

    def _is_cleared(self, g):
        for r in self.rejected:
            age = self.t - r["t"]
            if age < self.cfg.reject_track and dist(g, self._extrap(r, cap=age)) < 10 + 1.5 * age:
                return True
        return False

    @staticmethod
    def _nearest(obs, p, thr, gate):
        good = [(dist(o[1], p), o) for o in obs if o[0] >= thr and dist(o[1], p) < gate]
        return min(good, key=lambda x: x[0])[1] if good else None

    def _predict(self):
        return self._extrap(self.target)

    # ------------------------------------------------------------------ support roles
    def next_junctions(self, p, v, k=2):
        if not self.junctions:
            return []
        sp = math.hypot(*v)
        out = []
        for j in self.junctions:
            d = dist(p, j)
            if d < 10 or d > 220:
                continue
            if sp > 1.5:
                cos = ((j[0] - p[0]) * v[0] + (j[1] - p[1]) * v[1]) / (d * sp)
                if cos < 0.6:
                    continue
            out.append((d, j))
        return [j for _, j in sorted(out)[:k]]

    def _support_slot(self):
        """Pick relay / intercept / ring position from the swarm's shared picture."""
        c, tg = self.cfg, self.target
        p, v = self._predict(), tg.get("vel", (0, 0))
        team = sorted([k for k, pv in self.live_peers(("OVERWATCH",)).items()] + [self.id])
        rank = team.index(self.id)
        # 1) radio relays between base and target, if the target is out of range of the base
        relays = []
        if math.isfinite(c.radio_range):
            d = dist(self.base, p)
            n_rel = min(len(team), max(0, math.ceil(d / (c.relay_margin * c.radio_range)) - 1))
            relays = [(self.base[0] + (p[0] - self.base[0]) * k / (n_rel + 1),
                       self.base[1] + (p[1] - self.base[1]) * k / (n_rel + 1)) for k in range(1, n_rel + 1)]
        if rank < len(relays):
            self.role = "relay"
            return relays[rank], c.overwatch_alt
        rank -= len(relays)
        # 2) interceptors over the junctions the target is heading for
        js = self.next_junctions(p, v, k=2) if c.intercept else []
        if rank < len(js):
            self.role = "intercept"
            return js[rank], c.overwatch_alt
        rank -= len(js)
        # 3) ring
        self.role = "ring"
        ang = rank * 2 * math.pi / 3 + 0.5
        return (p[0] + c.overwatch_radius * math.cos(ang), p[1] + c.overwatch_radius * math.sin(ang)), c.overwatch_alt

    # ------------------------------------------------------------------ motion
    def move(self, dt):
        if self.state == "DEAD":
            return self.pose()
        c = self.cfg
        goal, alt = self.pos, c.search_alt
        if self.state != "OVERWATCH":
            self.role = ""
        if self.state == "SEARCH" and self.my_cell is not None:
            goal = self.cells[self.my_cell]
            if dist(self.pos, goal) < 4:
                self.searched.add(self.my_cell)
                self._pub("CELL_DONE", cell=self.my_cell)
                self.my_cell = None
        elif self.state == "VERIFY" and self.goal:
            goal = self.goal
        elif self.state in ("CONFIRM", "IDCHECK") and self.goal:
            ref = self.cands.get(self.confirm_cid) if self.state == "CONFIRM" else self.idcheck
            goal = self._extrap(ref, cap=1.0) if ref else self.goal
            done = self.scan and self.scan.get("result") == "MATCH"
            alt = c.track_alt if done else self._scan_alt()
        elif self.state == "TRACK" and self.target:
            p, v = self._predict(), self.target.get("vel", (0, 0))
            goal, alt = (p[0] + v[0] * 0.5, p[1] + v[1] * 0.5), (c.scan_alt if self.reverify else c.track_alt)
        elif self.state == "REACQUIRE" and self.target and self.target.get("pos"):
            p, v = self._predict(), self.target.get("vel", (0, 0))
            team = sorted(list(self.live_peers(("REACQUIRE",)).keys()) + [self.id])
            rank = team.index(self.id)
            js = self.next_junctions(self.target["pos"], v, k=2) if c.intercept else []
            if 1 <= rank <= len(js):
                goal = js[rank - 1]
            else:
                # spiral that covers the whole disc the car could have reached since it was lost
                since = self.target.get("lost_since") or self.role_t
                r_max = min(max(20.0, 8.0 * (self.t - since)), 160.0)
                el = self.t - self.role_t
                frac = ((el / 40.0) + self.idx * 0.27) % 1.0
                r = max(8.0, r_max * frac)
                k = el * c.speed / max(r, 15.0) + self.idx * math.pi / 2
                goal = (p[0] + r * math.cos(k), p[1] + r * math.sin(k))
        elif self.state == "OVERWATCH" and self.target and self.target.get("pos"):
            goal, alt = self._support_slot()
        elif self.state in ("RTB", "CHARGING"):
            goal = self.pad
            alt = 0.0 if dist(self.pos, self.pad) < 3 else c.search_alt

        dx, dy = goal[0] - self.x, goal[1] - self.y
        d = math.hypot(dx, dy)
        if d > 1e-3:
            k = min(1.0, c.speed * dt / d)
            self.x, self.y = self.x + dx * k, self.y + dy * k
            if d > 2:
                self.yaw = math.degrees(math.atan2(dy, dx))
        vz = c.scan_climb if (self.state in ("CONFIRM", "IDCHECK") or self.reverify) else c.climb
        self.z += max(-vz * dt, min(vz * dt, alt - self.z))
        if c.gps_sigma > 0:                                  # Ornstein-Uhlenbeck GPS drift
            a = dt / c.gps_tau
            for i in (0, 1):
                self.gps_err[i] += -a * self.gps_err[i] + c.gps_sigma * math.sqrt(2 * a) * self._gps_rng.gauss(0, 1)
        if self.state == "CHARGING":
            self.battery = min(100.0, self.battery + c.charge_rate * dt)
        else:
            self.battery = max(0.0, self.battery - c.battery_drain * dt)
        return self.pose()
