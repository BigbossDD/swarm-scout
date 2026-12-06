"""
DroneAgent - one autonomous SwarmScout drone.

Each agent has its own camera + perception, its own bus client, and only knows what it
sees and what peers tell it (no shared memory, no central controller).

States
  SEARCH     sweep unclaimed grid cells at search altitude
  VERIFY     reported a candidate; keeps it in view and waits for a peer to confirm
  CONFIRM    flying to a peer's candidate to verify it from a second viewpoint (lower)
  TRACK      target locked; follows it at standoff altitude and broadcasts its position
  OVERWATCH  target locked by someone else; holds a ring slot around the target
  REACQUIRE  tracker lost the target / died; searches around its predicted position
  RTB        low battery: returning to base
  LANDED / DEAD

Decision rules (all decentralized)
  * cells: nearest unsearched cell not claimed by a live peer; same cell -> lower id wins
  * candidate: reporter asks the nearest available live peer to verify
  * lock: reporter's sighting + >= 1 independent CONFIRM (votes_needed, default 2)
  * tracker: the confirming drone (it is already low and on top of the target)
  * handoff: tracker picks the nearest overwatch peer; whoever re-detects becomes tracker
  * failure: a peer silent for hb_timeout is dead; its claims / roles are reassigned
"""
import math
from dataclasses import dataclass

from .geometry import dist, pixel_to_ground


@dataclass
class SwarmConfig:
    search_alt: float = 40.0
    confirm_alt: float = 25.0
    track_alt: float = 35.0
    overwatch_alt: float = 50.0
    overwatch_radius: float = 60.0
    speed: float = 15.0            # m/s
    climb: float = 4.0             # m/s
    cell: float = 60.0             # search cell size (camera footprint at 40 m is ~80 x 60 m)
    thr: float = 0.5               # target score to report / confirm
    track_thr: float = 0.3         # lower bar to keep an existing track
    gate: float = 20.0             # m: detection must be this close to the prediction
    votes_needed: int = 2          # drones that must see the target before LOCK
    confirm_window: float = 8.0    # s on station without a sighting -> REJECT
    confirm_timeout: float = 45.0  # s total for a confirmation -> REJECT
    verify_lost: float = 6.0       # s reporter can lose its candidate before dropping it
    reject_cooldown: float = 12.0  # s: ignore new candidates near a rejected one
    track_lost: float = 3.0        # s without seeing the target -> HANDOFF (lost)
    tracker_silent: float = 4.0    # s without TRACK messages -> tracker presumed gone
    hb_period: float = 1.0
    hb_timeout: float = 3.0
    track_pub: float = 0.5
    battery_drain: float = 0.25    # % per s
    battery_handoff: float = 25.0  # tracker hands off below this
    battery_rtb: float = 15.0      # anyone returns to base below this
    ground_z: float = 0.0
    width: int = 640
    height: int = 480
    fov: float = 90.0


class DroneAgent:
    def __init__(self, drone_id, idx, client, cfg, query, cells, base, battery=100.0):
        self.id, self.idx, self.bus, self.cfg, self.query = drone_id, idx, client, cfg, query
        self.cells = cells                          # list of (cx, cy) cell centers
        self.base = base
        self.x, self.y, self.z = base[0] + 6 * idx, base[1], cfg.search_alt
        self.yaw, self.pitch = 0.0, -90.0
        self.battery = battery
        self.state = "SEARCH"
        self.t = 0.0
        # knowledge
        self.peers = {}                             # id -> dict(pos, state, battery, t)
        self.searched, self.claims = set(), {}      # cell idx; cell idx -> (drone, t)
        self.my_cell = None
        self.cands = {}                             # cid -> dict
        self.rejected = []                          # (pos, t)
        self.target = None                          # dict(pos, vel, t, tracker, cid)
        self.goal = None
        self.role_t = 0.0                           # when the current role started
        self.last_seen = None                       # last time *I* saw my candidate/target
        self.station_t = None
        self.handoff_to = None
        self._last_hb = -1e9
        self._last_track_pub = -1e9
        self._cid_n = 0
        self.events = []                            # (t, text) for the HUD / logs

    # ------------------------------------------------------------------ utils
    @property
    def pos(self):
        return (self.x, self.y)

    def pose(self):
        return (self.x, self.y, self.z, self.yaw, self.pitch)

    def alive_peers(self):
        return {k: v for k, v in self.peers.items()
                if self.t - v["t"] <= self.cfg.hb_timeout and v["state"] not in ("DEAD", "LANDED", "RTB")}

    def _log(self, text):
        self.events.append((self.t, text))
        self.events = self.events[-6:]

    def _set(self, state, goal=None):
        if state != self.state:
            self._log(f"{self.state} -> {state}")
        self.state, self.goal, self.role_t = state, goal, self.t
        self.station_t = None

    def _pub(self, mtype, **kw):
        self.bus.publish(mtype, self.t, **kw)

    def kill(self):
        self.state = "DEAD"
        self.bus.close()

    # ------------------------------------------------------------------ messages
    def think(self, t):
        """Process messages and make decisions. Called once per sim tick."""
        if self.state in ("DEAD", "LANDED"):
            return
        self.t = t
        for m in self.bus.receive():
            getattr(self, f"_on_{m['type']}", lambda _m: None)(m)
        if t - self._last_hb >= self.cfg.hb_period:
            self._last_hb = t
            self._pub("HEARTBEAT", pos=[self.x, self.y, self.z], state=self.state, battery=round(self.battery, 1))
        self._decide()

    def _on_HEARTBEAT(self, m):
        self.peers[m["from"]] = {"pos": tuple(m["pos"][:2]), "state": m["state"], "battery": m["battery"], "t": m["t"]}

    def _on_CLAIM(self, m):
        self.claims[m["cell"]] = (m["from"], m["t"])
        if self.my_cell == m["cell"] and m["from"] < self.id and self.state == "SEARCH":
            self.my_cell = None                     # lower id wins the cell

    def _on_CELL_DONE(self, m):
        self.searched.add(m["cell"])
        if self.my_cell == m["cell"]:
            self.my_cell = None

    def _on_CANDIDATE(self, m):
        c = self.cands.setdefault(m["cid"], {"votes": set()})
        c.update(pos=tuple(m["pos"]), t=m["t"], by=m["from"], confirmer=m["confirmer"], status="open")
        c["votes"].add(m["from"])
        if self.target is not None:
            return
        if self.state == "VERIFY":
            own = self.cands.get(self.own_cid)
            if own and dist(own["pos"], c["pos"]) < self.cfg.gate and m["from"] < self.id:
                # same car reported by two drones at once: lower id's report wins, I vote for it
                own["status"] = "merged"
                self._start_confirm(m["cid"], c["pos"])
                self._pub("CONFIRM", cid=m["cid"], pos=list(own["pos"]))
                self.confirm_sent = True
            return
        if m["confirmer"] == self.id and self.state in ("SEARCH", "OVERWATCH"):
            self._log(f"asked to verify {m['cid']}")
            self._start_confirm(m["cid"], c["pos"])

    def _start_confirm(self, cid, pos):
        self._set("CONFIRM", goal=tuple(pos))
        self.confirm_cid, self.confirm_sent = cid, False

    def _on_CAND_UPDATE(self, m):
        c = self.cands.get(m["cid"])
        if c:
            c.update(pos=tuple(m["pos"]), t=m["t"])
            if self.state == "CONFIRM" and getattr(self, "confirm_cid", None) == m["cid"]:
                self.goal = tuple(m["pos"])

    def _on_CONFIRM(self, m):
        c = self.cands.get(m["cid"])
        if not c:
            return
        c["votes"].add(m["from"])
        if c.get("by") == self.id and self.target is None and len(c["votes"]) >= self.cfg.votes_needed:
            self._lock(m["cid"], tuple(m["pos"]), tracker=m["from"])

    def _on_REJECT(self, m):
        self.rejected = [(p, rt) for p, rt in self.rejected if self.t - rt < self.cfg.reject_cooldown]
        c = self.cands.get(m["cid"])
        if c:
            c["status"] = "rejected"
            self.rejected.append((c["pos"], self.t))
        if self.state == "VERIFY" and getattr(self, "own_cid", None) == m["cid"]:
            self._log(f"{m['cid']} rejected by {m['from']}")
            self._set("SEARCH")

    def _on_LOCK(self, m):
        self.target = {"pos": tuple(m["pos"]), "vel": (0.0, 0.0), "t": m["t"], "tracker": m["tracker"], "cid": m["cid"]}
        if m["tracker"] == self.id:
            self._log("I am tracker")
            self.last_seen = self.t
            self._set("TRACK")
        elif self.state not in ("RTB",):
            self._set("OVERWATCH")

    def _on_TRACK(self, m):
        if self.target is None:
            self.target = {"cid": m.get("cid")}
        if self.state == "TRACK" and m["from"] != self.id:
            if m["from"] < self.id:                 # two trackers: lower id keeps it
                self._set("OVERWATCH")
            else:
                return
        self.target.update(pos=tuple(m["pos"]), vel=tuple(m["vel"]), t=m["t"], tracker=m["from"])
        if self.state in ("REACQUIRE",):
            self._set("OVERWATCH")
        if self.handoff_to and m["from"] == self.handoff_to and self.state != "TRACK":
            self.handoff_to = None

    def _on_HANDOFF(self, m):
        if self.target is None:
            return
        self.target.update(pos=tuple(m["pos"]), vel=tuple(m["vel"]), t=m["t"], tracker=None)
        if (m.get("to") == self.id or m["reason"] == "lost") and self.state in ("OVERWATCH", "SEARCH", "REACQUIRE", "CONFIRM"):
            self._log(f"handoff from {m['from']} ({m['reason']})")
            self.last_seen = None
            self._set("REACQUIRE")

    # ------------------------------------------------------------------ decisions
    def _decide(self):
        c = self.cfg
        if self.state not in ("RTB", "DEAD", "LANDED") and self.battery < c.battery_rtb:
            if self.state == "TRACK":
                self._handoff("battery")
                if self.state == "TRACK":
                    self._handoff("lost")
            self._log("battery low, RTB")
            self._set("RTB", goal=self.base)
            return

        if self.state == "SEARCH":
            if self.target is not None:
                self._set("OVERWATCH"); return
            self._pick_cell()

        elif self.state == "VERIFY":
            cand = self.cands.get(self.own_cid)
            if self.last_seen is not None and self.t - self.last_seen > c.verify_lost:
                self._log("lost my candidate")
                self._drop_own_candidate()
                self._set("SEARCH"); return
            peers = self.alive_peers()
            free = [k for k, v in peers.items() if v["state"] in ("SEARCH", "OVERWATCH")]
            if cand and cand["confirmer"] not in peers and free:     # no / dead confirmer: ask again
                self._request_verify(self.own_cid, cand["pos"])
            elif cand and not peers and self.cfg.votes_needed <= 1:
                self._lock(self.own_cid, cand["pos"], tracker=self.id)

        elif self.state == "CONFIRM":
            cand = self.cands.get(self.confirm_cid)
            if cand is None or cand.get("status") != "open" or self.target is not None:
                self._set("OVERWATCH" if self.target else "SEARCH"); return
            if self.confirm_sent and cand.get("by") not in self.alive_peers():
                self._log("reporter gone, locking myself")      # its sighting + mine = 2 votes
                self._lock(self.confirm_cid, cand["pos"], tracker=self.id); return
            if self.station_t is None and dist(self.pos, cand["pos"]) < 10 and abs(self.z - c.confirm_alt) < 3:
                self.station_t = self.t
            timed_out = self.t - self.role_t > c.confirm_timeout
            no_show = self.station_t is not None and self.t - self.station_t > c.confirm_window
            if timed_out or no_show:
                self._log(f"reject {self.confirm_cid}")
                self._pub("REJECT", cid=self.confirm_cid)
                self._on_REJECT({"cid": self.confirm_cid, "from": self.id})
                self._set("SEARCH")

        elif self.state == "TRACK":
            if self.last_seen is not None and self.t - self.last_seen > c.track_lost:
                self._log("target lost")
                self._handoff("lost"); return
            if (self.battery < c.battery_handoff and not self.handoff_to
                    and self.t - getattr(self, "_no_successor_t", -1e9) > 5):
                self._handoff("battery")
                if self.state != "TRACK":
                    return
            if self.t - self._last_track_pub >= c.track_pub:
                self._last_track_pub = self.t
                self._pub("TRACK", cid=self.target.get("cid"), pos=list(self.target["pos"]),
                          vel=list(self.target["vel"]), conf=1.0)

        elif self.state in ("OVERWATCH", "REACQUIRE") and self.target:
            silent = self.t - self.target.get("t", self.t) > c.tracker_silent
            if self.state == "OVERWATCH" and silent:
                self._log("tracker silent -> reacquire")
                self._set("REACQUIRE")

        elif self.state == "RTB":
            if dist(self.pos, self.base) < 3:
                self._log("landed")
                self.state = "LANDED"
                self._pub("HEARTBEAT", pos=[self.x, self.y, 0], state="LANDED", battery=round(self.battery, 1))

    def _pick_cell(self):
        live = self.alive_peers()
        if self.my_cell is not None and self.my_cell not in self.searched:
            return
        free = [i for i in range(len(self.cells)) if i not in self.searched
                and not (i in self.claims and self.claims[i][0] in live and self.claims[i][0] != self.id
                         and self.t - self.claims[i][1] < 60)]
        if not free:
            if len(self.searched) >= len(self.cells):
                self.searched.clear()                 # full sweep without a find: start again
                self._log("sweep complete, restarting")
            return
        self.my_cell = min(free, key=lambda i: dist(self.pos, self.cells[i]))
        self.claims[self.my_cell] = (self.id, self.t)
        self._pub("CLAIM", cell=self.my_cell)

    def _request_verify(self, cid, pos):
        live = self.alive_peers()
        avail = {k: v for k, v in live.items() if v["state"] in ("SEARCH", "OVERWATCH")}
        confirmer = min(avail, key=lambda k: dist(avail[k]["pos"], pos)) if avail else None
        self.cands.setdefault(cid, {"votes": {self.id}})
        self.cands[cid].update(pos=pos, t=self.t, by=self.id, confirmer=confirmer, status="open")
        self._pub("CANDIDATE", cid=cid, pos=list(pos), confirmer=confirmer)
        self._log(f"candidate {cid} -> verify by {confirmer}")

    def _drop_own_candidate(self):
        cid = getattr(self, "own_cid", None)
        if cid and cid in self.cands and self.cands[cid].get("status") == "open":
            self._pub("REJECT", cid=cid)
            self._on_REJECT({"cid": cid, "from": self.id})

    def _lock(self, cid, pos, tracker):
        self.cands[cid]["status"] = "locked"
        self._pub("LOCK", cid=cid, pos=list(pos), tracker=tracker)
        self._log(f"LOCK {cid}, tracker {tracker}")
        self._on_LOCK({"cid": cid, "pos": pos, "tracker": tracker, "t": self.t, "from": self.id})

    def _handoff(self, reason):
        live = {k: v for k, v in self.alive_peers().items()
                if v["battery"] > self.cfg.battery_handoff + 15 and v["state"] in ("OVERWATCH", "SEARCH", "REACQUIRE")}
        to = min(live, key=lambda k: dist(live[k]["pos"], self.target["pos"])) if live else None
        if reason == "battery" and to is None:
            self._no_successor_t = self.t                 # nobody fit to take over: keep tracking
            return
        self.handoff_to = to
        self._pub("HANDOFF", reason=reason, to=to, pos=list(self.target["pos"]), vel=list(self.target["vel"]))
        self._log(f"handoff ({reason}) -> {to}")
        self.target["tracker"] = None
        if reason == "lost":
            self._set("REACQUIRE")
        else:
            self._set("OVERWATCH")

    # ------------------------------------------------------------------ perception
    def perceive(self, t, dets):
        """dets: Perception output for this drone's current frame."""
        if self.state in ("DEAD", "LANDED", "RTB"):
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
            obs.append((s, g))
        if not obs:
            return

        if self.state == "SEARCH":
            for s, g in sorted(obs, reverse=True):
                if s < c.thr:
                    break
                if any(dist(g, p) < c.gate and self.t - rt < c.reject_cooldown for p, rt in self.rejected):
                    continue
                open_c = [k for k, v in self.cands.items() if v.get("status") == "open" and dist(v["pos"], g) < c.gate]
                if open_c:                                  # already reported and being verified
                    continue
                self._cid_n += 1
                self.own_cid = f"{self.id}-c{self._cid_n}"
                self.last_seen = self.t
                self._set("VERIFY", goal=g)
                if c.votes_needed <= 1:                       # single-view mode (baseline)
                    self.cands[self.own_cid] = {"votes": {self.id}, "pos": g, "t": self.t, "by": self.id,
                                                "confirmer": None, "status": "open"}
                    self._lock(self.own_cid, g, tracker=self.id)
                else:
                    self._request_verify(self.own_cid, g)
                return

        elif self.state == "VERIFY":
            cand = self.cands.get(self.own_cid)
            best = self._best_near(obs, cand["pos"], c.track_thr)
            if best:
                self.last_seen, cand["pos"], self.goal = self.t, best, best
                self._pub("CAND_UPDATE", cid=self.own_cid, pos=list(best))

        elif self.state == "CONFIRM":
            cand = self.cands.get(self.confirm_cid)
            if cand and cand.get("status") == "open":
                best = self._best_near(obs, cand["pos"], c.track_thr, gate=c.gate * 1.5)
                if best:
                    self.goal = best                             # keep following it while descending
                on_station = abs(self.z - c.confirm_alt) < 3
                best = self._best_near(obs, cand["pos"], c.thr, gate=c.gate * 1.5) if on_station else None
                if best:
                    if not self.confirm_sent:
                        self._log(f"CONFIRM {self.confirm_cid}")
                        self._pub("CONFIRM", cid=self.confirm_cid, pos=list(best))
                        cand["votes"].add(self.id)
                        self.confirm_sent = True

        elif self.state in ("TRACK", "REACQUIRE"):
            if not self.target:
                return
            pred = self._predict()
            thr = c.track_thr if self.state == "TRACK" else c.thr
            if self.state == "TRACK":
                # adaptive gate: tight right after a sighting (prevents ID switches when a similar
                # car passes close by), widening with the time since the target was last seen
                age = self.t - (self.last_seen if self.last_seen is not None else self.t)
                gate = min(c.gate, 5.0 + 12.0 * age)
            else:
                gate = c.gate * 2.5
            best = self._best_near(obs, pred, thr, gate=gate)
            if best:
                old, ot = self.target.get("pos"), self.target.get("t", self.t)
                dt = max(self.t - ot, 1e-3)
                if old is not None and dt < 3:
                    v = ((best[0] - old[0]) / dt, (best[1] - old[1]) / dt)
                    pv = self.target.get("vel", (0, 0))
                    vel = (0.6 * pv[0] + 0.4 * v[0], 0.6 * pv[1] + 0.4 * v[1])
                else:
                    vel = (0.0, 0.0)
                self.target.update(pos=best, vel=vel, t=self.t, tracker=self.id)
                self.last_seen = self.t
                if self.state == "REACQUIRE":
                    self._log("reacquired -> TRACK")
                    self._set("TRACK")
                    self._last_track_pub = -1e9

    def _best_near(self, obs, p, thr, gate=None):
        """Detection above thr closest to the predicted position (closest beats highest score:
        a look-alike passing nearby must not steal the track)."""
        gate = gate or self.cfg.gate
        good = [(dist(g, p), g) for s, g in obs if s >= thr and dist(g, p) < gate]
        return min(good)[1] if good else None

    def _predict(self):
        tg = self.target
        age = max(0.0, self.t - tg.get("t", self.t))
        vx, vy = tg.get("vel", (0, 0))
        return (tg["pos"][0] + vx * min(age, 4), tg["pos"][1] + vy * min(age, 4))

    # ------------------------------------------------------------------ motion
    def move(self, dt):
        """Kinematic flight toward the goal for the current state. Returns the new pose."""
        if self.state in ("DEAD", "LANDED"):
            return self.pose()
        c = self.cfg
        goal, alt = self.pos, c.search_alt
        if self.state == "SEARCH" and self.my_cell is not None:
            goal = self.cells[self.my_cell]
            if dist(self.pos, goal) < 4:
                self.searched.add(self.my_cell)
                self._pub("CELL_DONE", cell=self.my_cell)
                self.my_cell = None
        elif self.state == "VERIFY" and self.goal:
            goal = self.goal
        elif self.state == "CONFIRM" and self.goal:
            goal, alt = self.goal, c.confirm_alt
        elif self.state in ("TRACK", "REACQUIRE") and self.target:
            p = self._predict()
            goal, alt = (p[0] + self.target.get("vel", (0, 0))[0] * 0.5, p[1] + self.target.get("vel", (0, 0))[1] * 0.5), c.track_alt
            if self.state == "REACQUIRE":
                alt = c.search_alt
                k = (self.t - self.role_t) * 0.4 + self.idx * 2.1     # widening spiral
                r = min(10 + 3 * (self.t - self.role_t), 60)
                goal = (p[0] + r * math.cos(k), p[1] + r * math.sin(k))
        elif self.state == "OVERWATCH" and self.target and self.target.get("pos"):
            p = self._predict()
            slot = self.idx * 2 * math.pi / 4
            goal, alt = (p[0] + c.overwatch_radius * math.cos(slot), p[1] + c.overwatch_radius * math.sin(slot)), c.overwatch_alt
        elif self.state == "RTB":
            goal, alt = self.base, c.search_alt

        dx, dy = goal[0] - self.x, goal[1] - self.y
        d = math.hypot(dx, dy)
        step = c.speed * dt
        if d > 1e-3:
            k = min(1.0, step / d)
            self.x, self.y = self.x + dx * k, self.y + dy * k
            if d > 2:
                self.yaw = math.degrees(math.atan2(dy, dx))
        dz = alt - self.z
        self.z += max(-c.climb * dt, min(c.climb * dt, dz))
        self.battery = max(0.0, self.battery - c.battery_drain * dt)
        return self.pose()
