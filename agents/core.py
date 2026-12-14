"""AgentCore: the state, bookkeeping and per-step skeleton every drone shares.

Each step the simulator calls, in this order:
    perceive(t, dets, plate_reader)   what my camera saw  -> _perceive_<state>(obs, plate_reader)
    think(t)                          read radio, heartbeat, auctions, decide -> _decide_<state>()
    move(dt)                          fly towards _goal_<state>(), GPS drift, battery

Behaviour mixins (search.py, verification.py, tracking.py, support.py, energy.py) add the
per-state handlers. A state with no handler simply does nothing in that phase, so a new
state is added by writing its _perceive_/_decide_/_goal_ methods in a mixin.
"""
import math
import random
from collections import Counter

from .config import GROUNDED
from .estimation import target_score
from .geometry import pixel_to_ground


class AgentCore:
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
        self.peers = {}                                     # peer id -> last heartbeat
        # search
        self.searched, self.claims, self.my_cell = set(), {}, None
        # candidates and verification
        self.cands, self.rejected, self.cleared_plates = {}, [], set()
        self.own_cid = self.confirm_cid = None
        self.checks = {}                                    # peer -> CHECKING claim on a car
        self.reads, self.scan = Counter(), None             # plate reads; scan status for the HUD
        self.idcheck = None
        self._pending_lock = None                           # (t, cid, pos, plate) after a match, until LOCK is heard
        self._check_pub = -1e9
        # target and tracking
        self.target = None
        self.lock_info = None                               # (t, pos) of the first LOCK this drone knew of
        self.last_seen = None
        self.handing_off, self.taking_over = False, False
        self.reverify, self.ambiguous_t, self._reverify_done = False, -1e9, -1e9
        self.amb_pos = None
        # motion
        self.goal, self.role_t, self.station_t = None, 0.0, None
        self.gps_err = [0.0, 0.0]
        self._gps_rng = random.Random(1000 + idx)
        # communication
        self.auctions, self.retry_at = {}, {}
        self._last_hb = self._last_track_pub = -1e9
        self._n = 0
        # diagnostics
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
        """Peers heard from recently that are airborne (optionally only those in `states`)."""
        out = {k: v for k, v in self.peers.items()
               if self.t - v["t"] <= self.cfg.hb_timeout and v["state"] not in GROUNDED}
        return {k: v for k, v in out.items() if v["state"] in states} if states else out

    def _log(self, text):
        self.events.append((self.t, text)); self.events = self.events[-6:]

    def _set(self, state, goal=None):
        """Change state; clears the per-state flags that must not leak into the next state."""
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

    def _handler(self, prefix):
        """Per-state handler, e.g. _decide_track for state TRACK (None if the state has none)."""
        return getattr(self, f"{prefix}_{self.state.lower()}", None)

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
                "searched": sorted(self.searched), "target": tg, "lock_info": self.lock_info,
                "stats": dict(self.stats), "relayed": relayed, "t": self.t, "pad": self.pad,
                "reverify": self.reverify, "scan_target_pos": self.scan_target(), "events": list(self.events)}

    # ------------------------------------------------------------------ step 1: perceive
    def perceive(self, t, dets, plate_reader=None):
        """dets: this drone's Perception output. plate_reader(det) -> plate str or None
        (simulated close-range plate reader; only works when the car is near)."""
        if self.state in GROUNDED:
            return
        self.t = t
        obs = self._observations(dets)
        if not obs:
            return
        handler = self._handler("_perceive")
        if handler:
            handler(obs, plate_reader)

    def _observations(self, dets):
        """[(score, ground_pos, det)] for every detection that projects onto the ground."""
        c, obs = self.cfg, []
        for d in dets:
            x0, y0, x1, y1 = d["box"]
            g = pixel_to_ground((x0 + x1) / 2, (y0 + y1) / 2, self.pose(), c.width, c.height, c.fov, c.ground_z)
            if g is None:
                continue
            obs.append((target_score(d, self.query), g, d))
        return obs

    # ------------------------------------------------------------------ step 2: think
    def think(self, t):
        if self.state == "DEAD":
            return
        self.t = t
        for m in self.bus.receive():
            getattr(self, f"_on_{m['type']}", lambda _m: None)(m)
        if t - self._last_hb >= self.cfg.hb_period:
            self._last_hb = t
            self._heartbeat()
        self._run_auctions()
        self._decide()

    def _heartbeat(self):
        tgt = None
        if self.target and self.target.get("pos"):
            tg = self.target
            tgt = {"pos": [round(v, 1) for v in tg["pos"]], "vel": [round(v, 2) for v in tg.get("vel", (0, 0))],
                   "t": round(tg.get("t", self.t), 2), "tracker": tg.get("tracker"), "plate": tg.get("plate"),
                   "cid": tg.get("cid"), "lost_since": tg.get("lost_since")}
        self._pub("HEARTBEAT", pos=[round(self.x, 1), round(self.y, 1), round(self.z, 1)],
                  state=self.state, role=self.role, battery=round(self.battery, 1), tgt=tgt)

    def _decide(self):
        if self._resolve_pending_lock():                   # verification.py
            return
        if self._check_battery():                          # energy.py
            return
        handler = self._handler("_decide")
        if handler:
            handler()

    # hooks the behaviour mixins override
    def _resolve_pending_lock(self):
        return False

    def _check_battery(self):
        return False

    def _run_auctions(self):
        pass

    # ------------------------------------------------------------------ step 3: move
    def move(self, dt):
        if self.state == "DEAD":
            return self.pose()
        c = self.cfg
        goal, alt = self.pos, c.search_alt
        if self.state != "OVERWATCH":
            self.role = ""
        handler = self._handler("_goal")
        chosen = handler() if handler else None
        if chosen is not None:
            goal, alt = chosen
        self._fly_towards(goal, alt, dt)
        self._drift_gps(dt)
        self._update_battery(dt)                            # energy.py
        return self.pose()

    def _fly_towards(self, goal, alt, dt):
        c = self.cfg
        dx, dy = goal[0] - self.x, goal[1] - self.y
        d = math.hypot(dx, dy)
        if d > 1e-3:
            k = min(1.0, c.speed * dt / d)
            self.x, self.y = self.x + dx * k, self.y + dy * k
            if d > 2:
                self.yaw = math.degrees(math.atan2(dy, dx))
        vz = c.scan_climb if (self.state in ("CONFIRM", "IDCHECK") or self.reverify) else c.climb
        self.z += max(-vz * dt, min(vz * dt, alt - self.z))

    def _drift_gps(self, dt):
        """Ornstein-Uhlenbeck GPS error: the drone's believed position wanders around the true one."""
        c = self.cfg
        if c.gps_sigma > 0:
            a = dt / c.gps_tau
            for i in (0, 1):
                self.gps_err[i] += -a * self.gps_err[i] + c.gps_sigma * math.sqrt(2 * a) * self._gps_rng.gauss(0, 1)

    def _update_battery(self, dt):
        pass
