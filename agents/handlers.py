"""Radio message handlers: one _on_<TYPE> method per message type (see comms/messages.py).

AgentCore.think() dispatches every received message to the matching handler; unknown types
are ignored. Handlers only update this drone's beliefs and may change its state.
"""
from .config import AIRBORNE_SUPPORT
from .geometry import dist


class MessageHandlers:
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

    # ------------------------------------------------------------------ search
    def _on_CLAIM(self, m):
        self.claims[m["cell"]] = (m["from"], m["t"])
        if self.my_cell == m["cell"] and m["from"] < self.id and self.state == "SEARCH":
            self.my_cell = None

    def _on_CELL_DONE(self, m):
        self.searched.add(m["cell"])
        if self.my_cell == m["cell"]:
            self.my_cell = None

    # ------------------------------------------------------------------ candidates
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

    # ------------------------------------------------------------------ auctions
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

    # ------------------------------------------------------------------ verification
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

    # ------------------------------------------------------------------ tracking
    def _on_LOCK(self, m):
        if self.lock_info is None:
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
