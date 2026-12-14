"""Verification: turning a sighting into a confirmed LOCK.

    VERIFY   the reporter keeps its candidate in view and auctions the check to a peer
    CONFIRM  the auction winner drops to scan_alt, needs cfg.plate_reads consistent plate reads,
             then CONFIRMs (plate matches) or REJECTs (decoy) the car
    IDCHECK  same close-range check on a car found while re-acquiring (see tracking.py)

A match ends in _lock(): LOCK names the tracker, everyone else goes to OVERWATCH.
"""
from collections import Counter

from .config import AIRBORNE_SUPPORT
from .geometry import dist

PENDING_LOCK_WAIT = 3.0      # s the confirmer waits for the reporter's LOCK before locking itself


class VerificationBehavior:
    # ------------------------------------------------------------------ VERIFY (reporter)
    def _decide_verify(self):
        c = self.cfg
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

    def _perceive_verify(self, obs, plate_reader):
        c = self.cfg
        cand = self.cands.get(self.own_cid)
        hit = self._nearest(obs, cand["pos"], c.track_thr, gate=self._gate(self.last_seen))
        if hit:
            g = hit[1]
            cand["vel"] = self._vel(cand["pos"], g, self.t - cand["t"], cand["vel"])
            cand.update(pos=g, t=self.t)
            self.last_seen, self.goal = self.t, g
            self._pub("CAND_UPDATE", cid=self.own_cid, pos=list(g), vel=list(cand["vel"]))

    def _goal_verify(self):
        return (self.goal, self.cfg.search_alt) if self.goal else None

    # ------------------------------------------------------------------ CONFIRM / IDCHECK (close-range check)
    def _check_ref(self):
        """The car being checked: the auctioned candidate (CONFIRM) or the re-acquire hit (IDCHECK)."""
        return self.cands.get(self.confirm_cid) if self.state == "CONFIRM" else self.idcheck

    def _scan_alt(self):
        return self.cfg.scan_alt if self.cfg.plate_check else self.cfg.confirm_alt

    def _start_confirm(self, cid, pos):
        self._set("CONFIRM", goal=tuple(pos))
        self.confirm_cid, self.reads = cid, Counter()
        self.last_seen = self.t
        self.scan = {"progress": 0.0, "plate": None, "result": None}

    def _decide_confirm(self):
        c = self.cfg
        ref = self._check_ref()
        if self.state == "IDCHECK" and ref and self.t - self._check_pub > 2.0:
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

    _decide_idcheck = _decide_confirm

    def _perceive_confirm(self, obs, plate_reader):
        c = self.cfg
        ref = self._check_ref()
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
            plate = self._read_plate(plate_reader, d)
            if plate:
                self._finish_scan(plate, ref)

    _perceive_idcheck = _perceive_confirm

    def _goal_confirm(self):
        if not self.goal:
            return None
        ref = self._check_ref()
        goal = self._extrap(ref, cap=1.0) if ref else self.goal
        done = self.scan and self.scan.get("result") == "MATCH"
        return goal, (self.cfg.track_alt if done else self._scan_alt())

    _goal_idcheck = _goal_confirm

    def _read_plate(self, plate_reader, d):
        """Feed one plate read into the vote; returns the plate once cfg.plate_reads agree, else None."""
        p = plate_reader(d)
        if not p:
            return None
        self.reads[p] += 1
        best, n = self.reads.most_common(1)[0]
        self.scan.update(progress=min(1.0, n / self.cfg.plate_reads), plate=best)
        return best if n >= self.cfg.plate_reads else None

    def _plate_matches(self, plate):
        if not self.cfg.plate_check:
            return plate is not None                       # appearance-only confirmation
        q = self.query.get("plate")
        return plate is not None and (q is None or plate == q)

    def _finish_scan(self, plate, ref, reason=""):
        """End of a close-range check (CONFIRM or IDCHECK). plate=None means failed."""
        match = self._plate_matches(plate)
        if self.scan is not None:
            self.scan.update(plate=plate, result="MATCH" if match else "NO MATCH", done_t=self.t)
        self.stats["plates_read"] += plate is not None
        if self.state == "CONFIRM":
            self._finish_confirm(plate, ref, match, reason)
        else:
            self._finish_idcheck(plate, ref, match)        # tracking.py

    def _finish_confirm(self, plate, ref, match, reason):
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

    # ------------------------------------------------------------------ LOCK
    def _lock(self, cid, pos, tracker, plate=None):
        if cid in self.cands:
            self.cands[cid]["status"] = "locked"
        self._pub("LOCK", cid=cid, pos=list(pos), tracker=tracker, plate=plate)
        self._log(f"LOCK {cid}, tracker {tracker}")
        self._on_LOCK({"cid": cid, "pos": pos, "tracker": tracker, "plate": plate, "t": self.t, "from": self.id})

    def _resolve_pending_lock(self):
        """After my plate match, the reporter should LOCK. If that never arrives, lock it myself."""
        pl = self._pending_lock
        if pl is None:
            return False
        if self.target is not None:
            self._pending_lock = None
        elif self.t - pl[0] > PENDING_LOCK_WAIT:                 # CONFIRM or LOCK lost: lock it myself
            self._log("no LOCK heard after my match -> locking")
            self._pending_lock = None
            self._lock(pl[1], pl[2], tracker=self.id, plate=pl[3])
            return True
        return False
