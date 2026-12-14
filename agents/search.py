"""SEARCH: sweep the district cell by cell and report possible matches.

Cells are shared without a leader: a drone CLAIMs the nearest unsearched cell that no live
peer holds (same cell -> lower id wins), flies to its centre, and announces CELL_DONE.
A car scoring >= cfg.thr becomes a CANDIDATE, and the drone switches to VERIFY.
"""
from .geometry import dist

CLAIM_EXPIRY = 60.0          # s after which a peer's claim on a cell is ignored


class SearchBehavior:
    def _decide_search(self):
        if self.target is not None:
            self._set("OVERWATCH"); return
        self._pick_cell()

    def _pick_cell(self):
        live = self.live_peers()
        if self.my_cell is not None and self.my_cell not in self.searched:
            return
        free = [i for i in range(len(self.cells)) if i not in self.searched
                and not (i in self.claims and self.claims[i][0] in live and self.claims[i][0] != self.id
                         and self.t - self.claims[i][1] < CLAIM_EXPIRY)]
        if not free:
            if len(self.searched) >= len(self.cells):
                self.searched.clear()
                self._log("sweep complete, restarting")
            return
        self.my_cell = min(free, key=lambda i: dist(self.pos, self.cells[i]))
        self.claims[self.my_cell] = (self.id, self.t)
        self._pub("CLAIM", cell=self.my_cell)

    def _perceive_search(self, obs, plate_reader):
        c = self.cfg
        for s, g, d in sorted(obs, key=lambda o: -o[0]):
            if s < c.thr:
                break
            if self._is_cleared(g) or self._being_checked(g):
                continue
            if any(v.get("status") == "open" and dist(v["pos"], g) < c.gate for v in self.cands.values()):
                continue
            self._report_candidate(g, s)
            return

    def _report_candidate(self, g, score):
        c = self.cfg
        self.own_cid = self._uid("c")
        self.last_seen = self.t
        self.cands[self.own_cid] = {"pos": g, "vel": (0.0, 0.0), "t": self.t, "by": self.id, "status": "open"}
        self._set("VERIFY", goal=g)
        self._pub("CANDIDATE", cid=self.own_cid, pos=list(g), score=round(score, 3))
        self.stats["candidates"] += 1
        if c.votes_needed <= 1 and not c.plate_check:
            self._lock(self.own_cid, g, tracker=self.id)     # single-view baseline

    def _goal_search(self):
        if self.my_cell is None:
            return None
        goal = self.cells[self.my_cell]
        if dist(self.pos, goal) < 4:
            self.searched.add(self.my_cell)
            self._pub("CELL_DONE", cell=self.my_cell)
            self.my_cell = None
        return goal, self.cfg.search_alt
