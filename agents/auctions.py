"""Contract-net auctions: a drone sells a job (verify a candidate, take over tracking),
peers bid their cost, and the auctioneer awards it to the cheapest bid.

    seller:  _auction(kind, pos)  -> AUCTION ... wait auction_window ... -> AWARD (or retry later)
    bidders: _on_AUCTION -> _bid_cost() -> BID      (handlers.py)
    winner:  _on_AWARD   -> starts the job          (handlers.py)
"""
from .config import AIRBORNE_SUPPORT
from .geometry import dist

STATE_COST = {"SEARCH": 0, "OVERWATCH": 5, "REACQUIRE": 10}     # how much a drone's current job is worth
RELAY_COST = 40                                                  # pulling a relay breaks the radio chain
RETRY_AFTER = {"verify": 3.0, "handoff": 5.0}                    # s before re-selling a job nobody bid on


class AuctionMixin:
    def _auction(self, kind, pos, **extra):
        aid = self._uid("a")
        self.auctions[aid] = {"kind": kind, "pos": pos, "deadline": self.t + self.cfg.auction_window,
                              "bids": {}, "open": True, **extra}
        self._pub("AUCTION", aid=aid, kind=kind, pos=list(pos))
        self.stats["auctions"] += 1
        return aid

    def _bid_cost(self, kind, pos):
        """My cost for a job at pos, or None if I can't take it (busy, grounded, low battery)."""
        c = self.cfg
        if self.state not in AIRBORNE_SUPPORT or self.target is not None and kind == "verify":
            return None
        need = c.battery_rtb + (25 if kind == "verify" else c.battery_handoff - c.battery_rtb + 15)
        if self.battery < need:
            return None
        cost = dist(self.pos, pos) / c.speed + 0.3 * (100 - self.battery)
        cost += STATE_COST[self.state]
        if self.role == "relay":
            cost += RELAY_COST
        return cost

    def _run_auctions(self):
        """Close my auctions whose bidding window has passed and announce the winners."""
        for aid, a in list(self.auctions.items()):
            if not a["open"] or self.t < a["deadline"]:
                continue
            a["open"] = False
            if not a["bids"]:
                self.retry_at[a["kind"]] = self.t + RETRY_AFTER.get(a["kind"], 5.0)
                self._log(f"no bids for {a['kind']}")
                continue
            winner = min(a["bids"], key=a["bids"].get)
            self._pub("AWARD", aid=aid, kind=a["kind"], winner=winner, pos=list(a["pos"]), cid=a.get("cid"))
            if a["kind"] == "handoff" and self.state == "TRACK":
                self.handing_off = True
            self._log(f"{a['kind']} -> {winner} ({len(a['bids'])} bids)")
            if a["kind"] == "verify" and a.get("cid") in self.cands:
                self.cands[a["cid"]].update(confirmer=winner, award_t=self.t)
