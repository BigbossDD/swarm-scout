"""The ground station: a passive radio node at the base.

It only listens (no relaying), so it knows only what reaches it through the radio mesh.
It keeps the operator's picture - candidates and the live target track - writes every
message to events.jsonl, and adds the interesting ones to the mission log.
"""
import json
from collections import Counter

from agents.geometry import dist
from comms import QUIET, RadioClient

TRACK_FRESH = 2.0            # s a TRACK report is extrapolated before the ground considers it stale


def describe(msg):
    """One-line, human-readable form of a message for the mission log (None for chatty types)."""
    typ = msg["type"]
    if typ in QUIET:
        return None
    parts = []
    if msg.get("cid"): parts.append(msg["cid"].split("-")[-1])
    if typ == "AWARD": parts.append(f"{msg['kind']} -> {msg['winner']}")
    if typ == "LOCK": parts.append(f"tracker {msg['tracker']}")
    if msg.get("plate"): parts.append(f"plate {msg['plate']}")
    if typ == "REJECT" and msg.get("reason"):
        parts.append(f"({msg['reason'].replace('plate ', '').replace(' is not the target', ' != target')})")
    if typ == "HANDOFF": parts.append(msg.get("reason", ""))
    return f"{msg['t']:6.1f} {msg['from']}: {typ} " + " ".join(parts)


class GroundStation:
    def __init__(self, bus, base, radio, args, clock, metrics, log, events_file):
        self.radio = RadioClient(bus.client("ground"), lambda: base, radio, relay=False, loss=args.pkt_loss,
                                 delay=tuple(args.delay), now_fn=lambda: clock[0], seed=args.seed)
        self.m, self.log, self.ev_f = metrics, log, events_file
        self.cands = {}                      # cid -> {"pos", "status": open / rejected / locked}
        self.track = None                    # (pos, t, vel) of the newest TRACK report
        self.target_est = None               # what the operator's map shows
        self.lost_at = None
        self.msg_count = Counter()

    def receive(self, t, gt):
        """Process everything that reached the base this tick. gt is used only for scoring re-acquisitions."""
        m = self.m
        for msg in self.radio.receive():
            self.msg_count[msg["type"]] += 1
            self.ev_f.write(json.dumps(msg) + "\n")
            typ = msg["type"]
            if typ == "CANDIDATE":
                m["candidates"] += 1
                m["t_first_cand"] = m["t_first_cand"] or round(msg["t"], 1)
                self.cands[msg["cid"]] = {"pos": tuple(msg["pos"]), "status": "open"}
            elif typ == "CAND_UPDATE" and msg["cid"] in self.cands:
                self.cands[msg["cid"]]["pos"] = tuple(msg["pos"])
            elif typ == "REJECT":
                m["rejects"] += 1
                m["plate_rejects"] += bool(msg.get("plate"))
                if msg.get("cid") in self.cands:
                    self.cands[msg["cid"]]["status"] = "rejected"
            elif typ == "LOCK" and msg.get("cid") in self.cands:
                self.cands[msg["cid"]]["status"] = "locked"
            elif typ == "TRACK" and (self.track is None or msg["t"] >= self.track[1]):
                self.track = (tuple(msg["pos"]), msg["t"], tuple(msg.get("vel", (0, 0))))
                self.target_est = tuple(msg["pos"])
                if msg["from"] != m["tracker"]:
                    m["tracker"] = msg["from"]
                    self.log(f"{msg['t']:6.1f} {msg['from']}: now TRACKING")
                if self.lost_at is not None and dist(msg["pos"], gt) < 10:
                    m["reacquire_s"].append(round(t - self.lost_at, 1)); self.lost_at = None
            elif typ == "HANDOFF":
                m["losses"] += 1
                self.lost_at = self.lost_at or t
            if typ in ("LOCK", "TRACK") and m["ground_aware_t"] is None:
                m["ground_aware_t"] = round(t, 1)
                self.log(f"{t:6.1f} GROUND: target position received")
            line = describe(msg)
            if line:
                self.log(line)

    def estimate(self, t):
        """The target position the ground would hand over right now (extrapolated), or None if stale."""
        if self.track and t - self.track[1] < TRACK_FRESH:
            age = t - self.track[1]
            (x, y), (vx, vy) = self.track[0], self.track[2]
            self.target_est = (x + vx * age, y + vy * age)
            return self.target_est
        return None

    def close(self):
        self.radio.close()
