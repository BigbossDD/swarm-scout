"""OVERWATCH: drones that are not tracking support the tracker in one of three roles.

Every supporter computes the same ranking of the OVERWATCH team from heartbeats, so the
roles are split without negotiation:
    relay      hold a point on the base -> target line so the radio chain reaches the base
    intercept  wait over a junction the target is heading for
    ring       hold a slot on a ring around the target
"""
import math

from .geometry import dist

JUNCTION_MIN, JUNCTION_MAX = 10.0, 220.0     # m: junctions considered "next" for the target
HEADING_COS = 0.6                            # junction must be roughly ahead (cos of the angle)


def next_junctions(junctions, p, v, k=2):
    """The k nearest junctions ahead of a car at p moving with velocity v."""
    if not junctions:
        return []
    sp = math.hypot(*v)
    out = []
    for j in junctions:
        d = dist(p, j)
        if d < JUNCTION_MIN or d > JUNCTION_MAX:
            continue
        if sp > 1.5:
            cos = ((j[0] - p[0]) * v[0] + (j[1] - p[1]) * v[1]) / (d * sp)
            if cos < HEADING_COS:
                continue
        out.append((d, j))
    return [j for _, j in sorted(out)[:k]]


def relay_points(base, target, radio_range, margin, team_size):
    """Evenly spaced points on the base -> target line, enough to bridge the radio gap."""
    if not math.isfinite(radio_range):
        return []
    d = dist(base, target)
    n_rel = min(team_size, max(0, math.ceil(d / (margin * radio_range)) - 1))
    return [(base[0] + (target[0] - base[0]) * k / (n_rel + 1),
             base[1] + (target[1] - base[1]) * k / (n_rel + 1)) for k in range(1, n_rel + 1)]


class SupportBehavior:
    def next_junctions(self, p, v, k=2):
        return next_junctions(self.junctions, p, v, k)

    def _decide_overwatch(self):
        if self.target and self.t - self.target.get("t", self.t) > self.cfg.tracker_silent:
            self._log("tracker silent -> reacquire")
            self.target["lost_since"] = self.target.get("t", self.t)
            self._set("REACQUIRE")

    def _goal_overwatch(self):
        if self.target and self.target.get("pos"):
            return self._support_slot()
        return None

    def _support_slot(self):
        """Pick relay / intercept / ring position from the swarm's shared picture."""
        c, tg = self.cfg, self.target
        p, v = self._predict(), tg.get("vel", (0, 0))
        team = sorted([k for k, pv in self.live_peers(("OVERWATCH",)).items()] + [self.id])
        rank = team.index(self.id)
        # 1) radio relays between base and target, if the target is out of range of the base
        relays = relay_points(self.base, p, c.radio_range, c.relay_margin, len(team))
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
