"""Target estimation: data association, velocity smoothing, extrapolation.

Pure functions (easy to unit-test) plus a small mixin that applies them with the drone's
own clock and configuration.
"""
from .geometry import dist


# ----------------------------------------------------------------------------- pure functions
def smooth_velocity(old, new, dt, prev):
    """Exponentially smoothed velocity from two positions dt seconds apart (keeps prev if dt is odd)."""
    if dt <= 1e-3 or dt > 3:
        return prev
    v = ((new[0] - old[0]) / dt, (new[1] - old[1]) / dt)
    return (0.6 * prev[0] + 0.4 * v[0], 0.6 * prev[1] + 0.4 * v[1])


def extrapolate(ref, now, cap=4.0):
    """Where a car seen at ref['t'] with ref['vel'] is at time now (at most cap seconds ahead)."""
    age = min(cap, max(0.0, now - ref.get("t", now)))
    v = ref.get("vel", (0, 0))
    return (ref["pos"][0] + v[0] * age, ref["pos"][1] + v[1] * age)


def nearest(obs, p, thr, gate):
    """Closest observation (score, ground_pos, det) to p with score >= thr within gate metres."""
    good = [(dist(o[1], p), o) for o in obs if o[0] >= thr and dist(o[1], p) < gate]
    return min(good, key=lambda x: x[0])[1] if good else None


def sighting_gate(now, last_seen, max_gate):
    """Association gate that is tight right after a sighting and grows with time since."""
    age = now - (last_seen if last_seen is not None else now)
    return min(max_gate, 5.0 + 12.0 * age)


def target_score(det, query):
    """Appearance score of one detection: P(make) * P(color) * P(type)."""
    return det["make"].get(query["make"], 0) * det["color"].get(query["color"], 0) * det["type"].get(query["type"], 0)


# ----------------------------------------------------------------------------- mixin
class EstimationMixin:
    """Drone-side wrappers (use self.t, self.cfg, self.target, self.rejected, self.checks)."""

    def _gate(self, last_seen):
        return sighting_gate(self.t, last_seen, self.cfg.gate)

    _vel = staticmethod(smooth_velocity)
    _nearest = staticmethod(nearest)

    def _extrap(self, ref, cap=4.0):
        return extrapolate(ref, self.t, cap)

    def _predict(self):
        return self._extrap(self.target)

    def _being_checked(self, g):
        """Is a live peer already plate-checking the car at ground position g?"""
        for k, ch in self.checks.items():
            age = self.t - ch["t"]
            if age < self.cfg.check_hold and k in self.live_peers() and dist(g, self._extrap(ch, cap=age)) < 10 + 1.5 * age:
                return True
        return False

    def _is_cleared(self, g):
        """Was the car at g recently cleared (plate mismatch), so it should be ignored?"""
        for r in self.rejected:
            age = self.t - r["t"]
            if age < self.cfg.reject_track and dist(g, self._extrap(r, cap=age)) < 10 + 1.5 * age:
                return True
        return False
