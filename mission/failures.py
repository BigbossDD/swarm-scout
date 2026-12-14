"""Failure injection (--kill): destroy one drone at a chosen moment to test recovery.

    tracker+20    the drone tracking the target, 20 s after the swarm locked
    drone_2@60    drone_2 at t = 60 s
"""


class FailureInjector:
    def __init__(self, spec, metrics, log):
        self.spec, self.m, self.log = spec.strip(), metrics, log

    def victim(self, agents, t):
        s, m = self.spec, self.m
        if not s or m["killed"] is not None:
            return None
        if s.startswith("tracker+"):
            if m["t_lock"] is not None and t >= m["t_lock"] + float(s[len("tracker+"):]):
                return next((a for a in agents if a.state == "TRACK"), None)
        elif "@" in s:
            name, at = s.split("@")
            if t >= float(at):
                return next((a for a in agents if a.id == name), None)
        return None

    def step(self, agents, t, on_kill):
        v = self.victim(agents, t)
        if v:
            on_kill(v)
            self.m["killed"] = f"{v.id}@{t:.1f}"
            self.log(f"{t:6.1f} >>> {v.id} destroyed (failure injection)")
