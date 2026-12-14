"""The suspect: how the hijacked car drives, reacts to drones, and fights back.

    drives     Traffic Manager settings; faster and more aggressive as the mission goes on
    notices    a drone closer than ~22-32 m -> drives evasively for 15 s
    shoots     a drone below 15 m and within 20 m is brought down with probability shoot_rate per s
"""
import math

EVADE_FOR = 15.0             # s of evasive driving after noticing a drone
SHOOT_MAX_ALT, SHOOT_MAX_DIST = 15.0, 20.0


def _tm(tm, name, *a):
    try:
        getattr(tm, name)(*a)
    except Exception:
        pass


def set_target_driving(tm, target, evading, level=0.0):
    """level 0..1 = escalation over the mission (faster, more lane changes)."""
    base = -30 - 20 * level
    _tm(tm, "vehicle_percentage_speed_difference", target, base - 30 if evading else base)
    _tm(tm, "ignore_lights_percentage", target, 100 if evading else 60)
    _tm(tm, "ignore_signs_percentage", target, 100)
    _tm(tm, "auto_lane_change", target, True)
    lc = (30 if evading else 10) + 20 * level
    _tm(tm, "random_left_lanechange_percentage", target, lc)
    _tm(tm, "random_right_lanechange_percentage", target, lc)
    _tm(tm, "distance_to_leading_vehicle", target, 1.0 if evading else 2.5)


def airborne(agent):
    return agent.state not in ("DEAD", "CHARGING")


class Suspect:
    def __init__(self, tm, target, args, rng):
        self.tm, self.target, self.args, self.rng = tm, target, args, rng
        self.evade_until = -1.0
        if not args.no_evasive:
            set_target_driving(tm, target, evading=False)

    def escalation(self, t):
        """0 at the start, 1 at the deadline (unless --no-escalate)."""
        return 0.0 if self.args.no_escalate else min(1.0, t / self.args.deadline)

    def shoot(self, agents, tl, dt, on_shot):
        """Each low, close drone is brought down with probability shoot_rate per second."""
        rate = self.args.shoot_rate
        if rate <= 0:
            return
        for a in agents:
            if not airborne(a):
                continue
            tx, ty, tz = a.true_pose()[:3]
            if tz < SHOOT_MAX_ALT and math.hypot(tx - tl.x, ty - tl.y) < SHOOT_MAX_DIST \
                    and self.rng.random() < 1 - math.exp(-rate * dt):
                on_shot(a)

    def react(self, agents, tl, t, tick, level):
        """Evasive driving when a drone comes close. Returns True when the suspect has just noticed one."""
        if self.args.no_evasive:
            return False
        notice = 22 + 10 * level
        close = any(airborne(a) and math.dist(a.true_pose()[:3], (tl.x, tl.y, tl.z)) < notice for a in agents)
        if close and t > self.evade_until:
            set_target_driving(self.tm, self.target, evading=True, level=level)
            self.evade_until = t + EVADE_FOR
            return True
        if self.evade_until > 0 and t > self.evade_until and not close:
            set_target_driving(self.tm, self.target, evading=False, level=level)
            self.evade_until = -1.0
        elif tick % 300 == 0 and self.evade_until < 0:
            set_target_driving(self.tm, self.target, evading=False, level=level)     # escalation over time
        return False
