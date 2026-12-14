"""Batteries: drain in flight, return to base (RTB) when low, recharge on the pad, relaunch.

A tracker below cfg.battery_handoff auctions its job first (tracking.py); below
cfg.battery_rtb any drone hands off and flies home.
"""
from .geometry import dist


class EnergyBehavior:
    def _check_battery(self):
        """Low battery overrides every other decision: hand off and return to base."""
        if self.state not in ("RTB", "CHARGING", "DEAD") and self.battery < self.cfg.battery_rtb:
            if self.state == "TRACK":
                self._handoff_lost()
            self._log("battery low, RTB")
            self.role = ""
            self._set("RTB", goal=self.pad)
            return True
        return False

    def _decide_rtb(self):
        if dist(self.pos, self.pad) < 2 and self.z < 1:
            self._log("landed, charging")
            self.stats["charges"] += 1
            self._set("CHARGING")

    def _decide_charging(self):
        if self.battery >= self.cfg.relaunch_at:
            self._log("relaunch")
            self._set("OVERWATCH" if self.target else "SEARCH")

    def _goal_rtb(self):
        alt = 0.0 if dist(self.pos, self.pad) < 3 else self.cfg.search_alt
        return self.pad, alt

    _goal_charging = _goal_rtb

    def _update_battery(self, dt):
        c = self.cfg
        if self.state == "CHARGING":
            self.battery = min(100.0, self.battery + c.charge_rate * dt)
        else:
            self.battery = max(0.0, self.battery - c.battery_drain * dt)
