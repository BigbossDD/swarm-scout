"""
Director's view for SwarmScout (used by mission/display.py): an extra (non-drone) camera with overlay graphics.

Views (switch with V; 1-4 pick the chase drone; A = auto chase):
  DRONES    the 2x2 grid of drone cameras (default mission view)
  CHASE     camera behind/above one drone (auto: the tracker, else a drone that is scanning)
  OVERVIEW  slow cinematic orbit above the district / the target

Overlays drawn on the spectator image from known 3D positions (no 3D drone model needed):
  quadcopter icon + label per drone, camera footprint on the ground, radio links,
  tracking line + target ring, plate-scan beam, ground-truth rings (G), base / charging pads.
"""
import math

import cv2
import numpy as np

from agents.geometry import dist, ground_to_pixel, pixel_to_ground

VIEWS = ["DRONES", "CHASE", "OVERVIEW"]


class Director:
    def __init__(self, width=960, height=720, fov=80.0, district=None, base=(0, 0), ground_z=0.0):
        self.w, self.h, self.fov = width, height, fov
        self.district, self.base, self.gz = district, base, ground_z
        self.view, self.chase_idx, self.auto = "DRONES", 0, True
        self.pose = None                                   # smoothed camera pose (x, y, z, yaw, pitch)
        self.t0 = None

    # ------------------------------------------------------------------ controls
    def key(self, k, n_drones):
        if k == ord("v"):
            self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
        elif ord("1") <= k <= ord("9") and k - ord("1") < n_drones:
            self.chase_idx, self.auto = k - ord("1"), False
            self.view = "CHASE"
        elif k == ord("a"):
            self.auto = True

    def chase_agent(self, agents):
        if self.auto:
            for pref in (("TRACK",), ("CONFIRM", "IDCHECK"), ("REACQUIRE", "VERIFY")):
                for a in agents:
                    if a.state in pref:
                        return a
            alive = [a for a in agents if a.state not in ("DEAD", "CHARGING")]
            return alive[0] if alive else agents[0]
        return agents[self.chase_idx]

    # ------------------------------------------------------------------ camera motion
    def target_pose(self, agents, target_est, t):
        if self.view == "CHASE":
            a = self.chase_agent(agents)
            x, y, z, yaw, _ = a.true_pose()
            r = math.radians(yaw)
            back, up = 28.0, 14.0
            return (x - back * math.cos(r), y - back * math.sin(r), z + up, yaw, -32.0)
        # OVERVIEW: orbit the target if known, else the district centre
        if target_est is not None:
            c, R, alt = target_est, 110.0, 85.0
        else:
            (x0, y0), (x1, y1) = self.district
            c, R, alt = ((x0 + x1) / 2, (y0 + y1) / 2), 170.0, 140.0
        if self.t0 is None:
            self.t0 = t
        ang = math.radians(25 + 3.0 * (t - self.t0))      # 3 deg / s
        px, py = c[0] - R * math.cos(ang), c[1] - R * math.sin(ang)
        yaw = math.degrees(math.atan2(c[1] - py, c[0] - px))
        pitch = -math.degrees(math.atan2(alt, R))
        return (px, py, alt + self.gz, yaw, pitch)

    def update(self, agents, target_est, t):
        goal = self.target_pose(agents, target_est, t)
        if self.pose is None:
            self.pose = goal
            return self.pose
        k = 0.15 if self.view == "CHASE" else 0.08
        x, y, z, yaw, pitch = self.pose
        dyaw = (goal[3] - yaw + 180) % 360 - 180
        self.pose = (x + k * (goal[0] - x), y + k * (goal[1] - y), z + k * (goal[2] - z),
                     yaw + k * dyaw, pitch + k * (goal[4] - pitch))
        return self.pose

    # ------------------------------------------------------------------ drawing
    def _p(self, x, y, z):
        uv = ground_to_pixel(x, y, self.pose, self.w, self.h, self.fov, z)
        if uv is None or not (-self.w < uv[0] < 2 * self.w and -self.h < uv[1] < 2 * self.h):
            return None
        return int(uv[0]), int(uv[1])

    def _line(self, img, a, b, col, th=1, dashed=False):
        pa, pb = self._p(*a), self._p(*b)
        if pa is None or pb is None:
            return
        if not dashed:
            cv2.line(img, pa, pb, col, th, cv2.LINE_AA)
            return
        n = max(2, int(math.dist(pa, pb) / 12))
        for i in range(0, n, 2):
            q0 = (int(pa[0] + (pb[0] - pa[0]) * i / n), int(pa[1] + (pb[1] - pa[1]) * i / n))
            q1 = (int(pa[0] + (pb[0] - pa[0]) * (i + 1) / n), int(pa[1] + (pb[1] - pa[1]) * (i + 1) / n))
            cv2.line(img, q0, q1, col, th, cv2.LINE_AA)

    def _ring(self, img, c, r, col, th=2, z=None):
        z = self.gz if z is None else z
        pts = [self._p(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 24)]
        pts = [p for p in pts if p is not None]
        if len(pts) > 3:
            cv2.polylines(img, [np.array(pts, np.int32)], True, col, th, cv2.LINE_AA)

    def _label(self, img, text, p, col, scale=0.5):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        x, y = p
        cv2.rectangle(img, (x - 2, y - th - 4), (x + tw + 2, y + 3), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)

    def _quad(self, img, a, col):
        """Quadcopter icon at the drone's true 3D position, oriented by its heading."""
        x, y, z, yaw, _ = a.true_pose()
        c = self._p(x, y, z)
        if c is None:
            return None
        f = self._p(x + 2 * math.cos(math.radians(yaw)), y + 2 * math.sin(math.radians(yaw)), z)
        heading = math.atan2(f[1] - c[1], f[0] - c[0]) if f else 0.0
        span = max(11.0, math.dist(c, f) if f else 11.0)          # keep it visible when far away
        dead = a.state == "DEAD"
        colr = (90, 90, 90) if dead else col
        rotors = []
        for k in range(4):
            ang = heading + math.pi / 4 + k * math.pi / 2
            rotors.append((int(c[0] + span * math.cos(ang)), int(c[1] + span * math.sin(ang))))
        cv2.line(img, rotors[0], rotors[2], colr, 2, cv2.LINE_AA)
        cv2.line(img, rotors[1], rotors[3], colr, 2, cv2.LINE_AA)
        for r in rotors:
            cv2.circle(img, r, max(4, int(span * 0.45)), colr, 2, cv2.LINE_AA)
        cv2.circle(img, c, max(3, int(span * 0.3)), colr, -1, cv2.LINE_AA)
        nose = (int(c[0] + span * 0.9 * math.cos(heading)), int(c[1] + span * 0.9 * math.sin(heading)))
        cv2.line(img, c, nose, (255, 255, 255), 2, cv2.LINE_AA)
        if dead:
            cv2.line(img, (c[0] - 12, c[1] - 12), (c[0] + 12, c[1] + 12), (0, 0, 255), 3)
            cv2.line(img, (c[0] - 12, c[1] + 12), (c[0] + 12, c[1] - 12), (0, 0, 255), 3)
        return c, int(span)

    def draw(self, frame, agents, colors, cfg, args, target_est, gts, radio, show_gt, tracker_id, scan_targets):
        img = frame.copy()
        ov = img.copy()
        # base / charging pads
        for a in agents:
            pc = self._p(a.pad[0], a.pad[1], self.gz)
            if pc:
                cv2.rectangle(ov, (pc[0] - 6, pc[1] - 6), (pc[0] + 6, pc[1] + 6), (0, 200, 255), 2)
        pb = self._p(self.base[0], self.base[1], self.gz)
        if pb:
            self._label(img, "BASE", (pb[0] - 20, pb[1] + 24), (0, 200, 255), 0.45)
        # camera footprints (filled, translucent)
        for a, col in zip(agents, colors):
            if a.state in ("DEAD", "CHARGING", "RTB"):
                continue
            tp = a.true_pose()
            corners = [pixel_to_ground(u, v, tp, args.width, args.height, args.fov, self.gz)
                       for u, v in ((0, 0), (args.width, 0), (args.width, args.height), (0, args.height))]
            if all(corners):
                pts = [self._p(cx, cy, self.gz) for cx, cy in corners]
                if all(pts):
                    cv2.fillPoly(ov, [np.array(pts, np.int32)], col)
                    for cx, cy in corners:
                        self._line(img, tp[:3], (cx, cy, self.gz), col, 1)
        img = cv2.addWeighted(ov, 0.22, img, 0.78, 0)
        # radio links
        if math.isfinite(radio):
            nodes = [((self.base[0], self.base[1], self.gz + 2), None)] + \
                    [(a.true_pose()[:3], a) for a in agents if a.state not in ("DEAD",)]
            for i in range(len(nodes)):
                for k in range(i + 1, len(nodes)):
                    if dist(nodes[i][0], nodes[k][0]) <= radio:
                        self._line(img, nodes[i][0], nodes[k][0], (120, 220, 120), 1, dashed=True)
        # ground truth rings
        if show_gt:
            for kind, p in gts:
                self._ring(img, p, 3.5 if kind == "target" else 3.0,
                           (255, 0, 255) if kind == "target" else (170, 110, 170), 2 if kind == "target" else 1)
        # target estimate + tracking line
        if target_est is not None:
            self._ring(img, target_est, 6.0, (0, 0, 255), 3)
            pe = self._p(target_est[0], target_est[1], self.gz)
            if pe:
                self._label(img, "TARGET", (pe[0] + 10, pe[1] - 10), (0, 0, 255), 0.55)
            for a in agents:
                if a.id == tracker_id and a.state == "TRACK":
                    self._line(img, a.true_pose()[:3], (target_est[0], target_est[1], self.gz), (0, 0, 255), 2, dashed=True)
        # plate-scan beams
        for a, col in zip(agents, colors):
            ref = scan_targets.get(a.id)
            if ref is None or a.scan is None:
                continue
            self._line(img, a.true_pose()[:3], (ref[0], ref[1], self.gz), (0, 230, 255), 3)
            pr = self._p(ref[0], ref[1], self.gz)
            if pr:
                res = a.scan.get("result")
                txt = f"PLATE {int(a.scan['progress'] * 100)}% {a.scan.get('plate') or ''} {res or ''}"
                self._label(img, txt, (pr[0] + 10, pr[1] + 22),
                            (0, 255, 0) if res == "MATCH" else (0, 0, 255) if res else (0, 230, 255), 0.5)
        # drones
        for a, col in zip(agents, colors):
            q = self._quad(img, a, col)
            if q:
                c, span = q
                role = f"/{a.role}" if a.role else ""
                self._label(img, f"{a.id[-1]} {a.state}{role} {a.z:.0f}m {a.battery:.0f}%",
                            (c[0] + span + 6, c[1] - span), col if a.state != "DEAD" else (120, 120, 120), 0.45)
        return img

    def hud(self, img, agents):
        name = self.view
        if self.view == "CHASE":
            a = self.chase_agent(agents)
            name += f"  {a.id}{' (auto)' if self.auto else ''}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(img, f"VIEW: {name}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(img, "[V] view  [1-4] chase drone  [A] auto  [G] truth", (img.shape[1] - 470, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)
        return img
