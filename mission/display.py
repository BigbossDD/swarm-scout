"""Live mission screen: 2x2 drone cameras (or the director's view) + the operator's map.

    draw_tile      one drone's camera with detections, plate-scan bar and status line
    MapView        top-down map: cells, candidates, target, drones, radio links, countdown
    MissionScreen  keyboard, composition, window and --record video
"""
import math
import time

import cv2
import numpy as np

from agents.estimation import target_score
from agents.geometry import dist, ground_to_pixel

from .director import Director

COLORS = [(255, 160, 0), (0, 200, 255), (60, 220, 60), (220, 80, 255), (255, 255, 0), (0, 128, 255)]
SHORT = {"SEARCH": "SRCH", "VERIFY": "VRFY", "CONFIRM": "SCAN", "TRACK": "TRACK", "OVERWATCH": "OVWT",
         "REACQUIRE": "REAQ", "IDCHECK": "IDCK", "RTB": "RTB", "CHARGING": "CHRG", "DEAD": "DEAD"}
TILE = (480, 360)


def drone_color(i):
    return COLORS[i % len(COLORS)]


# ----------------------------------------------------------------------------- one drone camera
def draw_tile(frame, agent, dets, cfg, query, gt_marks, color, dropout=False, dead_reason=""):
    img = frame.copy()
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        s = target_score(d, query)
        hit = s >= cfg.thr
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255) if hit else (0, 190, 0), 3 if hit else 1)
        if hit:
            cv2.putText(img, f"{s:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    for uv, col in gt_marks:
        cv2.drawMarker(img, (int(uv[0]), int(uv[1])), col, cv2.MARKER_CROSS, 22, 2)
    if dropout and agent.state != "DEAD":
        img[:] = 0
        cv2.putText(img, "NO SIGNAL", (img.shape[1] // 2 - 115, img.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 165, 255), 3)
    if agent.state == "DEAD":
        img[:] = (img * 0.25).astype(np.uint8)
        cv2.putText(img, dead_reason or "LINK LOST", (40, img.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
    if agent.state == "CHARGING":
        img[:] = (img * 0.35).astype(np.uint8)
        cv2.putText(img, f"CHARGING {agent.battery:3.0f}%", (img.shape[1] // 2 - 150, img.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    sc = agent.scan
    if sc is not None and agent.state in ("CONFIRM", "IDCHECK", "TRACK") and agent.t - sc.get("done_t", agent.t) < 5:
        h, w = img.shape[:2]
        cv2.rectangle(img, (20, h - 60), (w - 20, h - 20), (0, 0, 0), -1)
        cv2.rectangle(img, (24, h - 56), (24 + int((w - 48) * sc["progress"]), h - 24), (0, 200, 255), -1)
        res = sc.get("result")
        txt = f"PLATE SCAN {int(sc['progress'] * 100):3d}%  {sc.get('plate') or '--'}"
        col = (255, 255, 255)
        if res:
            txt += f"   {res}"
            col = (0, 255, 0) if res == "MATCH" else (0, 0, 255)
        cv2.putText(img, txt, (32, h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    role = f"/{agent.role}" if agent.role else ""
    cv2.putText(img, f"{agent.id} {agent.state}{role}  alt {agent.z:3.0f}m  bat {agent.battery:3.0f}%",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


# ----------------------------------------------------------------------------- operator's map
class MapView:
    def __init__(self, bounds, size=(600, 760)):
        (self.x0, self.y0), (self.x1, self.y1) = bounds
        self.w, self.h = size
        self.pad = 30
        self.s = min((self.w - 2 * self.pad) / (self.y1 - self.y0), (self.h - 230 - 2 * self.pad) / (self.x1 - self.x0))

    def px(self, x, y):
        u = int(self.pad + (y - self.y0) * self.s)
        v = int(self.pad + (self.x1 - x) * self.s)
        return min(max(u, 4), self.w - 4), min(max(v, 4), self.h - 235)

    def draw(self, agents, cfg, cells, searched, junctions, base, cands, target_est, gts, events, t, show_gt,
             metrics, radio, query, mission):
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        hx, hy = mission["cell_size"][0] / 2, mission["cell_size"][1] / 2
        for i, (cx, cy) in enumerate(cells):
            a, b = self.px(cx + hx, cy - hy), self.px(cx - hx, cy + hy)
            cv2.rectangle(img, a, b, (65, 65, 65) if i in searched else (42, 42, 42), -1)
            cv2.rectangle(img, a, b, (85, 85, 85), 1)
        for j in junctions:
            cv2.circle(img, self.px(*j), 2, (110, 110, 110), -1)
        # charging pads + ground station
        bp = self.px(*base)
        cv2.rectangle(img, (bp[0] - 6, bp[1] - 6), (bp[0] + 30, bp[1] + 6), (0, 200, 255), 1)
        cv2.putText(img, "BASE", (bp[0] - 6, bp[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
        # radio links
        if math.isfinite(radio):
            nodes = [(base, None)] + [((a.x, a.y), a) for a in agents if a.state != "DEAD"]
            for i in range(len(nodes)):
                for k in range(i + 1, len(nodes)):
                    if dist(nodes[i][0], nodes[k][0]) <= radio:
                        cv2.line(img, self.px(*nodes[i][0]), self.px(*nodes[k][0]), (90, 140, 90), 1)
        for c in cands.values():
            col = {"open": (0, 220, 255), "rejected": (110, 110, 110), "locked": (0, 0, 255)}.get(c["status"], (200, 200, 200))
            cv2.circle(img, self.px(*c["pos"]), 7, col, 2)
        if show_gt:
            for kind, p in gts:
                cv2.drawMarker(img, self.px(*p), (255, 0, 255) if kind == "target" else (160, 100, 160),
                               cv2.MARKER_CROSS, 14 if kind == "target" else 9, 2 if kind == "target" else 1)
        if target_est:
            cv2.circle(img, self.px(*target_est), 9, (0, 0, 255), -1)
            cv2.putText(img, "TARGET", (self.px(*target_est)[0] + 11, self.px(*target_est)[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
        for a in agents:
            col = drone_color(a.idx) if a.state != "DEAD" else (90, 90, 90)
            p = self.px(a.x, a.y)
            if a.state not in ("DEAD", "CHARGING"):
                cv2.circle(img, p, max(2, int(a.z * self.s * 0.8)), col, 1)
            if a.role == "intercept":
                cv2.drawMarker(img, p, col, cv2.MARKER_DIAMOND, 16, 2)
            cv2.circle(img, p, 6, col, -1)
            lab = f"{a.idx}:{SHORT.get(a.state, a.state)}" + ({"relay": " R", "intercept": " I"}.get(a.role, ""))
            cv2.putText(img, lab, (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        (dx0, dy0), (dx1, dy1) = mission["district"]
        cv2.rectangle(img, self.px(dx1, dy0), self.px(dx0, dy1), (0, 140, 255), 1)
        left = max(0.0, mission["deadline"] - t)
        clock = f"T-{int(left // 60):02d}:{int(left % 60):02d}"
        cv2.putText(img, clock, (self.w - 150, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 0, 255) if left < 60 else (255, 255, 255), 2)
        hb = min(1.0, mission["streak"] / mission["handover"])
        cv2.rectangle(img, (self.w - 150, 32), (self.w - 10, 44), (80, 80, 80), 1)
        cv2.rectangle(img, (self.w - 149, 33), (self.w - 149 + int(138 * hb), 43), (0, 200, 0), -1)
        cv2.putText(img, "handover", (self.w - 150, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
        cv2.putText(img, mission["weather"], (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 255), 1)
        if mission["outcome"]:
            res, why = mission["outcome"]
            col = (0, 200, 0) if res == "SUCCESS" else (0, 0, 255)
            cv2.rectangle(img, (20, self.h // 2 - 70), (self.w - 20, self.h // 2 - 10), (0, 0, 0), -1)
            cv2.putText(img, f"MISSION {res}", (35, self.h // 2 - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
            cv2.putText(img, why, (35, self.h // 2 - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        y = self.h - 222
        cv2.putText(img, f"QUERY {query['color']} {query['make']} {query['type']}  plate {query.get('plate') or '-'}",
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 200, 255), 1)
        y += 20
        cv2.putText(img, f"t={t:6.1f}s  " + "  ".join(f"{k} {v}" for k, v in metrics.items()),
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1)
        for e in events[-9:]:
            y += 19
            cv2.putText(img, e[:78], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
        return img


# ----------------------------------------------------------------------------- the whole screen
class MissionScreen:
    """Owns the window, keyboard, director's view and the --record writer.
    Reads the mission state from a runner.Mission object (attributes named below)."""
    TITLE = "SwarmScout mission"

    def __init__(self, ms):
        a = ms.args
        self.ms, self.args = ms, a
        self.show_gt, self.paused = a.show_gt, False
        self.map = MapView((ms.district.lo, ms.district.hi))
        self.director = None
        if not a.no_spectator:
            d = ms.district
            self.director = Director(960, 720, 80.0, (d.dlo, d.dhi), d.base, ms.ground_z)
            self.director.view = a.view
        self.writer = None

    @property
    def wants_spectator(self):
        return self.director is not None

    @property
    def spectating(self):
        return self.director is not None and self.director.view != "DRONES"

    def handle_keys(self, n_drones):
        """Returns False when the user quits. q quit, p pause, g ground truth, v/1-4/a views."""
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            return False
        if k == ord("p"):
            self.paused = not self.paused
        if k == ord("g"):
            self.show_gt = not self.show_gt
        if self.director is not None and k != 255:
            self.director.key(k, n_drones)
        if self.paused:
            time.sleep(0.03)
        return True

    def camera_pose(self, agents, t):
        """Pose for the spectator camera this tick (only when a director view is showing)."""
        return self.director.update(agents, self.ms.ground.target_est, t)

    def _tiles(self, agents, gt, twin_locs, t):
        ms, a = self.ms, self.args
        tiles = []
        for i, ag in enumerate(agents):
            marks = []
            if self.show_gt:
                for p, col in [(gt, (255, 0, 255))] + [(tp, (160, 100, 160)) for tp in twin_locs]:
                    uv = ground_to_pixel(p[0], p[1], ag.true_pose(), a.width, a.height, a.fov, ms.ground_z)
                    if uv and 0 <= uv[0] < a.width and 0 <= uv[1] < a.height:
                        marks.append((uv, col))
            tiles.append(cv2.resize(draw_tile(ms.cameras.frames[i], ag, ms.last_dets[i], ms.cfg, ms.query, marks,
                                              drone_color(i), dropout=ms.cameras.is_dropped(i, t),
                                              dead_reason=ms.dead_reason.get(ag.id, "")), TILE))
        while len(tiles) % 2 or len(tiles) < 4:
            tiles.append(np.zeros((TILE[1], TILE[0], 3), np.uint8))
        return tiles

    def render(self, t, gt, twin_locs):
        ms, a = self.ms, self.args
        agents = list(ms.swarm)
        tiles = self._tiles(agents, gt, twin_locs, t)
        grid = np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles), 2)])
        gts = [("target", gt)] + [("twin", p) for p in twin_locs]
        if self.spectating:
            scan_targets = {ag.id: ag.scan_target() for ag in agents if ag.scan_target()}
            spec = self.director.draw(ms.spectator.frame, agents, [drone_color(i) for i in range(len(agents))],
                                      ms.cfg, a, ms.ground.target_est, gts, ms.radio, self.show_gt,
                                      ms.m["tracker"], scan_targets)
            inset = [cv2.resize(tl_, (240, 180)) for tl_ in tiles[:4]]
            spec[720 - 180:, :] = np.hstack(inset)          # picture-in-picture: the 4 drone cameras
            grid = self.director.hud(spec, agents)
        elif self.director is not None:
            self.director.hud(grid, agents)
        searched = set().union(*[ag.searched for ag in agents])
        m = ms.m
        mv = self.map.draw(agents, ms.cfg, ms.district.cells, searched, ms.junctions, ms.district.base,
                           ms.ground.cands, ms.ground.target_est, gts, ms.log.events, t, self.show_gt,
                           {"lock": m["t_lock"], "cand": m["candidates"], "rej": m["rejects"],
                            "lost": m["losses"], "shot": m["drones_shot"]}, ms.radio, ms.query, ms.map_state())
        mv = cv2.resize(mv, (int(mv.shape[1] * grid.shape[0] / mv.shape[0]), grid.shape[0]))
        screen = np.hstack([grid, mv])
        cv2.imshow(self.TITLE, screen)
        if a.record:
            if self.writer is None:
                self.writer = cv2.VideoWriter(str(ms.out / "mission.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                              1 / (a.dt * a.every), (screen.shape[1], screen.shape[0]))
            self.writer.write(screen)

    def close(self):
        if self.writer:
            self.writer.release()
        cv2.destroyAllWindows()
