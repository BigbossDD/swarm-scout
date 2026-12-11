"""
SwarmScout mission v2 in CARLA.

N autonomous drones search the district for the target car, verify candidates by reading
the plate up close, lock and track it, and keep it in sight despite identical decoys, an
evasive driver, short-range radio and limited batteries. They talk only over (simulated) radio.

  python sim\\run_swarm.py                                  # full v2 mission, live view
  python sim\\run_swarm.py --radio-range 150                # short radio: relays + gossip
  python sim\\run_swarm.py --kill tracker+20                # destroy the tracker 20 s after lock
  python sim\\run_swarm.py --battery 100,100,100,40 --drain 0.6   # handoff + charging rotation
  python sim\\run_swarm.py --no-plate --twins 3             # ablation: appearance only
  python sim\\run_swarm.py --headless --seed 3                     # experiments
  python sim\\run_swarm.py --ideal                                  # no noise / loss / dropouts / threats
  python sim\\run_swarm.py --multiprocess                           # each drone = separate process

Mission rules: the tactical team needs a HANDOVER = a correct, live target position held for
--handover s (gaps <= 3 s tolerated) before --deadline. FAIL if the deadline passes or the suspect
leaves the district before the swarm locks on.

Keys: q quit, p pause, g ground-truth markers, v cycle view (drones / chase / overview),
      1-4 chase a drone, a auto-chase.
Outputs in runs\\swarm\\<time>\\ : events.jsonl, summary.json, (mission.mp4)

Agents never read ground truth. The runner uses it only (a) to simulate the close-range
plate reader and the suspect noticing low drones, and (b) to score the mission.
"""
import argparse
import json
import math
import queue
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents.drone_agent import DroneAgent, SwarmConfig  # noqa: E402
from agents.geometry import dist, ground_to_pixel  # noqa: E402
from comms.protocol import LocalBus, MqttBus, RadioClient  # noqa: E402
from spectator import Director  # noqa: E402

ART = CHEN_RGB = Perception = spawn_world = None


def _load_heavy():
    """Import torch / models only in the simulator process (drone processes must stay light)."""
    global ART, CHEN_RGB, Perception, spawn_world
    import drone_live as dl
    ART, CHEN_RGB, Perception, spawn_world = dl.ART, dl.CHEN_RGB, dl.Perception, dl.spawn_world

COLORS = [(255, 160, 0), (0, 200, 255), (60, 220, 60), (220, 80, 255), (255, 255, 0), (0, 128, 255)]
SHORT = {"SEARCH": "SRCH", "VERIFY": "VRFY", "CONFIRM": "SCAN", "TRACK": "TRACK", "OVERWATCH": "OVWT",
         "REACQUIRE": "REAQ", "IDCHECK": "IDCK", "RTB": "RTB", "CHARGING": "CHRG", "DEAD": "DEAD"}
QUIET = ("HEARTBEAT", "CLAIM", "CELL_DONE", "TRACK", "CAND_UPDATE", "BID", "AUCTION")


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--votes", type=int, default=2)
    ap.add_argument("--make", default="toyota")
    ap.add_argument("--color", default="white", choices=list(CHEN_RGB))
    ap.add_argument("--type", default="car")
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--twins", type=int, default=3, help="identical decoys (same model + color as the target)")
    ap.add_argument("--no-evasive", action="store_true", help="target drives normally")
    ap.add_argument("--no-plate", action="store_true", help="verify by appearance only (ablation)")
    ap.add_argument("--no-intercept", action="store_true", help="disable junction interception (ablation)")
    ap.add_argument("--radio-range", type=float, default=0, help="metres; 0 = unlimited")
    ap.add_argument("--plate-range", type=float, default=18.0, help="max slant distance to read a plate (m)")
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--after-lock", type=float, default=0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--bus", choices=["mqtt", "local"], default="mqtt")
    ap.add_argument("--multiprocess", action="store_true",
                    help="run every drone as its own OS process (talks to peers only over MQTT)")
    ap.add_argument("--kill", default="", help="'tracker+20' or 'drone_2@60'")
    ap.add_argument("--battery", default="")
    ap.add_argument("--drain", type=float, default=0.25)
    ap.add_argument("--charge-rate", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--det", default="det_B.pt")
    ap.add_argument("--attr", default="attr_best.pt")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--show-gt", action="store_true")
    ap.add_argument("--no-spectator", action="store_true", help="disable the director's camera (saves GPU)")
    ap.add_argument("--view", choices=["DRONES", "CHASE", "OVERVIEW"], default="DRONES", help="starting view")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=7)
    # mission rules
    ap.add_argument("--deadline", type=float, default=360, help="s to achieve the handover")
    ap.add_argument("--handover", type=float, default=60, help="s of continuous correct track needed")
    ap.add_argument("--district-margin", type=float, default=15, help="m the district is inset from the map edge")
    ap.add_argument("--keep-running", action="store_true", help="don't stop at SUCCESS / FAIL")
    # realism
    ap.add_argument("--ideal", action="store_true", help="turn off all noise, loss, dropouts and threats")
    ap.add_argument("--gps-noise", type=float, default=2.0, help="m (std) GPS error per drone")
    ap.add_argument("--pkt-loss", type=float, default=0.10)
    ap.add_argument("--delay", type=float, nargs=2, default=[0.2, 1.0], help="radio delay range in s")
    ap.add_argument("--dropout-rate", type=float, default=0.5, help="camera dropouts per drone per minute")
    ap.add_argument("--shoot-rate", type=float, default=0.03, help="per-second chance a low, close drone is brought down")
    ap.add_argument("--no-escalate", action="store_true", help="suspect does not get more aggressive over time")
    ap.add_argument("--weather-start", default="ClearNoon")
    ap.add_argument("--weather-end", default="HardRainSunset")
    ap.add_argument("--weather-at", type=float, default=150, help="s when the weather starts changing (<0 = never)")
    ap.add_argument("--weather-ramp", type=float, default=40)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90.0)
    a = ap.parse_args()
    if a.ideal:
        a.gps_noise, a.pkt_loss, a.delay, a.dropout_rate, a.shoot_rate = 0.0, 0.0, [0.0, 0.0], 0.0, 0.0
        a.weather_at, a.no_escalate = -1, True
    return a


# ----------------------------------------------------------------------------- world helpers
def make_plate(rng):
    return f"{rng.randint(10, 99)}-{rng.randint(10000, 99999)}"


def spawn_twins(client, world, tm, target, n, color_rgb):
    lib = world.get_blueprint_library()
    sps = world.get_map().get_spawn_points()
    random.shuffle(sps)
    out = []
    for sp in sps:
        if len(out) >= n:
            break
        bp = lib.find(target.type_id)
        if bp.has_attribute("color"):
            bp.set_attribute("color", ",".join(map(str, color_rgb)))
        a = world.try_spawn_actor(bp, sp)
        if a:
            a.set_autopilot(True, tm.get_port())
            out.append(a)
    return out


def tm_call(tm, name, *a):
    try:
        getattr(tm, name)(*a)
    except Exception:
        pass


WEATHER_FIELDS = ("cloudiness", "precipitation", "precipitation_deposits", "wind_intensity", "sun_azimuth_angle",
                  "sun_altitude_angle", "fog_density", "fog_distance", "wetness")


def blend_weather(a, b, f):
    w = carla.WeatherParameters()
    for k in WEATHER_FIELDS:
        if hasattr(a, k) and hasattr(b, k):
            setattr(w, k, (1 - f) * getattr(a, k) + f * getattr(b, k))
    return w


def set_target_driving(tm, target, evading, level=0.0):
    """level 0..1 = escalation over the mission (faster, more lane changes)."""
    base = -30 - 20 * level
    tm_call(tm, "vehicle_percentage_speed_difference", target, base - 30 if evading else base)
    tm_call(tm, "ignore_lights_percentage", target, 100 if evading else 60)
    tm_call(tm, "ignore_signs_percentage", target, 100)
    tm_call(tm, "auto_lane_change", target, True)
    lc = (30 if evading else 10) + 20 * level
    tm_call(tm, "random_left_lanechange_percentage", target, lc)
    tm_call(tm, "random_right_lanechange_percentage", target, lc)
    tm_call(tm, "distance_to_leading_vehicle", target, 1.0 if evading else 2.5)


def junction_centers(world):
    centers = {}
    for wp in world.get_map().generate_waypoints(6.0):
        if wp.is_junction:
            j = wp.get_junction()
            if j.id not in centers:
                loc = j.bounding_box.location
                centers[j.id] = (float(loc.x), float(loc.y))
    return list(centers.values())


class PlateReader:
    """Simulated close-range plate reader: returns the plate of the car inside a detection box,
    only if that car is within plate_range metres of the drone camera (75 % read rate)."""
    def __init__(self, world, plates, args, rng, ground_z):
        self.world, self.plates, self.args, self.rng, self.gz = world, plates, args, rng, ground_z
        self._locs, self._tick = {}, -1

    def refresh(self, tick):
        if tick != self._tick:
            self._tick = tick
            self._locs = {a.id: a.get_location() for a in self.world.get_actors(list(self.plates))}

    def for_drone(self, pose):
        def read(det):
            x0, y0, x1, y1 = det["box"]
            pw, ph = 0.2 * (x1 - x0) + 2, 0.2 * (y1 - y0) + 2
            best = None
            for aid, l in self._locs.items():
                if math.hypot(l.x - pose[0], l.y - pose[1]) > 40:
                    continue
                uv = ground_to_pixel(l.x, l.y, pose, self.args.width, self.args.height, self.args.fov, l.z)
                if uv and x0 - pw <= uv[0] <= x1 + pw and y0 - ph <= uv[1] <= y1 + ph:
                    c = math.hypot(uv[0] - (x0 + x1) / 2, uv[1] - (y0 + y1) / 2)
                    if best is None or c < best[0]:
                        best = (c, aid, l)
            if best is None:
                return None
            _, aid, l = best
            slant = math.dist((pose[0], pose[1], pose[2]), (l.x, l.y, l.z))
            return self.plates[aid] if slant <= self.args.plate_range and self.rng.random() < 0.75 else None
        return read


# ----------------------------------------------------------------------------- drawing
def draw_tile(frame, agent, dets, cfg, query, gt_marks, color, dropout=False, dead_reason=""):
    img = frame.copy()
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        s = d["make"].get(query["make"], 0) * d["color"].get(query["color"], 0) * d["type"].get(query["type"], 0)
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
            col = COLORS[a.idx % len(COLORS)] if a.state != "DEAD" else (90, 90, 90)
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


# ----------------------------------------------------------------------------- main
def main():
    _load_heavy()
    args = parse_args()
    rng = random.Random(args.seed)
    random.seed(args.seed); np.random.seed(args.seed)
    out = Path(args.out) if args.out else ROOT / "runs" / "swarm" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    radio = args.radio_range if args.radio_range > 0 else math.inf

    attr = args.attr if Path(args.attr).exists() else str(ART / args.attr)
    perception = Perception(str(ART / args.det), attr, device="cuda")

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    tm = client.get_trafficmanager(8000)
    old = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, args.dt
    world.apply_settings(s)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)
    dt = args.dt

    sps = world.get_map().get_spawn_points()
    pts = np.array([[p.location.x, p.location.y] for p in sps])
    ground_z = float(np.median([p.location.z for p in sps])) - 0.5
    lo, hi = pts.min(0) - 10, pts.max(0) + 10
    dlo, dhi = lo + args.district_margin, hi - args.district_margin       # the search district
    cfg = SwarmConfig(votes_needed=args.votes, speed=args.speed, battery_drain=args.drain, charge_rate=args.charge_rate,
                      ground_z=ground_z, width=args.width, height=args.height, fov=args.fov,
                      plate_check=not args.no_plate, intercept=not args.no_intercept, radio_range=radio,
                      gps_sigma=args.gps_noise, auction_window=0.6 + 2 * args.delay[1])
    # tile the district EXACTLY: n cells per axis, each <= cfg.cell (fits the 80 x 60 m camera footprint at 40 m)
    nx = max(1, math.ceil((dhi[0] - dlo[0]) / cfg.cell))
    ny = max(1, math.ceil((dhi[1] - dlo[1]) / cfg.cell))
    csize = ((dhi[0] - dlo[0]) / nx, (dhi[1] - dlo[1]) / ny)
    cells = [(float(dlo[0] + csize[0] * (i + 0.5)), float(dlo[1] + csize[1] * (j + 0.5)))
             for i in range(nx) for j in range(ny)]
    in_district = lambda p: dlo[0] <= p[0] <= dhi[0] and dlo[1] <= p[1] <= dhi[1]
    base = (float(lo[0]), float(lo[1]))
    junctions = junction_centers(world)
    print(f"[map] {world.get_map().name}  {len(cells)} cells ({nx}x{ny}, {csize[0]:.0f}x{csize[1]:.0f} m)  {len(junctions)} junctions  base {base[0]:.0f},{base[1]:.0f}  "
          f"radio {'unlimited' if not math.isfinite(radio) else f'{radio:.0f} m'}")

    bus = MqttBus() if args.bus == "mqtt" else LocalBus()
    clock = [0.0]
    batteries = [float(b) for b in args.battery.split(",")] if args.battery else [100.0] * args.drones
    batteries += [100.0] * (args.drones - len(batteries))

    target, traffic, twins, cams, writer = None, [], [], [], None
    spec_cam = None
    agents, ground = [], None
    ev_f = open(out / "events.jsonl", "w")
    log_f = open(out / "log.txt", "w")                        # human-readable timeline (used by make_demo.py)
    try:
        args.alt = cfg.search_alt
        target, traffic = spawn_world(client, world, tm, args)
        inside = [sp for sp in sps if in_district((sp.location.x, sp.location.y))
                  and dist((sp.location.x, sp.location.y), (dlo[0], dlo[1])) > 80]
        if inside:                                            # start the suspect inside the district
            target.set_transform(random.choice(inside))
        twins = spawn_twins(client, world, tm, target, args.twins, CHEN_RGB[args.color])
        if not args.no_evasive:
            set_target_driving(tm, target, evading=False)
        plates = {aid: make_plate(rng) for aid in traffic + [a.id for a in twins] + [target.id]}
        query = {"make": args.make, "color": args.color, "type": args.type, "plate": plates[target.id]}
        reader = PlateReader(world, plates, args, rng, ground_z)
        print(f"[target] {target.type_id} {args.color}, plate {plates[target.id]}  | twins: {len(twins)} "
              f"({', '.join(plates[t.id] for t in twins)})  | evasive: {not args.no_evasive}")

        lib = world.get_blueprint_library()
        queues = []
        for i in range(args.drones):
            bp = lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(args.width)); bp.set_attribute("image_size_y", str(args.height))
            bp.set_attribute("fov", str(args.fov))
            cam = world.spawn_actor(bp, carla.Transform(carla.Location(base[0], base[1], cfg.search_alt), carla.Rotation(pitch=-90)))
            q = queue.Queue(); cam.listen(q.put)
            cams.append(cam); queues.append(q)
        director, spec_cam, spec_q, spec_frame = None, None, None, None
        if not args.headless and not args.no_spectator:
            director = Director(960, 720, 80.0, (dlo, dhi), base, ground_z)
            director.view = args.view
            sbp = lib.find("sensor.camera.rgb")
            sbp.set_attribute("image_size_x", "960"); sbp.set_attribute("image_size_y", "720")
            sbp.set_attribute("fov", "80")
            if sbp.has_attribute("sensor_tick"):
                sbp.set_attribute("sensor_tick", str(dt * args.every))     # render it only as often as we display
            spec_cam = world.spawn_actor(sbp, carla.Transform(carla.Location(base[0], base[1], 120), carla.Rotation(pitch=-60)))
            spec_q = queue.Queue(); spec_cam.listen(spec_q.put)
            spec_frame = np.zeros((720, 960, 3), np.uint8)
        for i in range(args.drones):
            a = DroneAgent(f"drone_{i}", i, None, cfg, query, cells, base, batteries[i], junctions=junctions)
            a.bus = RadioClient(bus.client(a.id), (lambda a=a: a.true_pose()[:2]), radio, loss=args.pkt_loss,
                                delay=tuple(args.delay), now_fn=lambda: clock[0], seed=args.seed)
            agents.append(a)
        if args.multiprocess:
            import dataclasses
            import multiprocessing as mp
            from drone_proc import ProcAgent
            if args.bus != "mqtt":
                raise SystemExit("--multiprocess needs the MQTT broker (drop --bus local)")
            for a in agents:                                   # in-process drafts -> real processes
                a.bus.close()
            ctx = mp.get_context("spawn")
            specs = [{"id": f"drone_{i}", "idx": i, "cfg": dataclasses.asdict(cfg), "query": query,
                      "cells": cells, "base": base, "battery": batteries[i], "junctions": junctions,
                      "radio_range": None if not math.isfinite(radio) else radio, "loss": args.pkt_loss,
                      "delay": list(args.delay), "seed": args.seed, "mqtt_host": "localhost", "mqtt_port": 1883}
                     for i in range(args.drones)]
            agents = [ProcAgent(sp, ctx) for sp in specs]
            print(f"[swarm] {len(agents)} drone processes started: " + ", ".join(str(a.proc.pid) for a in agents))
        pending_obs = [None] * len(agents)
        ground = RadioClient(bus.client("ground"), lambda: base, radio, relay=False, loss=args.pkt_loss,
                             delay=tuple(args.delay), now_fn=lambda: clock[0], seed=args.seed)
        w0 = getattr(carla.WeatherParameters, args.weather_start, None)
        w1 = getattr(carla.WeatherParameters, args.weather_end, None)
        if w0 is not None:
            world.set_weather(w0)
        print(f"[swarm] {args.drones} drones | plate check {cfg.plate_check} | intercept {cfg.intercept} | bus {args.bus}")

        for _ in range(40):
            f = world.tick()
            for q in queues:
                while q.get(timeout=10).frame < f:
                    pass

        kill_spec = args.kill.strip()
        t, tick, paused, show_gt = 0.0, 0, False, args.show_gt
        last_dets = [[] for _ in agents]
        frames = [np.zeros((args.height, args.width, 3), np.uint8) for _ in agents]
        lat, events, msg_count, hist = [], [], Counter(), {}
        cands, target_est, track_last = {}, None, None
        m = {"t_lock": None, "lock_correct": None, "lock_err_m": None, "ground_aware_t": None,
             "t_first_cand": None, "candidates": 0, "rejects": 0, "plate_rejects": 0, "losses": 0,
             "reacquire_s": [], "evasions": 0, "killed": None, "tracker": None}
        lost_at, evade_until = None, -1.0
        drop_until, dead_reason = [0.0] * len(agents), {}
        ground_track, streak, gap, outside_t = None, 0.0, 0.0, 0.0
        m.update(outcome=None, outcome_t=None, drones_shot=0, dropouts=0, weather=args.weather_start)
        mission = {"district": (dlo, dhi), "cell_size": csize, "deadline": args.deadline, "handover": args.handover, "streak": 0.0,
                   "outcome": None, "weather": args.weather_start}
        locked_ticks = on_ticks = 0
        end_at = math.inf
        view = MapView((lo, hi)) if not args.headless else None

        def log(line):
            events.append(line); print(line)
            log_f.write(line + "\n"); log_f.flush()

        while t < args.duration:
            if not args.headless:
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("p"):
                    paused = not paused
                if k == ord("g"):
                    show_gt = not show_gt
                if director is not None and k != 255:
                    director.key(k, len(agents))
                if paused:
                    time.sleep(0.03); continue

            clock[0] = t
            if args.multiprocess:
                for i, a in enumerate(agents):                     # all drones think in parallel...
                    a.send_step(t, dt, pending_obs[i])
                    pending_obs[i] = None
                for a in agents:                                    # ...then the simulator waits for all
                    a.collect()
            else:
                for a in agents:
                    a.think(t)
                for a in agents:
                    a.move(dt)
            for a, cam in zip(agents, cams):
                x, y, z, yaw, pitch = a.true_pose()                # the camera is where the drone REALLY is
                cam.set_transform(carla.Transform(carla.Location(x, y, max(z, 0.5)), carla.Rotation(pitch=pitch, yaw=yaw)))
            if director is not None and director.view != "DRONES":
                sx, sy, sz, syaw, spitch = director.update(agents, target_est, t)
                spec_cam.set_transform(carla.Transform(carla.Location(sx, sy, sz), carla.Rotation(pitch=spitch, yaw=syaw)))
            fid = world.tick()
            t += dt; tick += 1
            if spec_q is not None:
                latest = None
                while True:                                     # non-blocking: keep the newest frame
                    try:
                        latest = spec_q.get_nowait()
                    except queue.Empty:
                        break
                if latest is not None and director.view != "DRONES":
                    spec_frame = np.frombuffer(latest.raw_data, np.uint8).reshape(latest.height, latest.width, 4)[:, :, :3].copy()
                    if spec_frame.shape[:2] != (720, 960):
                        spec_frame = cv2.resize(spec_frame, (960, 720))
            try:
                tl = target.get_location(); gt = (tl.x, tl.y)
            except RuntimeError:                               # CARLA removed the car (crash / fell off map)
                m["outcome"], m["outcome_t"] = "ABORTED", round(t, 1)
                log(f"{t:6.1f} ##### MISSION ABORTED: the target vehicle was removed by the simulator")
                target = None
                break
            hist[round(t, 1)] = gt
            level = 0.0 if args.no_escalate else min(1.0, t / args.deadline)

            # C3: weather changes mid-mission
            if w0 is not None and w1 is not None and args.weather_at >= 0 and t >= args.weather_at:
                f = min(1.0, (t - args.weather_at) / max(args.weather_ramp, 1e-3))
                if tick % 10 == 0 or f >= 1.0 and mission["weather"] != args.weather_end:
                    world.set_weather(blend_weather(w0, w1, f))
                    label = args.weather_end if f >= 1.0 else f"{args.weather_start} -> {args.weather_end} {int(f * 100)}%"
                    if f >= 1.0 and mission["weather"] != args.weather_end:
                        log(f"{t:6.1f} weather is now {args.weather_end}")
                    mission["weather"] = m["weather"] = label

            # A2: the suspect tries to bring down drones that come in low and close
            if args.shoot_rate > 0:
                for a in agents:
                    if a.state in ("DEAD", "CHARGING"):
                        continue
                    tx, ty, tz = a.true_pose()[:3]
                    if tz < 15 and math.hypot(tx - tl.x, ty - tl.y) < 20 and rng.random() < 1 - math.exp(-args.shoot_rate * dt):
                        a.kill()
                        dead_reason[a.id] = "SHOT DOWN"
                        m["drones_shot"] += 1
                        log(f"{t:6.1f} XXX {a.id} brought down by the suspect")

            # suspect notices a drone flying close and low -> drives evasively for 15 s
            if not args.no_evasive:
                notice = 22 + 10 * level
                close = any(a.state not in ("DEAD", "CHARGING") and math.dist(a.true_pose()[:3], (tl.x, tl.y, tl.z)) < notice
                            for a in agents)
                if close and t > evade_until:
                    m["evasions"] += 1
                    log(f"{t:6.1f} !!! suspect noticed a drone - evading")
                    set_target_driving(tm, target, evading=True, level=level)
                    evade_until = t + 15
                elif evade_until > 0 and t > evade_until and not close:
                    set_target_driving(tm, target, evading=False, level=level)
                    evade_until = -1.0
                elif tick % 300 == 0 and evade_until < 0:
                    set_target_driving(tm, target, evading=False, level=level)     # escalation over time

            need_plates = any(a.state in ("CONFIRM", "IDCHECK") or (a.state == "TRACK" and a.reverify) for a in agents)
            if need_plates:
                reader.refresh(tick)
            for i, q in enumerate(queues):
                img = q.get(timeout=10)
                while img.frame < fid:
                    img = q.get(timeout=10)
                a = agents[i]
                if args.dropout_rate > 0 and t > drop_until[i] and a.state != "DEAD" \
                        and rng.random() < args.dropout_rate / 60 * dt:
                    drop_until[i] = t + rng.uniform(1, 3)            # C4: camera dropout
                    m["dropouts"] += 1
                if t < drop_until[i]:
                    last_dets[i] = []
                    continue
                if (tick + i) % args.every == 0 and a.state not in ("DEAD", "CHARGING", "RTB"):
                    frames[i] = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
                    t0 = time.perf_counter()
                    last_dets[i] = perception(frames[i])
                    lat.append((time.perf_counter() - t0) * 1000)
                    if args.multiprocess:                           # send the drone only its own sensor data
                        wants = a.state in ("CONFIRM", "IDCHECK") or (a.state == "TRACK" and a.reverify)
                        rd = reader.for_drone(a.true_pose()) if (need_plates and wants) else None
                        pending_obs[i] = {"t": t, "dets": [dict(d, plate_read=rd(d) if rd else None)
                                                           for d in last_dets[i]]}
                    else:
                        a.perceive(t, last_dets[i], reader.for_drone(a.true_pose()) if need_plates else None)

            # ---- ground station (listens only; within radio range of base or via relays)
            for msg in ground.receive():
                msg_count[msg["type"]] += 1
                ev_f.write(json.dumps(msg) + "\n")
                typ = msg["type"]
                if typ == "CANDIDATE":
                    m["candidates"] += 1
                    m["t_first_cand"] = m["t_first_cand"] or round(msg["t"], 1)
                    cands[msg["cid"]] = {"pos": tuple(msg["pos"]), "status": "open"}
                elif typ == "CAND_UPDATE" and msg["cid"] in cands:
                    cands[msg["cid"]]["pos"] = tuple(msg["pos"])
                elif typ == "REJECT":
                    m["rejects"] += 1
                    m["plate_rejects"] += bool(msg.get("plate"))
                    if msg.get("cid") in cands:
                        cands[msg["cid"]]["status"] = "rejected"
                elif typ == "LOCK" and msg.get("cid") in cands:
                    cands[msg["cid"]]["status"] = "locked"
                elif typ == "TRACK" and (ground_track is None or msg["t"] >= ground_track[1]):
                    ground_track = (tuple(msg["pos"]), msg["t"], tuple(msg.get("vel", (0, 0))))
                    target_est, track_last = tuple(msg["pos"]), msg["t"]
                    if msg["from"] != m["tracker"]:
                        m["tracker"] = msg["from"]
                        log(f"{msg['t']:6.1f} {msg['from']}: now TRACKING")
                    if lost_at is not None and dist(msg["pos"], gt) < 10:
                        m["reacquire_s"].append(round(t - lost_at, 1)); lost_at = None
                elif typ == "HANDOFF":
                    m["losses"] += 1
                    lost_at = lost_at or t
                if typ in ("LOCK", "TRACK") and m["ground_aware_t"] is None:
                    m["ground_aware_t"] = round(t, 1)
                    log(f"{t:6.1f} GROUND: target position received")
                if typ not in QUIET:
                    parts = []
                    if msg.get("cid"): parts.append(msg["cid"].split("-")[-1])
                    if typ == "AWARD": parts.append(f"{msg['kind']} -> {msg['winner']}")
                    if typ == "LOCK": parts.append(f"tracker {msg['tracker']}")
                    if msg.get("plate"): parts.append(f"plate {msg['plate']}")
                    if typ == "REJECT" and msg.get("reason"): parts.append(f"({msg['reason'].replace('plate ', '').replace(' is not the target', ' != target')})")
                    if typ == "HANDOFF": parts.append(msg.get("reason", ""))
                    log(f"{msg['t']:6.1f} {msg['from']}: {typ} " + " ".join(parts))

            # swarm-side lock time / correctness (from the agents, independent of the ground link)
            if m["t_lock"] is None:
                li = [a.lock_info for a in agents if getattr(a, "lock_info", None)]
                if li:
                    lt, lp = min(li)
                    m["t_lock"] = round(lt, 1)
                    m["lock_err_m"] = round(dist(lp, hist.get(round(lt, 1), gt)), 1)
                    m["lock_correct"] = m["lock_err_m"] < 10.0
            if m["t_lock"] is not None:
                locked_ticks += 1
                tr = next((a for a in agents if a.state == "TRACK"), None)
                if tr and tr.target and t - tr.target.get("t", -1e9) < 2 and dist(tr.target["pos"], gt) < 8:
                    on_ticks += 1

            # ---- mission outcome (judged against ground truth, from the GROUND STATION's picture)
            est = None
            if ground_track and t - ground_track[1] < 2:
                age = t - ground_track[1]
                est = (ground_track[0][0] + ground_track[2][0] * age, ground_track[0][1] + ground_track[2][1] * age)
                target_est = est
            good = est is not None and dist(est, gt) < 10
            gap = 0.0 if good else gap + dt
            streak = streak + dt if gap <= 3.0 else 0.0
            mission["streak"] = streak
            outside_t = outside_t + dt if (m["t_lock"] is None and not in_district(gt)) else 0.0
            if m["outcome"] is None:
                if streak >= args.handover:
                    m["outcome"], m["outcome_t"] = "SUCCESS", round(t, 1)
                    mission["outcome"] = ("SUCCESS", f"handover to tactical team at t={t:.0f}s")
                elif t >= args.deadline:
                    m["outcome"], m["outcome_t"] = "FAIL", round(t, 1)
                    mission["outcome"] = ("FAIL", "deadline passed without a handover")
                elif outside_t > 15.0:
                    m["outcome"], m["outcome_t"] = "FAIL", round(t, 1)
                    mission["outcome"] = ("FAIL", "suspect escaped the district before lock")
                if m["outcome"]:
                    log(f"{t:6.1f} ##### MISSION {m['outcome']}: {mission['outcome'][1]}")
                    end_at = t + 5.0
            if m["outcome"] and not args.keep_running and t >= end_at:
                break

            # ---- failure injection
            if kill_spec and m["killed"] is None:
                victim = None
                if kill_spec.startswith("tracker+") and m["t_lock"] is not None and t >= m["t_lock"] + float(kill_spec[8:]):
                    victim = next((a for a in agents if a.state == "TRACK"), None)
                elif "@" in kill_spec:
                    name, at = kill_spec.split("@")
                    if t >= float(at):
                        victim = next((a for a in agents if a.id == name), None)
                if victim:
                    victim.kill()
                    dead_reason[victim.id] = "LINK LOST"
                    m["killed"] = f"{victim.id}@{t:.1f}"
                    log(f"{t:6.1f} >>> {victim.id} destroyed (failure injection)")

            # ---- display
            if not args.headless and tick % args.every == 0:
                twin_locs = []
                for tw in twins:
                    try:
                        twin_locs.append((tw.get_location().x, tw.get_location().y))
                    except RuntimeError:
                        pass                                    # twin removed by the simulator
                tiles = []
                for i, a in enumerate(agents):
                    marks = []
                    if show_gt:
                        for p, col in [(gt, (255, 0, 255))] + [(tp, (160, 100, 160)) for tp in twin_locs]:
                            uv = ground_to_pixel(p[0], p[1], a.true_pose(), args.width, args.height, args.fov, ground_z)
                            if uv and 0 <= uv[0] < args.width and 0 <= uv[1] < args.height:
                                marks.append((uv, col))
                    tiles.append(cv2.resize(draw_tile(frames[i], a, last_dets[i], cfg, query, marks,
                                                      COLORS[i % len(COLORS)], dropout=t < drop_until[i],
                                                      dead_reason=dead_reason.get(a.id, "")), (480, 360)))
                while len(tiles) % 2 or len(tiles) < 4:
                    tiles.append(np.zeros((360, 480, 3), np.uint8))
                grid = np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles), 2)])
                if director is not None and director.view != "DRONES":
                    scan_targets = {a.id: a.scan_target() for a in agents if a.scan_target()}
                    spec = director.draw(spec_frame, agents, [COLORS[i % len(COLORS)] for i in range(len(agents))],
                                         cfg, args, target_est,
                                         [("target", gt)] + [("twin", p) for p in twin_locs], radio, show_gt,
                                         m["tracker"], scan_targets)
                    inset = [cv2.resize(tl_, (240, 180)) for tl_ in tiles[:4]]
                    spec[720 - 180:, :] = np.hstack(inset)          # picture-in-picture: the 4 drone cameras
                    grid = director.hud(spec, agents)
                elif director is not None:
                    director.hud(grid, agents)
                searched = set().union(*[a.searched for a in agents])
                gts = [("target", gt)] + [("twin", p) for p in twin_locs]
                mv = view.draw(agents, cfg, cells, searched, junctions, base, cands, target_est, gts, events, t,
                               show_gt, {"lock": m["t_lock"], "cand": m["candidates"], "rej": m["rejects"],
                                         "lost": m["losses"], "shot": m["drones_shot"]}, radio, query, mission)
                mv = cv2.resize(mv, (int(mv.shape[1] * grid.shape[0] / mv.shape[0]), grid.shape[0]))
                screen = np.hstack([grid, mv])
                cv2.imshow("SwarmScout mission", screen)
                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out / "mission.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 1 / (dt * args.every), (screen.shape[1], screen.shape[0]))
                    writer.write(screen)

            if args.after_lock and m["t_lock"] is not None and t >= m["t_lock"] + args.after_lock:
                break

        lat = np.array(lat) if lat else np.zeros(1)
        agent_stats = Counter()
        for a in agents:
            agent_stats.update(a.stats)
        summary = {**{k: v for k, v in vars(args).items()}, **m, "t_end": round(t, 1),
                   "track_on_target": round(on_ticks / locked_ticks, 3) if locked_ticks else None,
                   "messages_heard_by_ground": dict(msg_count),
                   "relayed_msgs": sum(a.bus.stats["relayed"] for a in agents),
                   "agent_stats": dict(agent_stats),
                   "perception_ms_mean": round(float(lat.mean()), 1),
                   "perception_ms_p95": round(float(np.percentile(lat, 95)), 1),
                   "final_states": {a.id: a.state + (f"/{a.role}" if a.role else "") for a in agents},
                   "target_plate": query["plate"]}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n===== mission summary =====")
        for k in ("outcome", "outcome_t", "drones_shot", "dropouts", "weather", "t_first_cand", "t_lock", "lock_correct", "lock_err_m", "ground_aware_t", "candidates", "rejects",
                  "plate_rejects", "losses", "reacquire_s", "evasions", "killed", "track_on_target", "relayed_msgs",
                  "agent_stats", "perception_ms_mean", "perception_ms_p95", "final_states"):
            print(f"{k:20s} {summary[k]}")
        print(f"saved to             {out}")
    finally:
        ev_f.close()
        log_f.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        for a in agents:
            if hasattr(a, "stop"):
                a.stop()
            elif a.state != "DEAD":
                a.bus.close()
        if ground:
            ground.close()
        for c in cams + ([spec_cam] if spec_cam is not None else []):
            c.stop(); c.destroy()
        ids = traffic + [tw.id for tw in twins] + ([target.id] if target else [])
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(old)


if __name__ == "__main__":
    main()
