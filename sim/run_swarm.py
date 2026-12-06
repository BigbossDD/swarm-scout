"""
SwarmScout mission in CARLA: N autonomous drones search the district for the target car,
confirm it from two viewpoints, lock it and track it, talking only over MQTT.

  python sim\\run_swarm.py                                   # 4 drones, white toyota, live view
  python sim\\run_swarm.py --kill tracker+20                 # kill the tracker 20 s after lock
  python sim\\run_swarm.py --battery 40,100,100,100          # low-battery tracker -> handoff
  python sim\\run_swarm.py --drones 1 --votes 1 --headless   # single-drone baseline (experiments)
  python sim\\run_swarm.py --record                          # also saves mission.mp4

Keys: q quit, p pause, g toggle ground-truth marker.
Outputs in runs\\swarm\\<time>\\ : events.jsonl, summary.json, (mission.mp4)

Agents never read ground truth; the runner uses it only to score the mission.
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
from comms.protocol import LocalBus, MqttBus  # noqa: E402
from drone_live import ART, CHEN_RGB, Perception, spawn_world  # noqa: E402

COLORS = [(255, 160, 0), (0, 200, 255), (60, 220, 60), (220, 80, 255), (255, 255, 0), (0, 128, 255)]
STATE_SHORT = {"SEARCH": "SRCH", "VERIFY": "VRFY", "CONFIRM": "CONF", "TRACK": "TRACK", "OVERWATCH": "OVWT",
               "REACQUIRE": "REAQ", "RTB": "RTB", "LANDED": "LAND", "DEAD": "DEAD"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drones", type=int, default=4)
    ap.add_argument("--votes", type=int, default=2, help="drones that must see the target before lock")
    ap.add_argument("--make", default="toyota")
    ap.add_argument("--color", default="white", choices=list(CHEN_RGB))
    ap.add_argument("--type", default="car")
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--duration", type=float, default=300, help="mission length in sim seconds")
    ap.add_argument("--after-lock", type=float, default=0, help="end this many s after lock (0 = run to duration)")
    ap.add_argument("--dt", type=float, default=0.1, help="sim tick in seconds")
    ap.add_argument("--every", type=int, default=2, help="each drone runs perception every N ticks")
    ap.add_argument("--bus", choices=["mqtt", "local"], default="mqtt")
    ap.add_argument("--kill", default="", help="'tracker+20' (20 s after lock) or 'drone_2@60' (sim time)")
    ap.add_argument("--battery", default="", help="comma list of start batteries, e.g. 40,100,100,100")
    ap.add_argument("--drain", type=float, default=0.25, help="battery %% per second")
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--det", default="det_B.pt")
    ap.add_argument("--attr", default="attr_best.pt")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--show-gt", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90.0)
    return ap.parse_args()


# ----------------------------------------------------------------------------- drawing
def draw_tile(frame, agent, dets, thr, query, gt_uv, color):
    img = frame.copy()
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        s = d["make"].get(query["make"], 0) * d["color"].get(query["color"], 0) * d["type"].get(query["type"], 0)
        hit = s >= thr
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255) if hit else (0, 190, 0), 3 if hit else 1)
        if hit:
            cv2.putText(img, f"{s:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    if gt_uv is not None:
        cv2.drawMarker(img, (int(gt_uv[0]), int(gt_uv[1])), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
    if agent.state == "DEAD":
        img[:] = (img * 0.25).astype(np.uint8)
        cv2.putText(img, "LINK LOST", (img.shape[1] // 2 - 110, img.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, f"{agent.id}  {agent.state:9s} alt {agent.z:4.0f}m  bat {agent.battery:3.0f}%",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


class MapView:
    def __init__(self, bounds, size=(560, 720)):
        (self.x0, self.y0), (self.x1, self.y1) = bounds
        self.w, self.h = size
        pad = 30
        self.s = min((self.w - 2 * pad) / (self.y1 - self.y0), (self.h - 200 - 2 * pad) / (self.x1 - self.x0))
        self.pad = pad

    def px(self, x, y):                      # world x -> screen up, world y -> screen right
        u = int(self.pad + (y - self.y0) * self.s)
        v = int(self.pad + (self.x1 - x) * self.s)
        return min(max(u, 4), self.w - 4), min(max(v, 4), self.h - 205)

    def draw(self, agents, cells, cell_size, searched, cands, target_est, gt, events, t, show_gt, metrics):
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        half = cell_size / 2
        for i, (cx, cy) in enumerate(cells):
            a, b = self.px(cx + half, cy - half), self.px(cx - half, cy + half)
            cv2.rectangle(img, a, b, (70, 70, 70) if i in searched else (45, 45, 45), -1)
            cv2.rectangle(img, a, b, (90, 90, 90), 1)
        for c in cands.values():
            col = {"open": (0, 220, 255), "rejected": (120, 120, 120), "locked": (0, 0, 255)}.get(c["status"], (200, 200, 200))
            cv2.circle(img, self.px(*c["pos"]), 7, col, 2)
        if show_gt and gt:
            cv2.drawMarker(img, self.px(*gt), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
        if target_est:
            cv2.circle(img, self.px(*target_est), 10, (0, 0, 255), -1)
            cv2.putText(img, "TARGET", (self.px(*target_est)[0] + 12, self.px(*target_est)[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        for a in agents:
            col = COLORS[a.idx % len(COLORS)] if a.state != "DEAD" else (90, 90, 90)
            p = self.px(a.x, a.y)
            r = int(a.z / 1.2 * self.s / 2) if a.state not in ("DEAD", "LANDED") else 0
            if r:
                cv2.circle(img, p, r, col, 1)          # rough camera footprint
            cv2.circle(img, p, 6, col, -1)
            cv2.putText(img, f"{a.idx}:{STATE_SHORT.get(a.state, a.state)}", (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        y = self.h - 190
        cv2.putText(img, f"t = {t:6.1f} s   " + "   ".join(f"{k} {v}" for k, v in metrics.items()),
                    (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        for e in events[-9:]:
            y += 19
            cv2.putText(img, e, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        return img


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out) if args.out else ROOT / "runs" / "swarm" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    query = {"make": args.make, "color": args.color, "type": args.type}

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
    dt = s.fixed_delta_seconds

    # map, search grid, base
    sps = world.get_map().get_spawn_points()
    pts = np.array([[p.location.x, p.location.y] for p in sps])
    ground_z = float(np.median([p.location.z for p in sps])) - 0.5
    lo, hi = pts.min(0) - 10, pts.max(0) + 10
    cfg = SwarmConfig(votes_needed=args.votes, speed=args.speed, battery_drain=args.drain, ground_z=ground_z,
                      width=args.width, height=args.height, fov=args.fov)
    cells = [(float(x), float(y)) for x in np.arange(lo[0] + cfg.cell / 2, hi[0], cfg.cell)
             for y in np.arange(lo[1] + cfg.cell / 2, hi[1], cfg.cell)]
    base = (float(lo[0]), float(lo[1]))
    print(f"[map] {world.get_map().name}  grid {len(cells)} cells of {cfg.cell:.0f} m  base {base}  ground z {ground_z:.1f}")

    bus = MqttBus() if args.bus == "mqtt" else LocalBus()
    batteries = [float(b) for b in args.battery.split(",")] if args.battery else [100.0] * args.drones
    batteries += [100.0] * (args.drones - len(batteries))

    target, traffic, cams, writer = None, [], [], None
    agents, ground = [], None
    ev_f = open(out / "events.jsonl", "w")
    try:
        args.alt = cfg.search_alt
        target, traffic = spawn_world(client, world, tm, args)
        lib = world.get_blueprint_library()
        queues = []
        for i in range(args.drones):
            bp = lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(args.width)); bp.set_attribute("image_size_y", str(args.height))
            bp.set_attribute("fov", str(args.fov))
            cam = world.spawn_actor(bp, carla.Transform(carla.Location(base[0], base[1], cfg.search_alt),
                                                        carla.Rotation(pitch=-90)))
            q = queue.Queue(); cam.listen(q.put)
            cams.append(cam); queues.append(q)
        ground = bus.client("ground")
        agents = [DroneAgent(f"drone_{i}", i, bus.client(f"drone_{i}"), cfg, query, cells, base, batteries[i])
                  for i in range(args.drones)]
        print(f"[swarm] {args.drones} drones, votes {args.votes}, bus {args.bus}, query {query}")

        for _ in range(40):                                   # let traffic get moving
            f = world.tick()
            for q in queues:
                while q.get(timeout=10).frame < f:
                    pass

        kill_spec = args.kill.strip()
        t, tick, paused, show_gt = 0.0, 0, False, args.show_gt
        last_dets = [[] for _ in agents]
        frames = [np.zeros((args.height, args.width, 3), np.uint8) for _ in agents]
        lat, events, msg_count = [], [], Counter()
        cands, target_est, track_last = {}, None, None
        m = {"tracker": None, "t_first_cand": None, "t_lock": None, "lock_correct": None, "lock_err_m": None,
             "candidates": 0, "rejects": 0, "handoffs": 0, "killed": None}
        locked_ticks = on_target_ticks = 0
        cxy = np.array(cells)
        view = MapView((cxy.min(0) - cfg.cell / 2, cxy.max(0) + cfg.cell / 2)) if not args.headless else None

        while t < args.duration:
            if not args.headless:
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("p"):
                    paused = not paused
                if k == ord("g"):
                    show_gt = not show_gt
                if paused:
                    time.sleep(0.03); continue

            for a in agents:
                a.think(t)
            for a, cam in zip(agents, cams):
                x, y, z, yaw, pitch = a.move(dt)
                cam.set_transform(carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=pitch, yaw=yaw)))
            fid = world.tick()
            t += dt; tick += 1
            for i, q in enumerate(queues):
                img = q.get(timeout=10)
                while img.frame < fid:
                    img = q.get(timeout=10)
                if (tick + i) % args.every == 0 and agents[i].state not in ("DEAD", "LANDED"):
                    frames[i] = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
                    t0 = time.perf_counter()
                    last_dets[i] = perception(frames[i])
                    lat.append((time.perf_counter() - t0) * 1000)
                    agents[i].perceive(t, last_dets[i])

            # ---- ground station: listens only, scores against ground truth
            tl = target.get_location(); gt = (tl.x, tl.y)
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
                    if msg["cid"] in cands:
                        cands[msg["cid"]]["status"] = "rejected"
                elif typ == "LOCK" and m["t_lock"] is None:
                    m["t_lock"] = round(msg["t"], 1)
                    m["lock_err_m"] = round(dist(msg["pos"], gt), 1)
                    m["lock_correct"] = m["lock_err_m"] < 8.0
                    if msg["cid"] in cands:
                        cands[msg["cid"]]["status"] = "locked"
                elif typ == "TRACK":
                    target_est, track_last = tuple(msg["pos"]), msg["t"]
                    if msg["from"] != m.get("tracker"):
                        m["tracker"] = msg["from"]
                        line = f"{msg['t']:6.1f} {msg['from']}: now TRACKING"
                        events.append(line); print(line)
                elif typ == "HANDOFF":
                    m["handoffs"] += 1
                if typ not in ("HEARTBEAT", "CLAIM", "CELL_DONE", "TRACK", "CAND_UPDATE"):
                    extra = {k: v for k, v in msg.items() if k in ("cid", "tracker", "reason", "to", "confirmer")}
                    line = f"{msg['t']:6.1f} {msg['from']}: {typ} {extra if extra else ''}"
                    events.append(line); print(line)
            if m["t_lock"] is not None:
                locked_ticks += 1
                if track_last is not None and t - track_last < 2.0 and target_est and dist(target_est, gt) < 8.0:
                    on_target_ticks += 1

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
                    m["killed"] = f"{victim.id}@{t:.1f}"
                    line = f"{t:6.1f} >>> {victim.id} destroyed (failure injection)"
                    events.append(line); print(line)

            # ---- display
            if not args.headless and tick % args.every == 0:
                tiles = []
                for i, a in enumerate(agents):
                    uv = ground_to_pixel(gt[0], gt[1], a.pose(), args.width, args.height, args.fov, ground_z) if show_gt else None
                    if uv is not None and not (0 <= uv[0] < args.width and 0 <= uv[1] < args.height):
                        uv = None
                    tile = draw_tile(frames[i], a, last_dets[i], cfg.thr, query, uv, COLORS[i % len(COLORS)])
                    tiles.append(cv2.resize(tile, (480, 360)))
                while len(tiles) % 2 or len(tiles) < 4:
                    tiles.append(np.zeros((360, 480, 3), np.uint8))
                grid = np.vstack([np.hstack(tiles[r:r + 2]) for r in range(0, len(tiles), 2)])
                searched = set().union(*[a.searched for a in agents])
                mv = view.draw(agents, cells, cfg.cell, searched, cands, target_est, gt, events, t, show_gt,
                               {"lock": m["t_lock"], "cand": m["candidates"], "rej": m["rejects"]})
                mv = cv2.resize(mv, (int(mv.shape[1] * grid.shape[0] / mv.shape[0]), grid.shape[0]))
                screen = np.hstack([grid, mv])
                cv2.imshow("SwarmScout mission", screen)
                if args.record:
                    if writer is None:
                        writer = cv2.VideoWriter(str(out / "mission.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 1 / (args.dt * args.every), (screen.shape[1], screen.shape[0]))
                    writer.write(screen)

            if args.after_lock and m["t_lock"] is not None and t >= m["t_lock"] + args.after_lock:
                break

        lat = np.array(lat) if lat else np.zeros(1)
        summary = {**vars(args), **m, "t_end": round(t, 1),
                   "track_on_target": round(on_target_ticks / locked_ticks, 3) if locked_ticks else None,
                   "messages": dict(msg_count), "perception_ms_mean": round(float(lat.mean()), 1),
                   "perception_ms_p95": round(float(np.percentile(lat, 95)), 1),
                   "final_states": {a.id: a.state for a in agents}}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print("\n===== mission summary =====")
        for k in ("t_first_cand", "t_lock", "lock_correct", "lock_err_m", "candidates", "rejects", "handoffs",
                  "killed", "track_on_target", "perception_ms_mean", "perception_ms_p95", "final_states"):
            print(f"{k:20s} {summary[k]}")
        print(f"messages             {sum(msg_count.values())} {dict(msg_count)}")
        print(f"saved to             {out}")
    finally:
        ev_f.close()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        for a in agents:
            if a.state != "DEAD":
                a.bus.close()
        if ground:
            ground.close()
        for c in cams:
            c.stop(); c.destroy()
        ids = traffic + ([target.id] if target else [])
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(old)


if __name__ == "__main__":
    main()
