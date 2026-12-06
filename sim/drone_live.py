"""
Step 3 - one drone, live in CARLA.

The drone flies a lawnmower search over Town10HD, runs Perception on its camera,
scores every detection against the target description and shows it live.
A ground-truth check reports whether a "target" flag is really the target car.

  python sim\\drone_live.py                                   # white toyota car
  python sim\\drone_live.py --make tesla --color red --alt 35
  python sim\\drone_live.py --record                          # also writes runs\\drone_live.mp4

Keys in the window:  q = quit   p = pause/resume
"""
import argparse
import math
import queue
import random
import sys
import time
from pathlib import Path

import carla
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "perception" / "models" / "full" / "artifacts"
sys.path.insert(0, str(ART))
from infer import Perception  # noqa: E402

CHEN_RGB = {"black": (20, 20, 20), "blue": (30, 60, 170), "cyan": (40, 180, 200), "gray": (128, 128, 128),
            "green": (40, 140, 60), "red": (180, 25, 25), "white": (235, 235, 235), "yellow": (230, 200, 30)}


# ----------------------------------------------------------------------------- world setup
def spawn_world(client, world, tm, args):
    lib = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    random.shuffle(spawns)

    # target: a car of the requested make whose paint can be set
    cands = [b for b in lib.filter(f"vehicle.{args.make}.*")
             if b.has_attribute("color") and b.get_attribute("color").is_modifiable
             and int(b.get_attribute("number_of_wheels")) == 4]
    if not cands:
        raise SystemExit(f"No paintable 4-wheel blueprint for make '{args.make}'")
    tbp = random.choice(cands)
    tbp.set_attribute("color", ",".join(map(str, CHEN_RGB[args.color])))
    tbp.set_attribute("role_name", "target")
    target = None
    while target is None and spawns:
        target = world.try_spawn_actor(tbp, spawns.pop())
    target.set_autopilot(True, tm.get_port())
    print(f"[target] {tbp.id} painted {args.color} (actor {target.id})")

    # background traffic, random Chen colors (some decoys of the same make/color appear naturally)
    traffic = []
    bps = [b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    batch = []
    for sp in spawns[:args.vehicles]:
        bp = random.choice(bps)
        if bp.has_attribute("color") and bp.get_attribute("color").is_modifiable:
            bp.set_attribute("color", ",".join(map(str, random.choice(list(CHEN_RGB.values())))))
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    for r in client.apply_batch_sync(batch, True):
        if not r.error:
            traffic.append(r.actor_id)
    print(f"[traffic] {len(traffic)} vehicles")
    return target, traffic


def spawn_camera(world, args):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(args.width))
    bp.set_attribute("image_size_y", str(args.height))
    bp.set_attribute("fov", str(args.fov))
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(z=args.alt), carla.Rotation(pitch=-90)))
    q = queue.Queue()
    cam.listen(q.put)
    return cam, q


def lawnmower(world, alt, spacing, margin=20.0):
    pts = np.array([[s.location.x, s.location.y] for s in world.get_map().get_spawn_points()])
    (x0, y0), (x1, y1) = pts.min(0) + margin, pts.max(0) - margin
    wps, flip = [], False
    for x in np.arange(x0, x1 + 1e-3, spacing):
        ys = (y1, y0) if flip else (y0, y1)
        wps += [carla.Location(float(x), float(ys[0]), alt), carla.Location(float(x), float(ys[1]), alt)]
        flip = not flip
    return wps


# ----------------------------------------------------------------------------- geometry
def intrinsics(w, h, fov):
    f = w / (2 * math.tan(math.radians(fov) / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def project_point(loc, cam_tf, K):
    """World point -> pixel (u, v), or None if behind the camera."""
    p = np.array(cam_tf.get_inverse_matrix()) @ np.array([loc.x, loc.y, loc.z, 1.0])
    c = np.array([p[1], -p[2], p[0]])           # UE (x fwd, y right, z up) -> camera
    if c[2] <= 0.1:
        return None
    uv = K @ c
    return uv[0] / uv[2], uv[1] / uv[2]


# ----------------------------------------------------------------------------- drawing
def target_score(d, args):
    return d["make"].get(args.make, 0) * d["color"].get(args.color, 0) * d["type"].get(args.type, 0)


def draw(frame, dets, scores, args, hud, gt_uv):
    for d, s in zip(dets, scores):
        x0, y0, x1, y1 = d["box"]
        hit = s >= args.thr
        col = (0, 0, 255) if hit else (0, 200, 0)
        cv2.rectangle(frame, (x0, y0), (x1, y1), col, 3 if hit else 1)
        if hit or (x1 - x0) > 30:
            lab = f"{max(d['make'], key=d['make'].get)} {max(d['color'], key=d['color'].get)} {s:.2f}"
            cv2.putText(frame, lab, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    if gt_uv is not None and args.show_gt:
        cv2.drawMarker(frame, tuple(int(v) for v in gt_uv), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    y = 18
    for line in hud:
        cv2.putText(frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(frame, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y += 20
    return frame


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", default="toyota")
    ap.add_argument("--color", default="white", choices=list(CHEN_RGB))
    ap.add_argument("--type", default="car")
    ap.add_argument("--thr", type=float, default=0.5, help="target score needed to flag a candidate")
    ap.add_argument("--alt", type=float, default=40.0)
    ap.add_argument("--speed", type=float, default=8.0, help="drone speed m/s")
    ap.add_argument("--spacing", type=float, default=60.0, help="lawnmower lane spacing m")
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--every", type=int, default=2, help="run perception every N sim ticks")
    ap.add_argument("--det", default="det_B.pt")
    ap.add_argument("--attr", default="attr_best.pt", help="classifier weights (name in artifacts/ or a path)")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--show-gt", action="store_true", help="draw a magenta cross on the true target")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    random.seed(args.seed)

    attr = args.attr if Path(args.attr).exists() else str(ART / args.attr)
    perception = Perception(str(ART / args.det), attr, device="cuda")
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    tm = client.get_trafficmanager(8000)
    old = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    tm.set_synchronous_mode(True)

    target, traffic, cam = None, [], None
    writer = None
    try:
        target, traffic = spawn_world(client, world, tm, args)
        cam, q = spawn_camera(world, args)
        K = intrinsics(args.width, args.height, args.fov)
        wps = lawnmower(world, args.alt, args.spacing)
        pos, wi = carla.Location(wps[0].x, wps[0].y, args.alt), 1
        dt = s.fixed_delta_seconds
        print(f"[drone] {len(wps)} waypoints, alt {args.alt} m, {args.speed} m/s")

        if args.record:
            (ROOT / "runs").mkdir(exist_ok=True)
            writer = cv2.VideoWriter(str(ROOT / "runs" / "drone_live.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 20 / args.every, (args.width, args.height))

        tick, paused, lat = 0, False, []
        first_flag = first_true = None
        n_flags = n_true = 0
        tgt_scores, decoy_max, tgt_seen = [], [], 0
        tgt_parts = {"make": [], "color": [], "type": []}
        dets, scores = [], []
        t_start = world.get_snapshot().timestamp.elapsed_seconds

        while wi < len(wps):
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                paused = not paused
            if paused:
                continue

            # kinematic flight toward the next waypoint
            goal = wps[wi]
            vec = np.array([goal.x - pos.x, goal.y - pos.y])
            dist = float(np.linalg.norm(vec))
            step = args.speed * dt
            if dist <= step:
                pos, wi = carla.Location(goal.x, goal.y, args.alt), wi + 1
            else:
                pos = carla.Location(pos.x + vec[0] / dist * step, pos.y + vec[1] / dist * step, args.alt)
            yaw = math.degrees(math.atan2(vec[1], vec[0])) if dist > 1e-3 else 0.0
            cam_tf = carla.Transform(pos, carla.Rotation(pitch=-90, yaw=yaw))
            cam.set_transform(cam_tf)

            frame_id = world.tick()
            img = q.get(timeout=10)
            while img.frame < frame_id:
                img = q.get(timeout=10)
            tick += 1
            if tick % args.every:
                continue

            frame = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
            t0 = time.perf_counter()
            dets = perception(frame)
            lat.append((time.perf_counter() - t0) * 1000)
            scores = [target_score(d, args) for d in dets]

            # ground truth: is the true target inside a flagged box?
            tloc = target.get_location()
            gt_uv = project_point(tloc, cam_tf, K)
            sim_t = world.get_snapshot().timestamp.elapsed_seconds - t_start
            # diagnostics: score of the detection on the true target vs best decoy
            tgt_line = "target: not in view"
            on_tgt = [i for i, d in enumerate(dets) if gt_uv is not None
                      and d["box"][0] <= gt_uv[0] <= d["box"][2] and d["box"][1] <= gt_uv[1] <= d["box"][3]]
            if gt_uv is not None and 0 <= gt_uv[0] < args.width and 0 <= gt_uv[1] < args.height:
                tgt_seen += 1
                tgt_line = "target: in view, NOT detected"
            if on_tgt:
                i = max(on_tgt, key=lambda k: scores[k]); d = dets[i]
                tgt_scores.append(scores[i])
                for h, want in (("make", args.make), ("color", args.color), ("type", args.type)):
                    tgt_parts[h].append(d[h].get(want, 0))
                tgt_line = (f"target: score {scores[i]:.2f}  make {d['make'].get(args.make,0):.2f}  "
                            f"color {d['color'].get(args.color,0):.2f}  type {d['type'].get(args.type,0):.2f}  "
                            f"(pred {max(d['make'], key=d['make'].get)}/{max(d['color'], key=d['color'].get)})")
            others = [sc for k, sc in enumerate(scores) if k not in on_tgt]
            if others:
                decoy_max.append(max(others))
            for d, sc in zip(dets, scores):
                if sc < args.thr:
                    continue
                n_flags += 1
                x0, y0, x1, y1 = d["box"]
                is_true = gt_uv is not None and x0 <= gt_uv[0] <= x1 and y0 <= gt_uv[1] <= y1
                n_true += is_true
                if first_flag is None:
                    first_flag = sim_t
                    print(f"[flag] first candidate at t={sim_t:.1f}s score={sc:.2f} true_target={is_true}")
                if is_true and first_true is None:
                    first_true = sim_t
                    print(f"[FOUND] true target at t={sim_t:.1f}s  (drone at {pos.x:.0f},{pos.y:.0f})")

            hud = [f"t={sim_t:6.1f}s  wp {wi}/{len(wps)}  alt {args.alt:.0f} m",
                   f"query: {args.color} {args.make} {args.type}   thr {args.thr}",
                   f"perception {lat[-1]:5.1f} ms   dets {len(dets)}",
                   f"flags {n_flags}  true {n_true}" + (f"   FOUND @ {first_true:.1f}s" if first_true else ""),
                   tgt_line]
            vis = draw(frame, dets, scores, args, hud, gt_uv)
            cv2.imshow("SwarmScout - drone 0", vis)
            if writer:
                writer.write(vis)

        lat = np.array(lat) if lat else np.array([0.0])
        print("\n===== summary =====")
        print(f"perception latency: mean {lat.mean():.1f} ms | p95 {np.percentile(lat, 95):.1f} ms (CARLA running)")
        print(f"first flag: {first_flag}  | first TRUE target: {first_true}")
        print(f"flags: {n_flags}  true: {n_true}  precision: {n_true / n_flags if n_flags else float('nan'):.2f}")
        print(f"\n--- diagnostics ---")
        print(f"frames with target in view: {tgt_seen} | target detected in: {len(tgt_scores)}")
        if tgt_scores:
            ts = np.array(tgt_scores)
            print(f"target score   : max {ts.max():.2f} | median {np.median(ts):.2f} | p90 {np.percentile(ts, 90):.2f}")
            for h, v in tgt_parts.items():
                v = np.array(v); print(f"  P({h:5s}) on target: median {np.median(v):.2f} | max {v.max():.2f}")
        if decoy_max:
            dm = np.array(decoy_max)
            print(f"best decoy/frame: max {dm.max():.2f} | p99 {np.percentile(dm, 99):.2f} | median {np.median(dm):.2f}")
    finally:
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        if cam:
            cam.stop(); cam.destroy()
        ids = traffic + ([target.id] if target else [])
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(old)


if __name__ == "__main__":
    main()
