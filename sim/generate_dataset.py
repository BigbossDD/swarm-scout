"""
SwarmScout-Synth generator — CARLA 0.9.15

Produces:
  data/swarmscout_synth/
    detection/images/{train,val,test}/*.jpg
    detection/labels/{train,val,test}/*.txt   (YOLO: cls cx cy w h, normalized)
    detection/data.yaml
    crops/images/*.jpg
    crops/labels.csv                          (make, model, color, type, altitude, ...)
    meta.json

Usage (CARLA server must be running):
  python sim\\generate_dataset.py --towns Town03 --frames-per-town 30      # quick test
  python sim\\generate_dataset.py                                         # full run
"""
import argparse
import csv
import json
import math
import queue
import random
import time
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np

# ---------------------------------------------------------------- constants
DET_CLASSES = ["car", "van", "truck", "bus", "motor"]          # VisDrone-aligned
TYPE_TO_DET = {"car": 0, "van": 1, "truck": 2, "bus": 3, "motorcycle": 4}
TAG_TO_DET = {14: 0, 15: 2, 16: 3, 18: 4}                       # CARLA 0.9.14+ semantic tags
VEH_TAGS = np.array(list(TAG_TO_DET.keys()), dtype=np.uint8)

# Chen et al. 8 colors (BGR not needed — CARLA takes "R,G,B")
CHEN_COLORS = {
    "black":  (20, 20, 20),
    "blue":   (30, 60, 170),
    "cyan":   (40, 180, 200),
    "gray":   (128, 128, 128),
    "green":  (40, 140, 60),
    "red":    (180, 25, 25),
    "white":  (235, 235, 235),
    "yellow": (230, 200, 30),
}

# used only when a blueprint has no 'base_type'
TYPE_FALLBACK = {
    "crossbike": "bicycle", "diamondback": "bicycle", "gazelle": "bicycle",
    "harley": "motorcycle", "kawasaki": "motorcycle", "yamaha": "motorcycle", "vespa": "motorcycle",
    "sprinter": "van", "ambulance": "van", "carlacola": "truck", "firetruck": "truck",
    "european_hgv": "truck", "cybertruck": "truck", "fusorosa": "bus",
}

DEFAULT_SPLITS = {
    "Town01": "train", "Town02": "train", "Town03": "train", "Town04": "train",
    "Town05": "val",
    "Town10HD_Opt": "test",
}

DEFAULT_WEATHERS = [
    "ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon",
    "ClearSunset", "SoftRainSunset", "ClearNight",
]


# ---------------------------------------------------------------- helpers
def vehicle_type(bp):
    if bp.has_attribute("base_type"):
        t = bp.get_attribute("base_type").as_str().strip().lower()
        if t:
            return t
    for kw, t in TYPE_FALLBACK.items():
        if kw in bp.id:
            return t
    if bp.has_attribute("number_of_wheels") and bp.get_attribute("number_of_wheels").as_int() == 2:
        return "motorcycle"
    return "car"


def configure_vehicle_bp(bp):
    """Randomize color (Chen palette) and return label metadata."""
    color = "unknown"
    if bp.has_attribute("color") and bp.get_attribute("color").is_modifiable:
        color = random.choice(list(CHEN_COLORS))
        r, g, b = (int(np.clip(c + random.randint(-12, 12), 0, 255)) for c in CHEN_COLORS[color])
        bp.set_attribute("color", f"{r},{g},{b}")
    parts = bp.id.split(".")
    vtype = vehicle_type(bp)
    return {
        "make": parts[1],
        "model": ".".join(parts[2:]),
        "color": color,
        "type": vtype,
        "det": TYPE_TO_DET.get(vtype, 0),
    }


def load_town(client, town, delta, no_switch=False):
    world = client.get_world()
    s = world.get_settings()
    s.synchronous_mode = False
    s.fixed_delta_seconds = None
    world.apply_settings(s)
    if not world.get_map().name.endswith(town):
        if no_switch:
            raise RuntimeError(f"server is on {world.get_map().name}, expected {town} (--no-switch set)")
        print(f"[town] loading {town} ...")
        world = client.load_world(town)
    s = world.get_settings()
    s.synchronous_mode = True
    s.fixed_delta_seconds = delta
    world.apply_settings(s)
    return world


def spawn_traffic(client, world, tm, n):
    lib = world.get_blueprint_library().filter("vehicle.*")
    bps = [bp for bp in lib if vehicle_type(bp) in TYPE_TO_DET]
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    n = min(n, max(0, len(spawn_points) - 5))

    SpawnActor, SetAutopilot, FutureActor = (
        carla.command.SpawnActor, carla.command.SetAutopilot, carla.command.FutureActor)
    batch, metas = [], []
    for sp in spawn_points[:n]:
        bp = random.choice(bps)
        metas.append(configure_vehicle_bp(bp))
        batch.append(SpawnActor(bp, sp).then(SetAutopilot(FutureActor, True, tm.get_port())))

    vehicles = {}
    for res, meta in zip(client.apply_batch_sync(batch, True), metas):
        if not res.error:
            vehicles[res.actor_id] = meta
    return vehicles


def spawn_cameras(world, w, h, fov):
    lib = world.get_blueprint_library()
    cams, queues = [], []
    for name in ("sensor.camera.rgb", "sensor.camera.instance_segmentation"):
        bp = lib.find(name)
        bp.set_attribute("image_size_x", str(w))
        bp.set_attribute("image_size_y", str(h))
        bp.set_attribute("fov", str(fov))
        if bp.has_attribute("motion_blur_intensity"):
            bp.set_attribute("motion_blur_intensity", "0")
        cam = world.spawn_actor(bp, carla.Transform(carla.Location(z=100), carla.Rotation(pitch=-90)))
        q = queue.Queue()
        cam.listen(q.put)
        cams.append(cam)
        queues.append(q)
    return cams, queues


def get_frame(q, frame, timeout=10.0):
    while True:
        data = q.get(timeout=timeout)
        if data.frame == frame:
            return data


def drone_pose(world, vehicle_ids, alt_range, xrange=None):
    actors = [a for a in world.get_actors(vehicle_ids) if a.is_alive]
    if xrange is not None:
        actors = [a for a in actors if xrange[0] <= a.get_location().x < xrange[1]]
        if not actors:
            return None
    target = random.choice(actors).get_location() if actors else carla.Location()
    alt = random.uniform(*alt_range)
    pitch = random.uniform(-90.0, -45.0)
    yaw = random.uniform(-180.0, 180.0)
    horiz = alt / math.tan(math.radians(abs(pitch)))      # ~0 when looking straight down
    yr = math.radians(yaw)
    x = target.x - horiz * math.cos(yr) + random.uniform(-10, 10)
    y = target.y - horiz * math.sin(yr) + random.uniform(-10, 10)
    tf = carla.Transform(carla.Location(x, y, target.z + alt), carla.Rotation(pitch=pitch, yaw=yaw))
    return tf, alt, pitch, target


def build_K(w, h, fov):
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    return np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])


def project_vehicles(world, vehicle_ids, cam_tf, K, w, h, max_dist=250.0):
    """Project each vehicle's 3D bounding box into the image -> {actor_id: (x0, y0, x1, y1)}."""
    w2c = np.array(cam_tf.get_inverse_matrix())
    out = {}
    for a in world.get_actors(vehicle_ids):
        if not a.is_alive:
            continue
        tf = a.get_transform()
        if tf.location.distance(cam_tf.location) > max_dist:
            continue
        verts = a.bounding_box.get_world_vertices(tf)
        P = np.array([[v.x, v.y, v.z, 1.0] for v in verts]).T          # 4x8
        C = w2c @ P
        pts = np.stack([C[1], -C[2], C[0]])                            # UE -> camera axes
        if (pts[2] <= 0.1).any():
            continue
        uv = K @ pts
        uv = uv[:2] / uv[2]
        x0, y0 = uv.min(axis=1)
        x1, y1 = uv.max(axis=1)
        if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
            continue
        out[a.id] = (x0, y0, x1, y1)
    return out


def match_by_projection(blobs, proj):
    """Greedy match: visible blob should sit inside the actor's projected box."""
    pairs = []
    for bi, (bx0, by0, bx1, by1) in enumerate(blobs):
        b_area = (bx1 - bx0 + 1) * (by1 - by0 + 1)
        for aid, (px0, py0, px1, py1) in proj.items():
            iw = min(bx1, px1) - max(bx0, px0)
            ih = min(by1, py1) - max(by0, py0)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            contain = inter / b_area
            if contain < 0.6:
                continue
            p_area = (px1 - px0) * (py1 - py0)
            iou = inter / (b_area + p_area - inter)
            pairs.append((contain + 0.5 * iou, bi, aid))
    pairs.sort(reverse=True)
    used_b, used_a, match = set(), set(), {}
    for _, bi, aid in pairs:
        if bi in used_b or aid in used_a:
            continue
        match[bi] = aid
        used_b.add(bi)
        used_a.add(aid)
    return match


def extract_boxes(ins_img, vehicles, min_px, min_side, proj=None):
    """Visible boxes from instance segmentation. R=semantic tag, G/B=instance id."""
    arr = np.frombuffer(ins_img.raw_data, dtype=np.uint8).reshape(ins_img.height, ins_img.width, 4)
    tag = arr[:, :, 2]
    ys, xs = np.nonzero(np.isin(tag, VEH_TAGS))
    if len(xs) == 0:
        return []
    g = arr[ys, xs, 1].astype(np.int64)
    b = arr[ys, xs, 0].astype(np.int64)
    key = g | (b << 8)
    uniq, first, inv, counts = np.unique(key, return_index=True, return_inverse=True, return_counts=True)

    n = len(uniq)
    x0 = np.full(n, 1 << 30); y0 = np.full(n, 1 << 30)
    x1 = np.full(n, -1);      y1 = np.full(n, -1)
    np.minimum.at(x0, inv, xs); np.minimum.at(y0, inv, ys)
    np.maximum.at(x1, inv, xs); np.maximum.at(y1, inv, ys)
    tags = tag[ys[first], xs[first]]

    # instance id encoding differs between builds: pick the one that matches spawned actors
    id_a = uniq                                     # g + 256*b
    id_b = (uniq >> 8) | ((uniq & 255) << 8)        # b + 256*g
    hits_a = sum(int(i) in vehicles for i in id_a)
    hits_b = sum(int(i) in vehicles for i in id_b)
    ids = id_a if hits_a >= hits_b else id_b

    keep = [k for k in range(n)
            if counts[k] >= min_px and min(x1[k] - x0[k] + 1, y1[k] - y0[k] + 1) >= min_side]

    # instance ids don't map to actor ids on this build -> fall back to 3D-box projection
    id_hits = sum(int(ids[k]) in vehicles for k in keep)
    proj_match = {}
    if proj is not None and id_hits < 0.5 * max(1, len(keep)):
        blobs = [(x0[k], y0[k], x1[k], y1[k]) for k in keep]
        proj_match = {keep[i]: aid for i, aid in match_by_projection(blobs, proj).items()}

    boxes = []
    for k in keep:
        aid = proj_match.get(k, int(ids[k]))
        meta = vehicles.get(aid)
        cls = meta["det"] if meta else TAG_TO_DET.get(int(tags[k]), 0)
        boxes.append({"cls": cls, "box": (int(x0[k]), int(y0[k]), int(x1[k]), int(y1[k])), "meta": meta})
    return boxes


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--out", default="data/swarmscout_synth")
    ap.add_argument("--towns", nargs="+", default=list(DEFAULT_SPLITS))
    ap.add_argument("--weathers", nargs="+", default=DEFAULT_WEATHERS)
    ap.add_argument("--frames-per-town", type=int, default=1500)
    ap.add_argument("--vehicles", type=int, default=100)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90)
    ap.add_argument("--alt-min", type=float, default=15)
    ap.add_argument("--alt-max", type=float, default=80)
    ap.add_argument("--ticks-per-save", type=int, default=4)
    ap.add_argument("--min-px", type=int, default=60)
    ap.add_argument("--min-side", type=int, default=6)
    ap.add_argument("--crop-min", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--spatial-split", action="store_true",
                    help="single-town mode: split train/val/test by map region along x")
    ap.add_argument("--split-q", type=float, nargs=2, default=[0.6, 0.8],
                    help="spawn-point x quantiles for train|val|test borders")
    ap.add_argument("--split-ratio", type=float, nargs=3, default=[0.7, 0.15, 0.15],
                    help="target train/val/test frame ratio for --spatial-split")
    ap.add_argument("--split-buffer", type=float, default=12.0,
                    help="metres around region borders to skip (prevents leakage)")
    ap.add_argument("--no-switch", action="store_true",
                    help="never call load_world; fail if the server is on a different map")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out = Path(args.out)
    det_dir, crop_dir = out / "detection", out / "crops"
    for split in ("train", "val", "test"):
        (det_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (crop_dir / "images").mkdir(parents=True, exist_ok=True)

    csv_path = crop_dir / "labels.csv"
    new_csv = not csv_path.exists()
    csv_f = open(csv_path, "a", newline="")
    writer = csv.writer(csv_f)
    if new_csv:
        writer.writerow(["crop", "frame", "make", "model", "color", "type",
                         "altitude", "pitch", "town", "weather", "split"])

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    available = client.get_available_maps()
    weathers = [w for w in args.weathers if hasattr(carla.WeatherParameters, w)]
    stats = {"frames": {}, "boxes": 0, "matched": 0, "crops": 0}
    K = build_K(args.width, args.height, args.fov)
    tm = client.get_trafficmanager(args.tm_port)

    try:
        for town in args.towns:
            if not any(m.endswith("/" + town) for m in available):
                print(f"[skip] {town} not in this CARLA install")
                continue
            split = DEFAULT_SPLITS.get(town, "train")
            world = load_town(client, town, delta=0.05, no_switch=args.no_switch)
            cut = None
            if args.spatial_split:
                sx = np.array([sp.location.x for sp in world.get_map().get_spawn_points()])
                cut = (np.quantile(sx, args.split_q[0]), np.quantile(sx, args.split_q[1]))
                split = "spatial"
                print(f"[{town}] spatial split on x: train<{cut[0]:.0f} | val<{cut[1]:.0f} | test")
            tm.set_synchronous_mode(True)
            tm.set_random_device_seed(args.seed)
            tm.set_global_distance_to_leading_vehicle(2.5)

            vehicles = spawn_traffic(client, world, tm, args.vehicles)
            vids = list(vehicles)
            (rgb_cam, ins_cam), (rgb_q, ins_q) = spawn_cameras(world, args.width, args.height, args.fov)
            print(f"[{town}] split={split} vehicles={len(vehicles)}")

            for _ in range(40):                      # let traffic start moving
                f = world.tick()
                get_frame(rgb_q, f); get_frame(ins_q, f)

            per_weather = math.ceil(args.frames_per_town / max(1, len(weathers)))
            saved_town, t0 = 0, time.time()
            try:
                for wi, wname in enumerate(weathers):
                    world.set_weather(getattr(carla.WeatherParameters, wname))
                    saved, attempts = 0, 0
                    while saved < per_weather and attempts < per_weather * 3:
                        attempts += 1
                        fsplit, xr = split, None
                        if cut is not None:
                            # pick the split first (fixed ratios), then a target car inside that region
                            fsplit = random.choices(["train", "val", "test"], weights=args.split_ratio)[0]
                            b = args.split_buffer
                            xr = {"train": (-1e9, cut[0] - b),
                                  "val": (cut[0] + b, cut[1] - b),
                                  "test": (cut[1] + b, 1e9)}[fsplit]
                        pose = drone_pose(world, vids, (args.alt_min, args.alt_max), xr)
                        if pose is None:
                            continue
                        tf, alt, pitch, tgt = pose
                        rgb_cam.set_transform(tf)
                        ins_cam.set_transform(tf)
                        for _ in range(args.ticks_per_save):
                            f = world.tick()
                            rgb_img = get_frame(rgb_q, f)
                            ins_img = get_frame(ins_q, f)

                        proj = project_vehicles(world, vids, tf, K, args.width, args.height)
                        boxes = extract_boxes(ins_img, vehicles, args.min_px, args.min_side, proj)
                        stats["matched"] += sum(1 for bx in boxes if bx["meta"])
                        if not boxes:
                            continue

                        stem = f"{town}_w{wi}_{saved:05d}"
                        bgr = np.frombuffer(rgb_img.raw_data, dtype=np.uint8).reshape(
                            rgb_img.height, rgb_img.width, 4)[:, :, :3].copy()
                        cv2.imwrite(str(det_dir / "images" / fsplit / f"{stem}.jpg"), bgr,
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])

                        W, H = rgb_img.width, rgb_img.height
                        lines = []
                        for k, bx in enumerate(boxes):
                            x0, y0, x1, y1 = bx["box"]
                            cx, cy = (x0 + x1 + 1) / 2 / W, (y0 + y1 + 1) / 2 / H
                            bw, bh = (x1 - x0 + 1) / W, (y1 - y0 + 1) / H
                            lines.append(f"{bx['cls']} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

                            m = bx["meta"]
                            if m and min(x1 - x0, y1 - y0) + 1 >= args.crop_min:
                                px, py = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
                                crop = bgr[max(0, y0 - py):min(H, y1 + py + 1),
                                           max(0, x0 - px):min(W, x1 + px + 1)]
                                cname = f"{stem}_{k:02d}.jpg"
                                cv2.imwrite(str(crop_dir / "images" / cname), crop)
                                writer.writerow([cname, f"{stem}.jpg", m["make"], m["model"], m["color"],
                                                 m["type"], round(alt, 1), round(pitch, 1),
                                                 town, wname, fsplit])
                                stats["crops"] += 1

                        (det_dir / "labels" / fsplit / f"{stem}.txt").write_text("\n".join(lines))
                        stats["boxes"] += len(lines)
                        saved += 1
                        saved_town += 1
                        if saved_town % 50 == 0:
                            rate = saved_town / (time.time() - t0)
                            print(f"  [{town}] {saved_town}/{per_weather * len(weathers)} "
                                  f"({rate:.2f} fr/s, matched={stats['matched']}/{stats['boxes']}, "
                                  f"crops={stats['crops']})")
                    csv_f.flush()
            finally:
                for c in (rgb_cam, ins_cam):
                    c.stop()
                    c.destroy()
                client.apply_batch_sync([carla.command.DestroyActor(v) for v in vids], True)
                world.tick()
            stats["frames"][town] = saved_town
            print(f"[{town}] done: {saved_town} frames in {time.time() - t0:.0f}s")
    finally:
        csv_f.close()
        try:
            tm.set_synchronous_mode(False)
            w = client.get_world()
            s = w.get_settings()
            s.synchronous_mode = False
            s.fixed_delta_seconds = None
            w.apply_settings(s)
        except Exception:
            pass

    (det_dir / "data.yaml").write_text(
        f"path: {det_dir.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(DET_CLASSES)))
    (out / "meta.json").write_text(json.dumps({
        "name": "SwarmScout-Synth",
        "carla": "0.9.15",
        "created": datetime.now().isoformat(timespec="seconds"),
        "splits": {t: DEFAULT_SPLITS.get(t, "train") for t in args.towns},
        "weathers": weathers,
        "altitude_m": [args.alt_min, args.alt_max],
        "pitch_deg": [-90, -45],
        "image_size": [args.width, args.height],
        "det_classes": DET_CLASSES,
        "colors": list(CHEN_COLORS),
        **stats,
    }, indent=2))
    print("\nDone:", json.dumps(stats))


if __name__ == "__main__":
    main()
