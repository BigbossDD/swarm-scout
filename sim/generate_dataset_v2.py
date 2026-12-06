"""
SwarmScout-Synth v2 — episode-based generator (fixes the "same 89 cars everywhere" problem).

Every episode respawns ALL traffic with new random models and paint colors, so the dataset
contains thousands of different cars. Train / val / test are split BY EPISODE, so cars in
the test split never appear in training (instance-disjoint split).

Makes are sampled uniformly (not blueprints), so rare makes such as Toyota get enough examples.

Run with CARLA already on Town10HD (no map switching):
  python sim\\generate_dataset_v2.py --episodes 4 --frames-per-episode 20 --out data\\v2_test   # quick test
  python sim\\generate_dataset_v2.py                                                            # full (~60 episodes)
"""
import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np

from generate_dataset import (CHEN_COLORS, DEFAULT_WEATHERS, DET_CLASSES, TYPE_TO_DET, build_K,
                              configure_vehicle_bp, drone_pose, extract_boxes, get_frame,
                              project_vehicles, spawn_cameras, vehicle_type)


def blueprints_by_make(world):
    four, two = defaultdict(list), defaultdict(list)
    for bp in world.get_blueprint_library().filter("vehicle.*"):
        t = vehicle_type(bp)
        if t not in TYPE_TO_DET:
            continue
        (two if t == "motorcycle" else four)[bp.id.split(".")[1]].append(bp)
    return four, two


def spawn_episode_traffic(client, world, tm, n, four, two, moto_frac):
    spawns = world.get_map().get_spawn_points()
    random.shuffle(spawns)
    batch, metas = [], []
    for sp in spawns[:min(n, len(spawns) - 5)]:
        pool = two if (two and random.random() < moto_frac) else four
        bp = random.choice(pool[random.choice(list(pool))])        # uniform make, then model
        metas.append(configure_vehicle_bp(bp))                      # random Chen color
        batch.append(carla.command.SpawnActor(bp, sp).then(
            carla.command.SetAutopilot(carla.command.FutureActor, True, tm.get_port())))
    vehicles = {}
    for res, meta in zip(client.apply_batch_sync(batch, True), metas):
        if not res.error:
            vehicles[res.actor_id] = meta
    return vehicles


def split_plan(n, ratio, rng):
    n_val, n_test = max(1, round(n * ratio[1])), max(1, round(n * ratio[2]))
    plan = ["val"] * n_val + ["test"] * n_test + ["train"] * max(0, n - n_val - n_test)
    rng.shuffle(plan)
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--tm-port", type=int, default=8000)
    ap.add_argument("--out", default="data/swarmscout_synth_v2")
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--frames-per-episode", type=int, default=150)
    ap.add_argument("--split-ratio", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--vehicles", type=int, default=100)
    ap.add_argument("--moto-frac", type=float, default=0.08, help="share of two-wheelers")
    ap.add_argument("--weathers", nargs="+", default=DEFAULT_WEATHERS)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90)
    ap.add_argument("--alt-min", type=float, default=15)
    ap.add_argument("--alt-max", type=float, default=80)
    ap.add_argument("--ticks-per-save", type=int, default=4)
    ap.add_argument("--warmup-ticks", type=int, default=30)
    ap.add_argument("--min-px", type=int, default=60)
    ap.add_argument("--min-side", type=int, default=6)
    ap.add_argument("--crop-min", type=int, default=12, help="min crop short side in px (v1 used 24)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.out)
    det_dir, crop_dir = out / "detection", out / "crops"
    for s in ("train", "val", "test"):
        (det_dir / "images" / s).mkdir(parents=True, exist_ok=True)
        (det_dir / "labels" / s).mkdir(parents=True, exist_ok=True)
    (crop_dir / "images").mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(60.0)
    world = client.get_world()
    town = world.get_map().name.split("/")[-1]
    tm = client.get_trafficmanager(args.tm_port)
    old = world.get_settings()
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
    world.apply_settings(s)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(args.seed)
    tm.set_global_distance_to_leading_vehicle(2.5)

    weathers = [w for w in args.weathers if hasattr(carla.WeatherParameters, w)]
    four, two = blueprints_by_make(world)
    plan = split_plan(args.episodes, args.split_ratio, random.Random(args.seed))
    K = build_K(args.width, args.height, args.fov)
    print(f"[{town}] {args.episodes} episodes x {args.frames_per_episode} frames | "
          f"{len(four)} car makes, {len(two)} bike makes | split {dict(zip(*np.unique(plan, return_counts=True)))}")

    csv_path = crop_dir / "labels.csv"
    new_csv = not csv_path.exists()
    csv_f = open(csv_path, "a", newline="")
    writer = csv.writer(csv_f)
    if new_csv:
        writer.writerow(["crop", "frame", "make", "model", "color", "type", "altitude", "pitch",
                         "town", "weather", "split", "episode"])

    (rgb_cam, ins_cam), (rgb_q, ins_q) = spawn_cameras(world, args.width, args.height, args.fov)
    stats = {"frames": 0, "boxes": 0, "matched": 0, "crops": 0, "cars": 0, "episodes": {}}
    t0 = time.time()
    try:
        for ep in range(args.episodes):
            split, wname = plan[ep], weathers[ep % len(weathers)]
            if (det_dir / "images" / split / f"ep{ep:03d}_{args.frames_per_episode - 1:04d}.jpg").exists():
                print(f"  ep {ep:03d} already done, skipping")
                continue
            world.set_weather(getattr(carla.WeatherParameters, wname))
            vehicles = spawn_episode_traffic(client, world, tm, args.vehicles, four, two, args.moto_frac)
            vids = list(vehicles)
            stats["cars"] += len(vids)
            try:
                for _ in range(args.warmup_ticks):
                    f = world.tick(); get_frame(rgb_q, f); get_frame(ins_q, f)
                saved, attempts = 0, 0
                while saved < args.frames_per_episode and attempts < args.frames_per_episode * 3:
                    attempts += 1
                    pose = drone_pose(world, vids, (args.alt_min, args.alt_max))
                    if pose is None:
                        continue
                    tf, alt, pitch, _ = pose
                    rgb_cam.set_transform(tf); ins_cam.set_transform(tf)
                    for _ in range(args.ticks_per_save):
                        f = world.tick()
                        rgb_img, ins_img = get_frame(rgb_q, f), get_frame(ins_q, f)
                    proj = project_vehicles(world, vids, tf, K, args.width, args.height)
                    boxes = extract_boxes(ins_img, vehicles, args.min_px, args.min_side, proj)
                    if not boxes:
                        continue
                    stem = f"ep{ep:03d}_{saved:04d}"
                    bgr = np.frombuffer(rgb_img.raw_data, np.uint8).reshape(
                        rgb_img.height, rgb_img.width, 4)[:, :, :3].copy()
                    cv2.imwrite(str(det_dir / "images" / split / f"{stem}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    W, H, lines = rgb_img.width, rgb_img.height, []
                    for k, bx in enumerate(boxes):
                        x0, y0, x1, y1 = bx["box"]
                        lines.append(f"{bx['cls']} {(x0 + x1 + 1) / 2 / W:.6f} {(y0 + y1 + 1) / 2 / H:.6f} "
                                     f"{(x1 - x0 + 1) / W:.6f} {(y1 - y0 + 1) / H:.6f}")
                        m = bx["meta"]
                        if m:
                            stats["matched"] += 1
                        if m and min(x1 - x0, y1 - y0) + 1 >= args.crop_min:
                            px, py = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
                            crop = bgr[max(0, y0 - py):min(H, y1 + py + 1), max(0, x0 - px):min(W, x1 + px + 1)]
                            cname = f"{stem}_{k:02d}.jpg"
                            cv2.imwrite(str(crop_dir / "images" / cname), crop)
                            writer.writerow([cname, f"{stem}.jpg", m["make"], m["model"], m["color"], m["type"],
                                             round(alt, 1), round(pitch, 1), town, wname, split, ep])
                            stats["crops"] += 1
                    (det_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
                    stats["boxes"] += len(lines)
                    stats["frames"] += 1
                    saved += 1
            finally:
                client.apply_batch_sync([carla.command.DestroyActor(v) for v in vids], True)
                world.tick()
            csv_f.flush()
            stats["episodes"][ep] = {"split": split, "weather": wname, "frames": saved, "cars": len(vids)}
            done = ep + 1
            eta = (time.time() - t0) / done * (args.episodes - done) / 60
            print(f"  ep {ep:03d} [{split:5s}] {wname:15s} cars {len(vids):3d} frames {saved:3d} | "
                  f"total frames {stats['frames']} crops {stats['crops']} | ETA {eta:.0f} min")
    finally:
        csv_f.close()
        for c in (rgb_cam, ins_cam):
            c.stop(); c.destroy()
        tm.set_synchronous_mode(False)
        world.apply_settings(old)

    (det_dir / "data.yaml").write_text(
        f"path: {det_dir.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(DET_CLASSES)))
    (out / "meta.json").write_text(json.dumps({
        "name": "SwarmScout-Synth", "version": 2, "carla": "0.9.15", "town": town,
        "created": datetime.now().isoformat(timespec="seconds"),
        "split": "by episode (instance-disjoint): traffic fully respawned each episode",
        "split_ratio": args.split_ratio, "altitude_m": [args.alt_min, args.alt_max], "pitch_deg": [-90, -45],
        "image_size": [args.width, args.height], "crop_min_px": args.crop_min,
        "det_classes": DET_CLASSES, "colors": list(CHEN_COLORS), **stats}, indent=2))
    print(f"\nDone in {(time.time() - t0) / 60:.0f} min: frames {stats['frames']}, crops {stats['crops']}, "
          f"distinct cars {stats['cars']}")


if __name__ == "__main__":
    main()
