"""
Altitude sweep: hover over the target car at several altitudes and measure
detection rate and make / color / type probabilities. Picks the confirm altitude.

  python sim\\altitude_sweep.py
  python sim\\altitude_sweep.py --alts 15 20 25 30 40 50 --frames 120

Writes runs\\altitude_sweep.csv and runs\\altitude_sweep.png
"""
import argparse
import math
import random
from pathlib import Path

import carla
import cv2
import numpy as np

from drone_live import (ART, CHEN_RGB, ROOT, Perception, intrinsics, project_point,
                        spawn_camera, spawn_world, target_score)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", default="toyota")
    ap.add_argument("--color", default="white", choices=list(CHEN_RGB))
    ap.add_argument("--type", default="car")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--alts", type=float, nargs="+", default=[15, 20, 25, 30, 40, 50])
    ap.add_argument("--frames", type=int, default=100, help="perception frames per altitude")
    ap.add_argument("--offset", type=float, default=0.25, help="random off-center shift, fraction of altitude")
    ap.add_argument("--vehicles", type=int, default=60)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--det", default="det_B.pt")
    ap.add_argument("--attr", default="attr_best.pt", help="classifier weights (name in artifacts/ or a path)")
    ap.add_argument("--show", action="store_true", help="show the camera while sweeping")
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
    args.alt = args.alts[0]

    target, traffic, cam, rows = None, [], None, []
    try:
        target, traffic = spawn_world(client, world, tm, args)
        cam, q = spawn_camera(world, args)
        K = intrinsics(args.width, args.height, args.fov)
        for _ in range(40):                                   # let traffic start
            world.tick()
            q.get(timeout=10)

        for alt in args.alts:
            stats = dict(view=0, det=0, flag=0, make=[], color=[], type=[], score=[], decoy=[], px=[], pred=[])
            saved = 0
            done, tick = 0, 0
            off = (0.0, 0.0)
            while done < args.frames:
                if tick % 40 == 0:                            # new random offset every 2 s
                    r = random.uniform(0, args.offset * alt); a = random.uniform(0, 2 * math.pi)
                    off = (r * math.cos(a), r * math.sin(a))
                tl, tyaw = target.get_location(), target.get_transform().rotation.yaw
                cam_tf = carla.Transform(carla.Location(tl.x + off[0], tl.y + off[1], tl.z + alt),
                                         carla.Rotation(pitch=-90, yaw=tyaw))
                cam.set_transform(cam_tf)
                fid = world.tick()
                img = q.get(timeout=10)
                while img.frame < fid:
                    img = q.get(timeout=10)
                tick += 1
                if tick % args.every:
                    continue
                done += 1
                frame = np.frombuffer(img.raw_data, np.uint8).reshape(img.height, img.width, 4)[:, :, :3].copy()
                dets = perception(frame)
                scores = [target_score(d, args) for d in dets]
                uv = project_point(target.get_location(), cam_tf, K)
                if uv is None or not (0 <= uv[0] < args.width and 0 <= uv[1] < args.height):
                    continue
                stats["view"] += 1
                on = [i for i, d in enumerate(dets)
                      if d["box"][0] <= uv[0] <= d["box"][2] and d["box"][1] <= uv[1] <= d["box"][3]]
                others = [sc for i, sc in enumerate(scores) if i not in on]
                if others:
                    stats["decoy"].append(max(others))
                if not on:
                    continue
                i = max(on, key=lambda k: scores[k]); d = dets[i]
                stats["det"] += 1
                stats["flag"] += scores[i] >= args.thr
                stats["score"].append(scores[i])
                stats["px"].append(min(d["box"][2] - d["box"][0], d["box"][3] - d["box"][1]))
                for h, want in (("make", args.make), ("color", args.color), ("type", args.type)):
                    stats[h].append(d[h].get(want, 0))
                stats["pred"].append(max(d["make"], key=d["make"].get))
                if saved < 3 and done % 20 == 0:          # keep a few target crops for inspection
                    cdir = ROOT / "runs" / "sweep_crops"; cdir.mkdir(parents=True, exist_ok=True)
                    x0, y0, x1, y1 = d["box"]
                    cv2.imwrite(str(cdir / f"{args.make}_{alt:.0f}m_{saved}.jpg"), frame[y0:y1 + 1, x0:x1 + 1])
                    saved += 1
                if args.show:
                    x0, y0, x1, y1 = d["box"]
                    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
                    cv2.putText(frame, f"alt {alt:.0f} m  score {scores[i]:.2f}", (8, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.imshow("altitude sweep", frame)
                    cv2.waitKey(1)

            med = lambda v: float(np.median(v)) if v else float("nan")
            row = {"alt_m": alt, "in_view": stats["view"],
                   "det_rate": stats["det"] / stats["view"] if stats["view"] else float("nan"),
                   "flag_rate": stats["flag"] / stats["view"] if stats["view"] else float("nan"),
                   "box_short_px": med(stats["px"]), "P_make": med(stats["make"]),
                   "P_color": med(stats["color"]), "P_type": med(stats["type"]),
                   "score": med(stats["score"]),
                   "decoy_p99": float(np.percentile(stats["decoy"], 99)) if stats["decoy"] else 0.0}
            rows.append(row)
            print(f"alt {alt:4.0f} m | in view {row['in_view']:3d} | det {row['det_rate']:.2f} | "
                  f"flag {row['flag_rate']:.2f} | box {row['box_short_px']:4.0f}px | make {row['P_make']:.2f} "
                  f"color {row['P_color']:.2f} type {row['P_type']:.2f} | score {row['score']:.2f} "
                  f"| decoy p99 {row['decoy_p99']:.2f}")
            from collections import Counter
            top = Counter(stats["pred"]).most_common(3)
            print(f"           model thinks make is: {', '.join(f'{m} {n}' for m, n in top)}")
    finally:
        cv2.destroyAllWindows()
        if cam:
            cam.stop(); cam.destroy()
        ids = traffic + ([target.id] if target else [])
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in ids], True)
        tm.set_synchronous_mode(False)
        world.apply_settings(old)

    if not rows:
        return
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = ROOT / "runs"; out.mkdir(exist_ok=True)
    with open(out / "altitude_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    alts = [r["alt_m"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key, lab in [("det_rate", "detection rate"), ("P_make", "P(make)"), ("P_color", "P(color)"),
                     ("P_type", "P(type)"), ("flag_rate", f"flag rate (score ≥ {args.thr})")]:
        ax.plot(alts, [r[key] for r in rows], marker="o", label=lab)
    ax.set(xlabel="drone altitude (m)", ylabel="value", ylim=(0, 1.05),
           title=f"Target: {args.color} {args.make} {args.type} — perception vs altitude")
    ax.grid(alpha=0.3); ax.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(out / "altitude_sweep.png", dpi=200)
    print(f"\nSaved {out / 'altitude_sweep.csv'} and {out / 'altitude_sweep.png'}")


if __name__ == "__main__":
    main()
