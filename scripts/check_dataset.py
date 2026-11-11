"""
Visual + numeric sanity check for SwarmScout-Synth.

  python scripts\\check_dataset.py --root data\\test_run --split test

Writes preview_detection.jpg and preview_crops.jpg into the dataset root and opens them.
"""
import argparse
import csv
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["car", "van", "truck", "bus", "motor"]
BOX_COLORS = [(0, 255, 0), (255, 200, 0), (0, 165, 255), (255, 0, 255), (0, 255, 255)]


def draw_yolo(img_path, lbl_path):
    img = cv2.imread(str(img_path))
    H, W = img.shape[:2]
    n = 0
    if lbl_path.exists():
        for line in lbl_path.read_text().splitlines():
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            c = int(c)
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            col = BOX_COLORS[c % len(BOX_COLORS)]
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 1)
            cv2.putText(img, CLASSES[c], (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1)
            n += 1
    cv2.putText(img, f"{img_path.name}  boxes={n}", (5, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return cv2.resize(img, (640, 480))


def grid(tiles, cols):
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/swarmscout_synth")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    root = Path(args.root)
    img_dir = root / "detection" / "images" / args.split
    lbl_dir = root / "detection" / "labels" / args.split
    imgs = sorted(img_dir.glob("*.jpg"))
    if not imgs:
        print(f"No images in {img_dir}")
        return

    # ---- detection stats
    cls_count, empty = Counter(), 0
    for p in imgs:
        lines = [l for l in (lbl_dir / f"{p.stem}.txt").read_text().splitlines() if l.strip()] \
            if (lbl_dir / f"{p.stem}.txt").exists() else []
        if not lines:
            empty += 1
        cls_count.update(CLASSES[int(l.split()[0])] for l in lines)
    print(f"[detection/{args.split}] images={len(imgs)} empty_labels={empty} boxes={sum(cls_count.values())}")
    print("  per class:", dict(cls_count))

    sample = random.sample(imgs, min(args.n, len(imgs)))
    det_preview = grid([draw_yolo(p, lbl_dir / f"{p.stem}.txt") for p in sample], cols=3)
    det_out = root / "preview_detection.jpg"
    cv2.imwrite(str(det_out), det_preview)

    # ---- crops stats
    csv_path = root / "crops" / "labels.csv"
    rows = list(csv.DictReader(open(csv_path))) if csv_path.exists() else []
    print(f"[crops] total={len(rows)}")
    if rows:
        for col in ("make", "color", "type", "split"):
            print(f"  {col}:", dict(Counter(r[col] for r in rows).most_common()))
        tiles = []
        for r in random.sample(rows, min(24, len(rows))):
            c = cv2.imread(str(root / "crops" / "images" / r["crop"]))
            if c is None:
                continue
            c = cv2.resize(c, (128, 128))
            cv2.rectangle(c, (0, 100), (128, 128), (0, 0, 0), -1)
            cv2.putText(c, r["make"][:12], (3, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
            cv2.putText(c, f"{r['color']}/{r['type']}", (3, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(c)
        crop_out = root / "preview_crops.jpg"
        cv2.imwrite(str(crop_out), grid(tiles, cols=6))
        print("Saved", crop_out)

    print("Saved", det_out)
    if os.name == "nt":
        os.startfile(det_out)
        if rows:
            os.startfile(root / "preview_crops.jpg")


if __name__ == "__main__":
    main()
