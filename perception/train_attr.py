"""
Train the make / color / type classifier locally (RTX 3050 is enough) on SwarmScout-Synth v2.

Same model and checkpoint format as the training notebook, so the existing infer.py loads it.
Test metrics are honest: v2 test cars never appear in training (split by episode).

  python perception\\train_attr.py --smoke          # 1 epoch on a few hundred crops (~1 min)
  python perception\\train_attr.py                  # full run (~30-60 min on an RTX 3050)

Outputs (default perception\\models\\attr_v2\\):
  attr_best.pt  attr_classes.json  history.csv  learning_curves.png
  test_metrics.csv  test_breakdown.csv  confusion.png
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
HEADS = ["make", "color", "type"]
COLORS = ["black", "blue", "cyan", "gray", "green", "red", "white", "yellow"]
TYPES = ["car", "van", "truck", "bus"]


class AttrNet(nn.Module):
    """ResNet18 + one linear head per attribute (head keys prefixed: 'type' clashes with Module.type)."""
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.resnet18(weights=w)
        feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({f"h_{h}": nn.Linear(feat, n) for h, n in n_classes.items()})

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return {k[2:]: head(f) for k, head in self.heads.items()}


def make_tf(size, train):
    if not train:
        return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([
        T.Resize((size, size)),
        T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(180),
        T.ColorJitter(brightness=0.2, contrast=0.2),                 # no hue / saturation
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        # train on small crops too: sometimes shrink then re-enlarge (live crops at 40 m are ~15 px)
        T.RandomApply([T.Resize(24), T.Resize((size, size))], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD)])


class Crops(torch.utils.data.Dataset):
    def __init__(self, paths, targets, size, train):
        self.paths, self.y = list(paths), torch.as_tensor(targets, dtype=torch.long)
        self.tf = make_tf(size, train)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.y[i]


def macro_f1(true, pred, n):
    f1s = []
    for c in range(n):
        tp = np.sum((pred == c) & (true == c)); fp = np.sum((pred == c) & (true != c)); fn = np.sum((pred != c) & (true == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/swarmscout_synth_v2")
    ap.add_argument("--out", default="perception/models/attr_v2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2 if platform.system() == "Windows" else 8)
    ap.add_argument("--rare-min", type=int, default=200, help="makes with fewer train crops -> other")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-imagenet", action="store_true", help="random init (testing only)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    print("device:", torch.cuda.get_device_name(0) if amp else "cpu")

    # ---------------------------------------------------------------- labels
    df = pd.read_csv(data / "crops" / "labels.csv")
    df["path"] = [str(data / "crops" / "images" / c) for c in df["crop"]]
    if "episode" in df:
        shared = set(df[df.split == "train"].episode) & set(df[df.split != "train"].episode)
        assert not shared, f"episodes shared between train and val/test: {sorted(shared)[:5]}"
    counts = df.loc[df.split == "train", "make"].value_counts()
    makes = sorted(counts[counts >= args.rare_min].index) + ["other"]
    df["make_t"] = df["make"].map({m: i for i, m in enumerate(makes)}).fillna(len(makes) - 1).astype(int)
    df["color_t"] = df["color"].map({c: i for i, c in enumerate(COLORS)}).fillna(-1).astype(int)
    df["type_t"] = df["type"].map({t: i for i, t in enumerate(TYPES)}).fillna(-1).astype(int)
    classes = {"make": makes, "color": COLORS, "type": TYPES}
    splits = {s: df[df.split == s] for s in ("train", "val", "test")}
    if args.smoke:
        splits = {s: d.sample(min(len(d), 384 if s == "train" else 128), random_state=args.seed) for s, d in splits.items()}
        args.epochs = 1
    print("makes:", makes)
    print({s: len(d) for s, d in splits.items()})
    (out / "attr_classes.json").write_text(json.dumps(classes, indent=2))

    def loader(d, train):
        ds = Crops(d.path, d[[f"{h}_t" for h in HEADS]].values, args.size, train)
        return torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=train, num_workers=args.workers,
                                           pin_memory=amp, persistent_workers=args.workers > 0)

    tr = splits["train"]
    def cw(col, n):
        c = np.bincount(tr[col][tr[col] >= 0], minlength=n).astype(float)
        w = 1 / np.sqrt(np.maximum(c, 1)); return torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
    weights = {"make": cw("make_t", len(makes)), "color": None, "type": cw("type_t", len(TYPES))}

    def loss_fn(o, y):
        total = 0.0
        for k, h in enumerate(HEADS):
            m = y[:, k] >= 0
            if m.any():
                total = total + F.cross_entropy(o[h][m].float(), y[m, k], weight=weights[h])
        return total

    @torch.no_grad()
    def predict(model, dl):
        model.eval(); P = {h: [] for h in HEADS}; Y = []
        for x, y in dl:
            with torch.autocast(dev.type, enabled=amp):
                o = model(x.to(dev, non_blocking=True))
            for h in HEADS:
                P[h].append(o[h].float().softmax(1).cpu())
            Y.append(y)
        return {h: torch.cat(P[h]).numpy() for h in HEADS}, torch.cat(Y).numpy()

    def scores(P, Y):
        s = {}
        for k, h in enumerate(HEADS):
            m = Y[:, k] >= 0
            pred, true = P[h][m].argmax(1), Y[m, k]
            s[f"{h}_acc"] = float((pred == true).mean()) if m.any() else float("nan")
            s[f"{h}_f1"] = macro_f1(true, pred, len(classes[h])) if m.any() else float("nan")
        s["mean_f1"] = float(np.nanmean([s[f"{h}_f1"] for h in HEADS]))
        return s

    # ---------------------------------------------------------------- train
    model = AttrNet({h: len(c) for h, c in classes.items()}, pretrained=not args.no_imagenet).to(dev)
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": 1e-4},
                             {"params": model.heads.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler(enabled=amp)
    dl_tr, dl_va = loader(splits["train"], True), loader(splits["val"], False)
    best, stale, hist = -1.0, 0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0, tot, nb = time.time(), 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        sched.step()
        s = scores(*predict(model, dl_va))
        hist.append({"epoch": ep, "train_loss": tot / max(nb, 1), **s})
        print(f"epoch {ep:2d} loss {tot / max(nb, 1):.3f} | val F1 make {s['make_f1']:.3f} color {s['color_f1']:.3f} "
              f"type {s['type_f1']:.3f} mean {s['mean_f1']:.3f} | {time.time() - t0:.0f}s")
        if s["mean_f1"] > best:
            best, stale = s["mean_f1"], 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "img_size": args.size,
                        "mean": MEAN, "std": STD, "arch": "resnet18", "crop_pad": 0.1,
                        "epoch": ep, "val_mean_f1": best, "dataset": str(data)}, out / "attr_best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at epoch {ep}")
                break
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    # ---------------------------------------------------------------- test
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ck = torch.load(out / "attr_best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    te = splits["test"].reset_index(drop=True)
    P, Y = predict(model, loader(te, False))
    tm = scores(P, Y)
    pd.DataFrame([tm]).round(4).to_csv(out / "test_metrics.csv", index=False)
    print("\nTEST (unseen cars):", {k: round(v, 3) for k, v in tm.items()})

    te["altitude_band"] = pd.cut(te.altitude, [0, 30, 50, 1e9], right=False, labels=["15-30 m", "30-50 m", "50-80 m"])
    te["condition"] = te.weather.map(lambda w: "night" if w == "ClearNight"
                                     else "rain" if w in ("WetNoon", "HardRainNoon", "SoftRainSunset") else "day")
    rows = []
    for col in ("altitude_band", "condition"):
        for val, idx in te.groupby(col, observed=True).groups.items():
            idx = np.asarray(idx); r = {"slice": col, "value": str(val), "crops": len(idx)}
            for k, h in enumerate(HEADS):
                m = Y[idx, k] >= 0
                r[f"{h}_acc"] = round(float((P[h][idx][m].argmax(1) == Y[idx, k][m]).mean()), 4) if m.any() else None
            rows.append(r)
    bd = pd.DataFrame(rows); bd.to_csv(out / "test_breakdown.csv", index=False); print(bd.to_string(index=False))

    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(h.epoch, h.train_loss, marker="o"); ax[0].set(title="Train loss", xlabel="epoch")
    for hd in HEADS:
        ax[1].plot(h.epoch, h[f"{hd}_f1"], marker="o", label=hd)
    ax[1].set(title="Val macro-F1", xlabel="epoch", ylim=(0, 1)); ax[1].legend()
    plt.tight_layout(); plt.savefig(out / "learning_curves.png", dpi=200); plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for k, (axx, hd) in enumerate(zip(axes, HEADS)):
        m = Y[:, k] >= 0; n = len(classes[hd])
        cm = np.zeros((n, n))
        for t, p in zip(Y[m, k], P[hd][m].argmax(1)):
            cm[t, p] += 1
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        axx.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        axx.set_xticks(range(n), classes[hd], rotation=90); axx.set_yticks(range(n), classes[hd])
        axx.set(title=f"{hd} (test, row-normalized)", xlabel="predicted", ylabel="true")
        for i in range(n):
            for j in range(n):
                if cm[i, j] >= 0.01:
                    axx.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                             color="white" if cm[i, j] > 0.5 else "black")
    plt.tight_layout(); plt.savefig(out / "confusion.png", dpi=200); plt.close()
    print(f"\nSaved to {out.resolve()}")


if __name__ == "__main__":
    main()
