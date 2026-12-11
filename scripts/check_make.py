import sys, cv2, pandas as pd, collections
sys.path.insert(0, "perception/models/full/artifacts")
from infer import Perception

p = Perception("perception/models/full/artifacts/det_B.pt", "perception/models/full/artifacts/attr_best.pt")
df = pd.read_csv("data/swarmscout_synth/crops/labels.csv")
makes = p.classes["make"]
print("toyota in classes:", "toyota" in makes)

import torch, numpy as np
for make in ["toyota", "tesla", "audi", "mercedes", "nissan"]:
    rows = df[(df.make == make) & (df.split == "test")].head(200)
    if rows.empty: print(make, "no test crops"); continue
    crops = np.stack([cv2.resize(cv2.imread(f"data/swarmscout_synth/crops/images/{c}"), (p.size, p.size))[:, :, ::-1]
                      for c in rows.crop])
    x = (torch.from_numpy(crops.copy()).to(p.device).permute(0, 3, 1, 2).float() / 255 - p.mean) / p.std
    with torch.no_grad():
        pred = p.attr(x)["make"].argmax(1).cpu().numpy()
    top = collections.Counter(makes[i] for i in pred).most_common(3)
    acc = np.mean([makes[i] == make for i in pred]) if make in makes else 0
    print(f"{make:9s} n={len(rows):3d}  acc={acc:.2f}  predicted as: {top}")