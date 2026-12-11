import sys, time, glob
import cv2, numpy as np, torch
sys.path.insert(0, "perception/models/full/artifacts")
from infer import Perception

ART = "perception/models/full/artifacts/"
frames = [cv2.imread(p) for p in sorted(glob.glob("data/swarmscout_synth/detection/images/test/*.jpg"))[:50]]

for det in ["det_B.pt", "det_best.pt"]:          # B (deploy) vs C
    p = Perception(ART + det, ART + "attr_best.pt", device="cuda")
    for f in frames[:10]: p(f)                     # warm-up
    t = []
    for f in frames * 4:
        torch.cuda.synchronize(); s = time.perf_counter(); n = len(p(f)); torch.cuda.synchronize()
        t.append((time.perf_counter() - s) * 1000)
    t = np.array(t)
    print(f"{det:12s} mean {t.mean():5.1f} ms | p95 {np.percentile(t,95):5.1f} ms | "
          f"{'PASS' if np.percentile(t,95) <= 50 else 'FAIL'} (50 ms)")