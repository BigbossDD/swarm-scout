"""SwarmScout perception: YOLO11n vehicle detector + ResNet18 make/color/type classifier.

    from infer import Perception
    perception = Perception("det_best.pt", "attr_best.pt", device="cuda")
    detections = perception(frame_bgr)      # list of dicts, one per vehicle
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from ultralytics import YOLO

DET_CLASSES = ["car", "van", "truck", "bus", "motor"]


class AttrNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.backbone = torchvision.models.resnet18(weights=None)
        feat = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.dropout = nn.Dropout(0.2)
        self.heads = nn.ModuleDict({f"h_{h}": nn.Linear(feat, n) for h, n in n_classes.items()})  # "type" clashes with Module.type

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return {k[2:]: head(f) for k, head in self.heads.items()}


class Perception:
    def __init__(self, det_weights: str, attr_weights: str, device: str = "cuda",
                 conf: float = 0.25, iou: float = 0.5, imgsz: int = 640):
        self.device = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.det = YOLO(det_weights)
        ck = torch.load(attr_weights, map_location="cpu", weights_only=False)
        self.classes, self.size, self.pad = ck["classes"], ck["img_size"], ck.get("crop_pad", 0.1)
        self.attr = AttrNet({h: len(c) for h, c in self.classes.items()})
        self.attr.load_state_dict(ck["state_dict"])
        self.attr.to(self.device).eval()
        self.mean = torch.tensor(ck["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(ck["std"], device=self.device).view(1, 3, 1, 1)

    def _crop(self, frame, x0, y0, x1, y1):
        H, W = frame.shape[:2]
        px, py = int(self.pad * (x1 - x0)), int(self.pad * (y1 - y0))
        c = frame[max(0, y0 - py):min(H, y1 + py + 1), max(0, x0 - px):min(W, x1 + px + 1)]
        c = cv2.resize(c, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return c[:, :, ::-1]                                     # BGR -> RGB

    @torch.inference_mode()
    def __call__(self, frame_bgr: np.ndarray) -> list:
        H, W = frame_bgr.shape[:2]
        r = self.det.predict(frame_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                             device=self.device, verbose=False)[0]
        if len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, W - 1)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, H - 1)
        boxes = xyxy.round().astype(int)
        confs, cls = r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)

        crops = np.stack([self._crop(frame_bgr, *b) for b in boxes])
        x = torch.from_numpy(crops.copy()).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - self.mean) / self.std
        probs = {h: p.float().softmax(1).cpu().numpy() for h, p in self.attr(x).items()}

        out = []
        for i, b in enumerate(boxes):
            d = {"box": tuple(int(v) for v in b), "cls": DET_CLASSES[cls[i]], "det_conf": float(confs[i])}
            for h, names in self.classes.items():
                d[h] = {n: float(p) for n, p in zip(names, probs[h][i])}
            out.append(d)
        return out
