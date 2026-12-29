import torch
import torch.nn as nn
from pathlib import Path
import sys
import time
from ultralytics import YOLO, RTDETR
from ultralytics.nn import tasks


# =========================================================
# CID BLOCK
# =========================================================

# class CIDBlock(nn.Module):

#     def __init__(self, channels):
#         super().__init__()

#         self.channels = channels

#         # Spatial attention
#         self.spatial_attention = nn.Sequential(
#             nn.Conv2d(
#                 channels,
#                 channels,
#                 kernel_size=3,
#                 padding=1,
#                 groups=channels,
#                 bias=False
#             ),
#             nn.BatchNorm2d(channels),
#             nn.Sigmoid()
#         )

#         # Foreground branch
#         self.foreground_branch = nn.Sequential(
#             nn.Conv2d(
#                 channels,
#                 channels,
#                 kernel_size=3,
#                 padding=2,
#                 dilation=2,
#                 bias=False
#             ),
#             nn.BatchNorm2d(channels),
#             nn.SiLU()
#         )

#         # Interference branch
#         self.interference_branch = nn.Sequential(
#             nn.Conv2d(
#                 channels,
#                 channels,
#                 kernel_size=3,
#                 padding=4,
#                 dilation=4,
#                 bias=False
#             ),
#             nn.BatchNorm2d(channels),
#             nn.SiLU()
#         )

#         # Learnable fusion weights
#         self.alpha = nn.Parameter(
#             torch.tensor(1.0)
#         )

#         self.beta = nn.Parameter(
#             torch.tensor(1.0)
#         )

#         # Projection
#         self.projection = nn.Sequential(
#             nn.Conv2d(
#                 channels,
#                 channels,
#                 kernel_size=1,
#                 bias=False
#             ),
#             nn.BatchNorm2d(channels),
#             nn.SiLU()
#         )

#     def forward(self, x):

#         identity = x

#         # Spatial attention
#         attention = self.spatial_attention(x)

#         x_att = x * attention

#         # Two branches
#         foreground = self.foreground_branch(x_att)

#         interference = self.interference_branch(x_att)

#         # Fusion
#         fused = (
#             self.alpha * foreground
#             + self.beta * interference
#         )

#         # Projection
#         fused = self.projection(fused)

#         # Residual connection
#         output = identity + fused

#         return output

class CIDBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.channels = channels

        # Reduce channels
        self.reduce = nn.Sequential(
            nn.Conv2d(
                channels,
                channels // 2,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

        # Foreground mask
        self.mask = nn.Conv2d(
            channels // 2,
            1,
            kernel_size=1
        )

        # Foreground branch
        self.fg = nn.Sequential(
            nn.Conv2d(
                channels // 2,
                channels // 2,
                kernel_size=3,
                padding=1,
                groups=channels // 2,
                bias=False
            ),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

        # Background/context branch
        self.bg = nn.Sequential(
            nn.Conv2d(
                channels // 2,
                channels // 2,
                kernel_size=3,
                padding=3,
                dilation=3,
                groups=channels // 2,
                bias=False
            ),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

        # Fusion
        self.mix = nn.Sequential(
            nn.Conv2d(
                channels,
                channels // 2,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels // 2),
            nn.SiLU()
        )

        # Projection
        self.proj = nn.Sequential(
            nn.Conv2d(
                channels // 2,
                channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):

        identity = x

        reduced = self.reduce(x)

        attention = torch.sigmoid(
            self.mask(reduced)
        )

        foreground = self.fg(reduced)
        background = self.bg(reduced)

        foreground = foreground * attention
        background = background * (1 - attention)

        fused = torch.cat(
            [foreground, background],
            dim=1
        )

        fused = self.mix(fused)

        output = self.proj(fused)

        return identity + output

# =========================================================
# REGISTER CID BLOCK WITH ULTRALYTICS
# =========================================================

tasks.CIDBlock = CIDBlock

# The trained checkpoint was saved from a notebook where
# CIDBlock lived in the __main__ module.
import __main__

__main__.CIDBlock = CIDBlock

# =========================================================
# MODEL REGISTRY  (add more models here)
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# cid_block.py lives in the project root; the RT-DETR checkpoint imports it by name
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
import cid_block  # noqa: E402,F401  (must be importable before loading best_rtdetr.pt)

MODELS = {
    "YOLO11n": {"file": "yolo11n.pt", "loader": YOLO},
    "RT-DETR-L": {"file": "rtdetr_l.pt", "loader": RTDETR},
    "YOLO11s + CID": {"file": "best.pt", "loader": YOLO},
    "RT-DETR-L + CID": {"file": "best_rtdetr.pt", "loader": RTDETR},
}
DEFAULT_MODEL = "YOLO11s + CID"

_cache = {}


def get_model(name=DEFAULT_MODEL):
    if name not in _cache:
        spec = MODELS[name]
        path = BASE_DIR / spec["file"]
        if not path.exists():
            raise FileNotFoundError(f"Model not found:\n{path}")
        print(f"Loading {name}...")
        _cache[name] = spec["loader"](str(path))
        print(f"{name} loaded.")
    return _cache[name]


# =========================================================
# OBJECT DETECTION
# =========================================================

def detect_objects(image, confidence_threshold=0.5, model_name=DEFAULT_MODEL):
    model = get_model(model_name)

    t0 = time.perf_counter()
    prediction = model.predict(
        source=image, imgsz=640, conf=confidence_threshold, verbose=False
    )[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    results = []
    if prediction.boxes is not None:
        for box in prediction.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            class_id = int(box.cls[0].item())
            results.append({
                "class": prediction.names[class_id],
                "confidence": float(box.conf[0].item()),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
            })

    metrics = {
        "Model": model_name,
        "Objects Detected": len(results),
        "Confidence Threshold": confidence_threshold,
        "Inference (ms)": round(elapsed_ms, 1),
    }
    return results, metrics
