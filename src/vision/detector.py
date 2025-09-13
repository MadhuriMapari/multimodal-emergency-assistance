from pathlib import Path
from typing import Any, Dict, List

import torch
from ultralytics import YOLO

# simple module-level cache
_MODEL = None

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_HALF = _DEVICE == "cuda"  # use fp16 on GPU


def load_model(model_name: str = "yolov8n.pt"):
    """
    Load a small YOLOv8 model (cached).
    - model_name: e.g., 'yolov8n.pt' (nano), good for CPU.
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = YOLO(model_name)
        # (optional) nothing else; 'll pass device per call
    return _MODEL


def _to_int_box(xyxy) -> List[int]:
    # xyxy is a tensor-like [x1, y1, x2, y2]; convert to plain ints
    return [int(float(v)) for v in xyxy]


def detect_objects(image_path: str) -> List[Dict[str, Any]]:
    """
    Run inference and return a list of detections:
      [{"label": str, "confidence": float, "bbox": [x1,y1,x2,y2]}, ...]
    """
    # Keep signature: image_path str
    if not Path(image_path).exists():
        # Return empty list rather than raise, so tests and pipelines are resilient
        return []

    model = load_model()
    # device=0 means first CUDA GPU; device="cpu" forces CPU
    device_arg = 0 if _DEVICE == "cuda" else "cpu"
    # Run prediction; for ultralytics YOLOv8, calling the model as a function is supported.
    results = model.predict(
        image_path, device=device_arg, verbose=False, half=_HALF  # use fp16 on GPU
    )

    dets: List[Dict[str, Any]] = []
    # results is an iterable of per-image results
    for r in results:
        names = r.names  # id -> label mapping
        # r.boxes: Boxes object; iterate over each prediction
        for box in r.boxes:
            # cls/conf are 1-element tensors; cast to python scalars
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id))
            conf = float(box.conf[0])
            xyxy = _to_int_box(box.xyxy[0].tolist())
            dets.append({"label": label, "confidence": conf, "bbox": xyxy})

    return dets
