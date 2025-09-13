import json

import torch

from src.asr.whisper_infer import transcribe_audio
from src.fusion.scene_graph import fuse
from src.vision.detector import detect_objects

print("CUDA available:", torch.cuda.is_available())
dets = detect_objects("data/sample/fire.jpg")
txt = transcribe_audio("data/sample/note.mp3")  # or note.mp3 if ffmpeg is on PATH
scene = fuse(dets, txt, {"gps": [-41.3, 174.8], "ts": "2025-09-13T10:00:00Z"})
print(json.dumps(scene, indent=2))

# Save for docs/examples
with open("data/sample/scene.json", "w", encoding="utf-8") as f:
    json.dump(scene, f, indent=2)
print("Wrote data/sample/scene.json")
