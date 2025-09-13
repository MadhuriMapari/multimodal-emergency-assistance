# 🚨 Multimodal Emergency Assistance (Prototype)

Demo scaffold for a multimodal AI system that processes image(s), audio, and metadata
from emergency scenes to generate incident summaries, safety checklists, and annotated maps.

⚠️ **Disclaimer:** Prototype only — not for operational use.
# Multimodal Emergency Assistance

## Step 1 – Perception Baseline

This implements a minimal baseline:
- **YOLOv8** for object detection
- **Whisper** for speech-to-text
- `fuse()` combines detections + transcript + metadata into a single JSON

### Install

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
