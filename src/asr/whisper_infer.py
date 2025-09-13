import shutil
from pathlib import Path
from typing import Optional

import torch
import whisper

# module-level cache
_MODEL = None

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_FP16 = _DEVICE == "cuda"  # only use fp16 on GPU


def _get_model(name: str = "base"):
    """
    Load and cache a Whisper model.
    - Use 'tiny' for faster CPU, 'base' for a bit more accuracy.
    """
    global _MODEL
    if _MODEL is None:
        _MODEL = whisper.load_model(name, device=_DEVICE)
    return _MODEL


def transcribe_audio(path: str) -> str:
    """
    Return plain-text transcription for the given audio file path.
    Keeps the same signature used in tests.
    """
    p = Path(path)
    if not p.exists():
        return ""

    # If compressed format and no ffmpeg, fail gracefully
    if (
        p.suffix.lower() in {".mp3", ".mp4", ".m4a", ".aac", ".flac", ".ogg"}
        and shutil.which("ffmpeg") is None
    ):
        return ""

    model = _get_model()  # model = _get_model('tiny')
    try:
        # On GPU, fp16=True is faster; CPU falls back to fp32 automatically.
        out = model.transcribe(str(p), fp16=_FP16)
    except FileNotFoundError:
        return ""
    except Exception:
        return ""

    text: Optional[str] = out.get("text", "") if isinstance(out, dict) else ""
    return (text or "").strip()
