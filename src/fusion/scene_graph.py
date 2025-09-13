# The function that merges vision, audio, and metadata into
# a single structured description of the emergency scene.
# src/fusion/scene_graph.py
from typing import Any, Dict, List, Optional


def fuse(
    detections: List[Dict[str, Any]],
    transcript: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "objects": detections or [],
        "transcript": transcript or "",
        "metadata": metadata or {},
        "confidence": {"overall": 0.7},
    }
