def fuse(detections: list, transcript: str, metadata: dict) -> dict:
    return {
        "objects": detections,
        "transcript": transcript,
        "metadata": metadata or {},
        "confidence": {"overall": 0.7}
    }
