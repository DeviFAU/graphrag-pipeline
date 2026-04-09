"""
arrow_detector.py — asks GPT-4o to focus on arrow directions
"""
from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes

_HINT = ("Focus on arrows and their directions. "
         "For each arrow: identify the tail (source) and arrowhead (target). "
         "Return the directed relations.")

def detect_arrows_from_path(image_path: str) -> list:
    result = reason_from_path(image_path, hint=_HINT)
    return result.get("relations", [])

def detect_arrows_from_bytes(data: bytes, fmt: str) -> list:
    result = reason_from_bytes(data, fmt, hint=_HINT)
    return result.get("relations", [])
