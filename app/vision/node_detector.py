"""
node_detector.py — asks GPT-4o specifically about nodes/shapes
"""
from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes

def detect_nodes_from_path(image_path: str) -> list:
    result = reason_from_path(image_path, hint="Extract node/shape entities only")
    return result.get("entities", [])

def detect_nodes_from_bytes(data: bytes, fmt: str) -> list:
    result = reason_from_bytes(data, fmt, hint="Extract node/shape entities only")
    return result.get("entities", [])
