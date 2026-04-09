from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes

_HINT = "Focus on edges/connections between nodes. Extract all relations including undirected ones."

def detect_edges_from_path(image_path: str) -> list:
    return reason_from_path(image_path, hint=_HINT).get("relations", [])

def detect_edges_from_bytes(data: bytes, fmt: str) -> list:
    return reason_from_bytes(data, fmt, hint=_HINT).get("relations", [])
