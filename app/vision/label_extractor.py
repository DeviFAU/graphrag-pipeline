from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes

def extract_labels_from_path(image_path: str) -> str:
    return reason_from_path(image_path, hint="Extract all text labels visible in the image").get("raw_text","")

def extract_labels_from_bytes(data: bytes, fmt: str) -> str:
    return reason_from_bytes(data, fmt, hint="Extract all text labels visible").get("raw_text","")
