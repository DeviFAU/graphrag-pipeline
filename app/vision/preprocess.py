"""Resize + enhance images before sending to GPT-4o."""
import io
from pathlib import Path

try:
    from PIL import Image, ImageEnhance
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

MAX_DIM = 2048   # GPT-4o high-detail cap


def preprocess_image_path(path: str) -> bytes:
    if not PIL_AVAILABLE:
        with open(path,"rb") as f:
            return f.read()
    return _process(Image.open(path))


def preprocess_image_bytes(data: bytes) -> bytes:
    if not PIL_AVAILABLE:
        return data
    return _process(Image.open(io.BytesIO(data)))


def _process(img: "Image.Image") -> bytes:
    # Convert to RGB
    if img.mode not in ("RGB","L"):
        img = img.convert("RGB")
    # Resize if too large
    w, h = img.size
    if max(w,h) > MAX_DIM:
        ratio = MAX_DIM / max(w,h)
        img = img.resize((int(w*ratio), int(h*ratio)), Image.LANCZOS)
    # Slight sharpening for hand-drawn images
    img = ImageEnhance.Sharpness(img).enhance(1.3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
