from pathlib import Path
from app.schema.models import InputType

DOC_EXTS   = {".pdf", ".txt", ".md", ".text"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

# Filename keywords → input type hint (user can override)
_ONTOLOGY_HINTS  = {"ontol", "owl", "class", "taxonomy", "hierarch", "schema"}
_HANDDRAWN_HINTS = {"hand", "sketch", "whiteboard", "draw", "rough", "draft"}
_GRAPH_HINTS     = {"graph", "kg", "network", "node", "edge", "relation", "knowledge"}


def detect_input_type(file_path: str) -> InputType:
    p    = Path(file_path)
    ext  = p.suffix.lower()
    stem = p.stem.lower()

    if ext == ".pdf":   return InputType.PDF
    if ext == ".md":    return InputType.MARKDOWN
    if ext in {".txt", ".text"}: return InputType.TEXT

    if ext in IMAGE_EXTS:
        if any(h in stem for h in _ONTOLOGY_HINTS):  return InputType.ONTOLOGY_IMAGE
        if any(h in stem for h in _HANDDRAWN_HINTS): return InputType.HANDDRAWN_GRAPH
        if any(h in stem for h in _GRAPH_HINTS):     return InputType.GRAPH_IMAGE
        return InputType.UNKNOWN_IMAGE

    return InputType.TEXT


def is_image(file_path: str) -> bool:
    return Path(file_path).suffix.lower() in IMAGE_EXTS


def is_document(file_path: str) -> bool:
    return Path(file_path).suffix.lower() in DOC_EXTS


def supported(file_path: str) -> bool:
    return Path(file_path).suffix.lower() in (DOC_EXTS | IMAGE_EXTS)
