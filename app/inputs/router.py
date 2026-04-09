from typing import List, Tuple
from app.inputs.file_types import detect_input_type, is_image, is_document
from app.inputs.validators import validate_files
from app.schema.models import InputType


def route_files(file_paths: List[str]) -> Tuple[List[Tuple[str, InputType]], List[Tuple[str, InputType]]]:
    """
    Returns (doc_files, image_files) — each as list of (path, InputType).
    """
    valid = validate_files(file_paths)
    docs, images = [], []

    for fp in valid:
        itype = detect_input_type(fp)
        if is_image(fp):
            images.append((fp, itype))
        elif is_document(fp):
            docs.append((fp, itype))

    print(f"  Router: {len(docs)} document(s), {len(images)} image(s)")
    return docs, images
