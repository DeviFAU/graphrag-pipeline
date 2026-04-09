from pathlib import Path
from app.inputs.file_types import supported
from app.config import MAX_IMAGE_BYTES


class ValidationError(Exception):
    pass


def validate_file(file_path: str) -> None:
    p = Path(file_path)
    if not p.exists():
        raise ValidationError(f"File not found: {file_path}")
    if not supported(file_path):
        raise ValidationError(f"Unsupported file type: {p.suffix}")
    if p.stat().st_size == 0:
        raise ValidationError(f"File is empty: {file_path}")
    if p.stat().st_size > MAX_IMAGE_BYTES:
        raise ValidationError(f"File too large (>{MAX_IMAGE_BYTES // 1024 // 1024}MB): {file_path}")


def validate_files(file_paths: list) -> list:
    valid, errors = [], []
    for fp in file_paths:
        try:
            validate_file(fp)
            valid.append(fp)
        except ValidationError as e:
            errors.append(str(e))
    if errors:
        print(f"  ⚠ Skipped {len(errors)} invalid file(s):")
        for e in errors:
            print(f"    - {e}")
    return valid
