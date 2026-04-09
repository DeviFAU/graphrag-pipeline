import base64, re, json
from pathlib import Path


def encode_image(path: str) -> tuple[str, str]:
    ext = Path(path).suffix.lower()
    mime = {".jpg":"image/jpeg",".jpeg":"image/jpeg",".png":"image/png",".webp":"image/webp"}.get(ext,"image/png")
    with open(path,"rb") as f:
        return base64.b64encode(f.read()).decode(), mime


def encode_bytes(data: bytes, fmt: str = "png") -> tuple[str, str]:
    mime = {"jpg":"image/jpeg","jpeg":"image/jpeg","png":"image/png"}.get(fmt,"image/png")
    return base64.b64encode(data).decode(), mime


def parse_llm_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*","", text.strip())
    text = re.sub(r"\s*```$","", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {}


def clean_text(text: str) -> str:
    return re.sub(r'\s+',' ', text).strip()
