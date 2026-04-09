"""
multimodal_reasoner.py
Single GPT-4o vision call used by every image parser.
Returns structured dict: {entities, relations, description, raw_text}
"""
from openai import OpenAI
from app.config import OPENAI_API_KEY, VISION_MODEL, IMAGE_DETAIL
from app.utils.helpers import encode_image, encode_bytes, parse_llm_json
from app.vision.preprocess import preprocess_image_path, preprocess_image_bytes

client = OpenAI(api_key=OPENAI_API_KEY)

_SYSTEM = """You extract structured knowledge from diagrams and graphs.
Return ONLY valid JSON:
{
  "entities": [
    {"name": "EntityName", "type": "concept|process|system|component", "description": "..."}
  ],
  "relations": [
    {"source": "A", "relation": "relation_type", "target": "B", "confidence": 0.95, "evidence": "brief reason"}
  ],
  "description": "One paragraph: what this image shows in plain English.",
  "raw_text": "All visible text labels in the image, comma separated."
}
Rules:
- Arrows define directed relations: tail→head means source→target
- Every arrow = one relation triple
- If arrow has no label, infer best relation type from context
- relation types: use snake_case verbs (e.g. is_a, part_of, uses, produces, causes, depends_on, related_to)
- Extract ALL visible nodes/shapes as entities
- No OWL, no RDF — plain human-readable English only"""


def _call(b64: str, mime: str, hint: str) -> dict:
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role":"system","content":_SYSTEM},
            {"role":"user","content":[
                {"type":"text","text": f"Image type: {hint}\nExtract all entities and relationships. Return JSON only."},
                {"type":"image_url","image_url":{"url":f"data:{mime};base64,{b64}","detail":IMAGE_DETAIL}},
            ]}
        ],
        max_tokens=2000, temperature=0,
    )
    return parse_llm_json(resp.choices[0].message.content)


def reason_from_path(image_path: str, hint: str = "knowledge graph diagram") -> dict:
    data = preprocess_image_path(image_path)
    b64, mime = encode_bytes(data, "png")
    return _call(b64, mime, hint)


def reason_from_bytes(image_bytes: bytes, fmt: str, hint: str = "diagram") -> dict:
    data = preprocess_image_bytes(image_bytes)
    b64, mime = encode_bytes(data, "png")
    return _call(b64, mime, hint)
