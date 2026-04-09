from app.schema.models import ParsedImage, Entity, Relation, InputType
from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes
from pathlib import Path

_HINT = ("This is a hand-drawn sketch or whiteboard diagram. "
         "Despite rough lines and handwriting, extract all nodes (shapes/boxes/circles) "
         "and all arrows as directed relationships. Infer labels from handwritten text near each shape.")

def _build(raw: dict, source: str) -> ParsedImage:
    entities  = [Entity(name=e["name"], entity_type=e.get("type","concept"),
                        description=e.get("description",""), source_file=source)
                 for e in raw.get("entities",[])]
    relations = [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                          confidence=r.get("confidence",0.85), source_file=source)
                 for r in raw.get("relations",[]) if r.get("source") and r.get("target")]
    return ParsedImage(image_id=Path(source).stem, source_file=source,
                       input_type=InputType.HANDDRAWN_GRAPH,
                       entities=entities, relations=relations,
                       description=raw.get("description",""), raw_text=raw.get("raw_text",""))

def parse_handdrawn(image_path: str) -> ParsedImage:
    return _build(reason_from_path(image_path, hint=_HINT), image_path)

def parse_handdrawn_bytes(data: bytes, fmt: str, image_id: str, source: str) -> ParsedImage:
    result = _build(reason_from_bytes(data, fmt, hint=_HINT), source)
    result.image_id = image_id
    return result
