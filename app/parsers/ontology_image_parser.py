from app.schema.models import ParsedImage, Entity, Relation, InputType
from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes
from pathlib import Path

_HINT = ("This is a formal ontology or class hierarchy diagram. "
         "Extract classes, subclasses, properties, and inheritance relations. "
         "is_a and subclass_of relations are especially important.")

def _build(raw: dict, source: str, itype: InputType) -> ParsedImage:
    entities  = [Entity(name=e["name"], entity_type=e.get("type","concept"),
                        description=e.get("description",""), source_file=source)
                 for e in raw.get("entities",[])]
    relations = [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                          confidence=r.get("confidence",1.0), source_file=source,
                          evidence=r.get("evidence",""))
                 for r in raw.get("relations",[]) if r.get("source") and r.get("target")]
    return ParsedImage(image_id=Path(source).stem, source_file=source, input_type=itype,
                       entities=entities, relations=relations,
                       description=raw.get("description",""), raw_text=raw.get("raw_text",""))

def parse_ontology_image(image_path: str) -> ParsedImage:
    raw = reason_from_path(image_path, hint=_HINT)
    return _build(raw, image_path, InputType.ONTOLOGY_IMAGE)

def parse_ontology_bytes(data: bytes, fmt: str, image_id: str, source: str) -> ParsedImage:
    raw = reason_from_bytes(data, fmt, hint=_HINT)
    result = _build(raw, source, InputType.ONTOLOGY_IMAGE)
    result.image_id = image_id
    return result
