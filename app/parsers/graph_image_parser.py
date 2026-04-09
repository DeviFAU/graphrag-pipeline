from app.schema.models import ParsedImage, Entity, Relation, InputType
from app.vision.multimodal_reasoner import reason_from_path, reason_from_bytes
from pathlib import Path

_HINT = ("This is a knowledge graph or network diagram. "
         "Extract all nodes as entities and all edges as directed relations. "
         "Pay attention to edge labels and arrow directions.")

def _build(raw: dict, source: str) -> ParsedImage:
    entities  = [Entity(name=e["name"], entity_type=e.get("type","concept"),
                        description=e.get("description",""), source_file=source)
                 for e in raw.get("entities",[])]
    relations = [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                          confidence=r.get("confidence",1.0), source_file=source,
                          evidence=r.get("evidence",""))
                 for r in raw.get("relations",[]) if r.get("source") and r.get("target")]
    return ParsedImage(image_id=Path(source).stem, source_file=source,
                       input_type=InputType.GRAPH_IMAGE,
                       entities=entities, relations=relations,
                       description=raw.get("description",""), raw_text=raw.get("raw_text",""))

def parse_graph_image(image_path: str) -> ParsedImage:
    return _build(reason_from_path(image_path, hint=_HINT), image_path)

def parse_graph_bytes(data: bytes, fmt: str, image_id: str, source: str) -> ParsedImage:
    result = _build(reason_from_bytes(data, fmt, hint=_HINT), source)
    result.image_id = image_id
    return result
