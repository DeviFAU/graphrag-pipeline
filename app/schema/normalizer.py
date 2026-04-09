import re
from typing import List
from app.schema.models import Entity, Relation


def normalize_name(name: str) -> str:
    return re.sub(r'\s+', ' ', name.strip()).title()


def normalize_relation_type(rel: str) -> str:
    return re.sub(r'[\s\-]+', '_', rel.strip().lower())


def normalize_entities(entities: List[Entity]) -> List[Entity]:
    seen = {}
    result = []
    for e in entities:
        key = normalize_name(e.name).lower()
        if key not in seen:
            e.name = normalize_name(e.name)
            seen[key] = e
            result.append(e)
        else:
            # merge aliases
            seen[key].aliases.append(e.name)
    return result


def normalize_relations(relations: List[Relation]) -> List[Relation]:
    for r in relations:
        r.source   = normalize_name(r.source)
        r.target   = normalize_name(r.target)
        r.relation = normalize_relation_type(r.relation)
    return [r for r in relations if r.source and r.target and r.relation]


def dedupe_relations(relations: List[Relation]) -> List[Relation]:
    seen = set()
    result = []
    for r in relations:
        key = (r.source.lower(), r.relation, r.target.lower())
        if key not in seen:
            seen.add(key)
            result.append(r)
    return result
