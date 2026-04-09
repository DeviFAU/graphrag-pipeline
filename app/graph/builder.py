from typing import List
import networkx as nx
from app.schema.models import Entity, Relation


def build_graph(entities: List[Entity], relations: List[Relation]) -> nx.DiGraph:
    G = nx.DiGraph()

    for e in entities:
        key = e.name.lower()
        if G.has_node(e.name):
            G.nodes[e.name]["mentions"] = G.nodes[e.name].get("mentions", 1) + 1
        else:
            G.add_node(e.name, entity_type=e.entity_type,
                       description=e.description, sources=[e.source_file],
                       mentions=1, aliases=e.aliases)

    for r in relations:
        if not r.source or not r.target:
            continue
        if G.has_edge(r.source, r.target):
            d = G[r.source][r.target]
            d["weight"] = d.get("weight", 1) + 1
            d["confidence"] = max(d.get("confidence", 0), r.confidence)
            if r.relation not in d.get("relations", []):
                d.setdefault("relations", []).append(r.relation)
        else:
            G.add_edge(r.source, r.target,
                       relations=[r.relation],
                       weight=1,
                       confidence=r.confidence,
                       evidence=r.evidence,
                       sources=[r.source_file])
    return G
