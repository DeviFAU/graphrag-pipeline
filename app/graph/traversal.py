from typing import Dict, List, Tuple, Set
import networkx as nx


def get_neighbors(G: nx.DiGraph, entity: str, depth: int = 2) -> Dict:
    if entity not in G:
        return {}
    subgraph, visited, frontier = {}, set(), {entity}

    for _ in range(depth):
        nxt = set()
        for node in frontier:
            if node in visited: continue
            visited.add(node)
            out = [{"target": t, "relation": d.get("relations",["related_to"])[0], "weight": d.get("weight",1)}
                   for _, t, d in G.out_edges(node, data=True)]
            inc = [{"source": s, "relation": d.get("relations",["related_to"])[0], "incoming": True}
                   for s, _, d in G.in_edges(node, data=True)]
            subgraph[node] = out + inc
            nxt.update(e["target"] for e in out)
        frontier = nxt - visited

    return subgraph


def search_entities(G: nx.DiGraph, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
    q = query.lower()
    matches = []
    max_deg = max((d for _, d in G.degree()), default=1)

    for node in G.nodes:
        nl = node.lower()
        if q == nl:                  score = 1.0
        elif q in nl or nl in q:     score = 0.7
        else:
            tokens    = q.split()
            hit_ratio = sum(1 for t in tokens if t in nl) / max(len(tokens),1)
            if hit_ratio == 0: continue
            score = hit_ratio * 0.5
        score += 0.1 * (G.degree(node) / max_deg)
        matches.append((node, min(score, 1.0)))

    return sorted(matches, key=lambda x: x[1], reverse=True)[:top_k]


def get_context_string(G: nx.DiGraph, query: str, depth: int = 2, top_k: int = 3) -> str:
    top = search_entities(G, query, top_k=top_k)
    if not top: return ""
    lines = ["[Knowledge Graph Context]"]
    for entity, _ in top:
        nb = get_neighbors(G, entity, depth=depth)
        if not nb: continue
        lines.append(f"\nEntity: {entity}")
        for item in nb.get(entity, []):
            if "target" in item:
                lines.append(f"  → {item['relation']} → {item['target']}")
            elif item.get("incoming"):
                lines.append(f"  ← {item['relation']} ← {item['source']}")
    return "\n".join(lines)
