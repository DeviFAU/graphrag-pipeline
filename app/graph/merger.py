from typing import List
import networkx as nx


def merge_graphs(graphs: List[nx.DiGraph]) -> nx.DiGraph:
    """Merge multiple DiGraphs into one, combining duplicate nodes/edges."""
    merged = nx.DiGraph()
    for G in graphs:
        for node, data in G.nodes(data=True):
            if merged.has_node(node):
                merged.nodes[node]["mentions"] = merged.nodes[node].get("mentions",1) + data.get("mentions",1)
                merged.nodes[node].setdefault("sources",[]).extend(data.get("sources",[]))
            else:
                merged.add_node(node, **data)

        for src, tgt, data in G.edges(data=True):
            if merged.has_edge(src, tgt):
                d = merged[src][tgt]
                d["weight"] = d.get("weight",1) + data.get("weight",1)
                for r in data.get("relations",[]):
                    if r not in d.get("relations",[]):
                        d.setdefault("relations",[]).append(r)
            else:
                merged.add_edge(src, tgt, **data)
    return merged
