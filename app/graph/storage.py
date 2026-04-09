import json
from pathlib import Path
import networkx as nx
from app.config import KG_PATH


def save_graph(G: nx.DiGraph, path: str = KG_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(nx.node_link_data(G), f, indent=2)
    print(f"  ✓ Graph saved: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges → {path}")


def load_graph(path: str = KG_PATH) -> nx.DiGraph:
    with open(path, "r") as f:
        data = json.load(f)
    G = nx.node_link_graph(data)
    print(f"  ✓ Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def graph_stats(G: nx.DiGraph) -> dict:
    return {
        "nodes":      G.number_of_nodes(),
        "edges":      G.number_of_edges(),
        "connected":  nx.is_weakly_connected(G) if G.nodes else False,
        "avg_degree": round(sum(d for _, d in G.degree()) / max(G.number_of_nodes(),1), 2),
    }
