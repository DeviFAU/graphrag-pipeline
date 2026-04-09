from pathlib import Path
import networkx as nx
from app.config import KG_VIZ_PATH


def visualize(G: nx.DiGraph, output_path: str = KG_VIZ_PATH, max_nodes: int = 150):
    try:
        from pyvis.network import Network
    except ImportError:
        print("  ⚠ pip install pyvis"); return

    net = Network(height="750px", width="100%", bgcolor="#1a1a2e",
                  font_color="#fff", directed=True)
    net.set_options('{"physics":{"forceAtlas2Based":{"gravitationalConstant":-50},'
                    '"solver":"forceAtlas2Based"},'
                    '"edges":{"smooth":{"type":"curvedCW","roundness":0.2}}}')

    nodes  = list(G.nodes)[:max_nodes]
    degree = dict(G.degree())

    # Color by entity_type
    type_colors = {"concept":"#4a90e2","process":"#27ae60","system":"#e74c3c",
                   "component":"#f39c12","person":"#9b59b6","default":"#4a90e2"}

    for n in nodes:
        d    = G.nodes[n]
        size = max(10, min(40, degree.get(n,1) * 5))
        col  = type_colors.get(d.get("entity_type","default"), type_colors["default"])
        net.add_node(n, label=n, size=size, color=col,
                     title=f"{n}\nType: {d.get('entity_type','?')}\n{d.get('description','')}")

    for s, t, d in G.edges(data=True):
        if s in nodes and t in nodes:
            label = d.get("relations",["→"])[0]
            net.add_edge(s, t, label=label, title=label, color="#7f8c8d")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(output_path)
    print(f"  ✓ Visualization saved → {output_path}")
