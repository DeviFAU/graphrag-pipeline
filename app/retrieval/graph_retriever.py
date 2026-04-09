import networkx as nx
from app.graph.traversal import get_context_string, search_entities
from app.config import TOP_K_GRAPH, GRAPH_HOP_DEPTH


class GraphRetriever:
    def __init__(self, G: nx.DiGraph):
        self.G = G

    def get_context(self, query: str) -> str:
        return get_context_string(self.G, query, depth=GRAPH_HOP_DEPTH, top_k=TOP_K_GRAPH)

    def get_subgraph(self, query: str) -> dict:
        from app.graph.traversal import get_neighbors
        top = search_entities(self.G, query, top_k=3)
        sub = {}
        for entity, _ in top:
            sub.update(get_neighbors(self.G, entity, depth=GRAPH_HOP_DEPTH))
        return sub
