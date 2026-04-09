from typing import List, Dict
import networkx as nx
from app.retrieval.vector_store import VectorStore
from app.retrieval.graph_retriever import GraphRetriever
from app.retrieval.reranker import rerank
from app.config import TOP_K_VECTOR


class HybridRetriever:
    def __init__(self, vs: VectorStore, G: nx.DiGraph):
        self.vs   = vs
        self.gr   = GraphRetriever(G)

    def retrieve(self, query: str) -> Dict:
        vec_results   = self.vs.search(query, top_k=TOP_K_VECTOR)
        vec_reranked  = rerank(query, vec_results)
        graph_context = self.gr.get_context(query)

        vector_context = "\n\n".join(
            f"[{i+1}] {r.get('source_file','?')} p.{r.get('page','?')} "
            f"(score:{r.get('score',0):.2f})\n{r.get('text','')}"
            for i, r in enumerate(vec_reranked)
        )
        return {
            "vector_results":  vec_reranked,
            "vector_context":  vector_context,
            "graph_context":   graph_context,
            "sources": list({r["source_file"] for r in vec_reranked if r.get("source_file")}),
        }

    def get_subgraph(self, query: str) -> dict:
        return self.gr.get_subgraph(query)
