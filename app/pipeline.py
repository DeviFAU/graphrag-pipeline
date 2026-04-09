from typing import List, Optional
import networkx as nx

from app.inputs.router import route_files
from app.schema.models import InputType, QueryResult
from app.schema.normalizer import normalize_entities, normalize_relations, dedupe_relations
from app.parsers.paper_parser import parse_pdf, parse_text
from app.parsers.ontology_image_parser import parse_ontology_image, parse_ontology_bytes
from app.parsers.handdrawn_graph_parser import parse_handdrawn, parse_handdrawn_bytes
from app.parsers.graph_image_parser import parse_graph_image, parse_graph_bytes
from app.vision.multimodal_reasoner import reason_from_path
from app.text.entity_extractor import extract_from_chunks
from app.graph.builder import build_graph
from app.graph.merger import merge_graphs
from app.graph.storage import save_graph, load_graph, graph_stats
from app.graph.visualization import visualize
from app.retrieval.vector_store import VectorStore
from app.retrieval.hybrid_retriever import HybridRetriever
from app.generation.answer_generator import generate
from app.validation.hallucination_detector import validate
from app.config import KG_PATH, FAISS_INDEX_PATH


# ── Image parser dispatch ──────────────────────────────────────────────────

def _parse_image(path: str, itype: InputType):
    if itype == InputType.ONTOLOGY_IMAGE:  return parse_ontology_image(path)
    if itype == InputType.HANDDRAWN_GRAPH: return parse_handdrawn(path)
    if itype == InputType.GRAPH_IMAGE:     return parse_graph_image(path)
    # unknown — let GPT-4o decide
    from app.schema.models import Entity, Relation, ParsedImage
    from pathlib import Path
    raw = reason_from_path(path, hint="Identify and extract all entities and relationships from this diagram.")
    entities  = [Entity(name=e["name"], entity_type=e.get("type","concept"), source_file=path)
                 for e in raw.get("entities",[])]
    relations = [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                          confidence=r.get("confidence",0.9), source_file=path)
                 for r in raw.get("relations",[]) if r.get("source") and r.get("target")]
    return ParsedImage(image_id=Path(path).stem, source_file=path, input_type=itype,
                       entities=entities, relations=relations,
                       description=raw.get("description",""), raw_text=raw.get("raw_text",""))


class GraphRAGPipeline:
    def __init__(self):
        self.G:    Optional[nx.DiGraph]      = None
        self.vs:   VectorStore               = VectorStore()
        self.hr:   Optional[HybridRetriever] = None
        self._ready = False

    # ── Ingest ─────────────────────────────────────────────────────────────

    def ingest(self, files: List[str]):
        print("\n" + "="*55)
        print("  GraphRAG — Ingestion")
        print("="*55)

        doc_files, image_files = route_files(files)
        all_entities, all_relations, all_chunks, graphs = [], [], [], []

        # ── Documents ──────────────────────────────────────────────────────
        if doc_files:
            print(f"\n[1] Parsing {len(doc_files)} document(s)...")
            for path, itype in doc_files:
                doc = parse_pdf(path) if itype == InputType.PDF else parse_text(path, itype)
                all_chunks.extend(doc.chunks)
                print(f"  ✓ {path} → {len(doc.chunks)} chunks, {len(doc.sections)} sections")

            print(f"\n[2] Extracting entities from {len(all_chunks)} chunks...")
            ents, rels = extract_from_chunks(all_chunks)
            all_entities.extend(ents)
            all_relations.extend(rels)

        # ── Images ─────────────────────────────────────────────────────────
        if image_files:
            print(f"\n[3] Parsing {len(image_files)} image(s) with GPT-4o vision...")
            for path, itype in image_files:
                try:
                    result = _parse_image(path, itype)
                    all_entities.extend(result.entities)
                    all_relations.extend(result.relations)
                    if result.description:
                        self.vs.add_image_text(result.description, path, result.image_id)
                    print(f"  ✓ {path} → {len(result.entities)} entities, {len(result.relations)} relations")
                except Exception as e:
                    print(f"  ✗ {path}: {e}")

        # ── Normalize + Build KG ───────────────────────────────────────────
        print(f"\n[4] Building knowledge graph...")
        all_entities  = normalize_entities(all_entities)
        all_relations = dedupe_relations(normalize_relations(all_relations))
        self.G        = build_graph(all_entities, all_relations)

        # ── Vector index ───────────────────────────────────────────────────
        if all_chunks:
            print(f"\n[5] Building vector index...")
            self.vs.add_chunks(all_chunks)

        # ── Save ───────────────────────────────────────────────────────────
        save_graph(self.G)
        self.vs.save()
        visualize(self.G)

        self.hr     = HybridRetriever(self.vs, self.G)
        self._ready = True

        s = graph_stats(self.G)
        print(f"\n{'='*55}")
        print(f"  ✅ Done!  Nodes:{s['nodes']}  Edges:{s['edges']}  Vectors:{self.vs.stats()['total']}")
        print(f"{'='*55}\n")

    # ── Load ───────────────────────────────────────────────────────────────

    def load(self):
        self.G  = load_graph(KG_PATH)
        self.vs.load()
        self.hr     = HybridRetriever(self.vs, self.G)
        self._ready = True

    # ── Query ──────────────────────────────────────────────────────────────

    def query(self, question: str) -> QueryResult:
        if not self._ready:
            raise RuntimeError("Pipeline not ready. Call ingest() or load() first.")

        ctx    = self.hr.retrieve(question)
        answer = generate(question, ctx["vector_context"], ctx["graph_context"])
        val    = validate(question, answer, ctx["vector_context"], ctx["graph_context"])

        return QueryResult(
            question          = question,
            answer            = answer,
            confidence        = val["confidence"],
            passed_validation = val["passed_validation"],
            warning           = val["warning"],
            sources           = ctx["sources"],
            graph_context     = ctx["graph_context"],
            vector_results    = ctx["vector_results"],
            supported_claims  = val["supported_claims"],
            unsupported_claims= val["unsupported_claims"],
            flagged_phrases   = val["flagged_phrases"],
            validation_notes  = val["validation_notes"],
        )

    def is_ready(self) -> bool: return self._ready

    def stats(self) -> dict:
        return {"kg": graph_stats(self.G) if self.G else {}, "vector": self.vs.stats(), "ready": self._ready}
