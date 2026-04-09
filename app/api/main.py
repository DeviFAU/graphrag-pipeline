import os, shutil, tempfile
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from app.pipeline import GraphRAGPipeline
from app.config import KG_VIZ_PATH

app = FastAPI(title="GraphRAG API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

pipeline = GraphRAGPipeline()

@app.on_event("startup")
async def startup():
    try: pipeline.load()
    except Exception: pass


class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    question: str; answer: str; confidence: float
    passed_validation: bool; warning: Optional[str]
    sources: List[str]; supported_claims: List[str]
    unsupported_claims: List[str]; flagged_phrases: List[str]
    validation_notes: str; graph_context: str


@app.get("/health")
def health(): return {"status":"ok","ready":pipeline.is_ready()}

@app.get("/stats")
def stats(): return pipeline.stats()

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    ALLOWED = {".pdf",".txt",".md",".png",".jpg",".jpeg",".webp"}
    tmp = tempfile.mkdtemp()
    try:
        paths = []
        for uf in files:
            if Path(uf.filename).suffix.lower() not in ALLOWED:
                raise HTTPException(400, f"Unsupported: {uf.filename}")
            p = os.path.join(tmp, uf.filename)
            with open(p,"wb") as f: f.write(await uf.read())
            paths.append(p)
        pipeline.ingest(paths)
        s = pipeline.stats()
        return {"status":"success","files":[f.filename for f in files],
                "kg_nodes":s["kg"]["nodes"],"kg_edges":s["kg"]["edges"],"vectors":s["vector"]["total"]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not pipeline.is_ready():
        raise HTTPException(503, "Pipeline not ready. POST files to /ingest first.")
    r = pipeline.query(req.question)
    return QueryResponse(question=r.question, answer=r.answer, confidence=r.confidence,
                         passed_validation=r.passed_validation, warning=r.warning,
                         sources=r.sources, supported_claims=r.supported_claims,
                         unsupported_claims=r.unsupported_claims, flagged_phrases=r.flagged_phrases,
                         validation_notes=r.validation_notes, graph_context=r.graph_context)

@app.get("/graph/visualization")
def graph_viz():
    if not Path(KG_VIZ_PATH).exists():
        raise HTTPException(404, "No visualization yet.")
    return FileResponse(KG_VIZ_PATH, media_type="text/html")

@app.get("/graph/subgraph")
def subgraph(query: str):
    if not pipeline.is_ready(): raise HTTPException(503, "Not ready.")
    return {"query":query,"subgraph":pipeline.hr.get_subgraph(query)}
