"""
config.py — Central configuration. All settings loaded from .env
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR     = Path(__file__).parent.parent
APP_DIR      = ROOT_DIR / "app"
OUTPUTS_DIR  = ROOT_DIR / "outputs"
MODELS_DIR   = ROOT_DIR / "models"

for d in [OUTPUTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── OpenAI ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL        = os.getenv("LLM_MODEL",        "gpt-4o-mini")   # text tasks
VISION_MODEL     = os.getenv("VISION_MODEL",      "gpt-4o")        # image tasks
EMBEDDING_MODEL = "local"
EMBEDDING_DIM   = 384

# ── Chunking ────────────────────────────────────────────────────────────────
CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE",    "512"))
CHUNK_OVERLAP    = int(os.getenv("CHUNK_OVERLAP", "64"))

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K_VECTOR     = int(os.getenv("TOP_K_VECTOR",  "5"))
TOP_K_GRAPH      = int(os.getenv("TOP_K_GRAPH",   "3"))
GRAPH_HOP_DEPTH  = int(os.getenv("GRAPH_HOP_DEPTH","2"))

# ── Storage ──────────────────────────────────────────────────────────────────
FAISS_INDEX_PATH = str(OUTPUTS_DIR / "faiss.index")
FAISS_META_PATH  = str(OUTPUTS_DIR / "faiss_meta.json")
KG_PATH          = str(OUTPUTS_DIR / "knowledge_graph.json")
KG_VIZ_PATH      = str(OUTPUTS_DIR / "kg_visualization.html")

# ── Validation ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))

# ── Image parsing ─────────────────────────────────────────────────────────────
IMAGE_DETAIL     = os.getenv("IMAGE_DETAIL", "high")   # "low" | "high" | "auto"
MAX_IMAGE_BYTES  = 20 * 1024 * 1024                    # 20 MB GPT-4o limit
