# 🧠 GraphRAG Pipeline

Hybrid knowledge graph + vector search Q&A over technical documents, ontology diagrams, and hand-drawn graphs.

## Architecture

```
Input (PDF / TXT / MD / PNG / JPG)
         ↓
   Input Router  ←── detects file type automatically
    ├── Documents → chunk → entity/relation extraction (GPT-4o-mini)
    └── Images    → GPT-4o Vision → entities + directed relations
              ↓
     Schema Normalizer (dedupe, normalize names)
              ↓
       Knowledge Graph (NetworkX)
              ↓
    ┌──────────┴──────────────┐
FAISS Vector Search    Graph Traversal
  (semantic similarity)  (multi-hop)
    └──────────┬──────────────┘
               ↓
        Reranker (LLM)
               ↓
     Answer Generator (GPT-4o-mini)
               ↓
      Validation Agent
  (evidence check + confidence score)
               ↓
  Answer + Confidence + Sources + Warnings
```

## Image Input Support

| Image Type | How it's parsed |
|---|---|
| Ontology diagram | GPT-4o extracts classes, subclass_of, properties |
| Hand-drawn graph | GPT-4o reads rough shapes + arrows |
| KG / network screenshot | GPT-4o extracts nodes + directed edges |
| Unknown image | GPT-4o figures it out |

Arrow direction = relation direction. No YOLO needed.

## Setup

```bash
git clone https://github.com/yourname/graphrag-pipeline
cd graphrag-pipeline
pip install -r requirements.txt
cp .env.example .env   # add your OpenAI API key
```

## Run

```bash
# Streamlit UI (recommended)
streamlit run app/ui/app.py

# FastAPI
uvicorn app.api.main:app --reload --port 8000
```

## Usage

1. Open `http://localhost:8501`
2. Upload any mix of PDFs, images, text files
3. Click **Build Pipeline**
4. Ask questions in the chat

## Project Structure

```
app/
├── config.py
├── pipeline.py              ← master orchestrator
├── inputs/                  ← routing + validation
├── parsers/                 ← per-type document parsers
├── vision/                  ← GPT-4o vision pipeline
├── text/                    ← chunking + entity extraction
├── schema/                  ← data models + normalizer
├── graph/                   ← NetworkX KG build/query/viz
├── retrieval/               ← FAISS + graph + hybrid + reranker
├── generation/              ← answer generator
├── validation/              ← hallucination detection
├── api/main.py              ← FastAPI
└── ui/app.py                ← Streamlit
```

## Stack

- **LLM**: GPT-4o-mini (text), GPT-4o (vision)
- **Vector search**: FAISS
- **Knowledge graph**: NetworkX + PyVis
- **API**: FastAPI
- **UI**: Streamlit
## Demo
![GraphRAG Demo](screenshot.png)
<img width="1875" height="989" alt="image" src="https://github.com/user-attachments/assets/6b117c08-9807-4932-909a-90bd40b71daa" />

## License
MIT
