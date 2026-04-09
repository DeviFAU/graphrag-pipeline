from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL

client = OpenAI(api_key=OPENAI_API_KEY)

_SYS = """You are an expert Q&A assistant with access to document text and a knowledge graph.
Use BOTH sources to answer. Cite which source supports each claim.
If context is insufficient, say so clearly — do not guess."""

def generate(question: str, vector_context: str, graph_context: str) -> str:
    prompt = (
        f"Question: {question}\n\n"
        f"=== Document Context ===\n{vector_context or 'None.'}\n\n"
        f"=== Knowledge Graph Context ===\n{graph_context or 'None.'}\n\n"
        "Answer:"
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"system","content":_SYS},
                  {"role":"user","content":prompt}],
        max_tokens=1500, temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
