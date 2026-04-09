from typing import List
from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL
from app.schema.models import TextChunk, Relation
from app.utils.helpers import parse_llm_json

client = OpenAI(api_key=OPENAI_API_KEY)

_SYS = """Extract ONLY relations/relationships from text. Return ONLY JSON:
{"relations":[{"source":"A","relation":"snake_case_verb","target":"B","confidence":0.9,"evidence":"short quote"}]}
Focus on explicit relationships. Skip vague or implied ones."""

def extract_relations(chunk: TextChunk) -> List[Relation]:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"system","content":_SYS},
                  {"role":"user","content":chunk.text}],
        max_tokens=800, temperature=0,
    )
    data = parse_llm_json(resp.choices[0].message.content)
    return [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                     confidence=r.get("confidence",0.8), source_file=chunk.source_file,
                     evidence=r.get("evidence",""))
            for r in data.get("relations",[]) if r.get("source") and r.get("target")]
