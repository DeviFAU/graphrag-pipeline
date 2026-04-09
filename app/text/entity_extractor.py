import re, json
from typing import List
from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL
from app.schema.models import TextChunk, Entity, Relation
from app.utils.helpers import parse_llm_json

client = OpenAI(api_key=OPENAI_API_KEY)

_SYS = """Extract entities and relations from text. Return ONLY JSON:
{
  "entities": [{"name":"...","type":"concept|process|system|component","description":"..."}],
  "relations": [{"source":"...","relation":"snake_case_verb","target":"...","confidence":0.9,"evidence":"quote"}]
}
Only extract what is explicitly stated. No hallucinations."""

def extract_from_chunk(chunk: TextChunk) -> tuple[List[Entity], List[Relation]]:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"system","content":_SYS},
                  {"role":"user","content":f"Text:\n{chunk.text}\n\nReturn JSON only."}],
        max_tokens=1000, temperature=0,
    )
    data = parse_llm_json(resp.choices[0].message.content)
    entities  = [Entity(name=e["name"], entity_type=e.get("type","concept"),
                        description=e.get("description",""), source_file=chunk.source_file)
                 for e in data.get("entities",[]) if e.get("name")]
    relations = [Relation(source=r["source"], relation=r["relation"], target=r["target"],
                          confidence=r.get("confidence",0.8), source_file=chunk.source_file,
                          evidence=r.get("evidence",""))
                 for r in data.get("relations",[]) if r.get("source") and r.get("target")]
    return entities, relations


def extract_from_chunks(chunks: List[TextChunk]) -> tuple[List[Entity], List[Relation]]:
    all_entities, all_relations = [], []
    for i, chunk in enumerate(chunks, 1):
        print(f"  Text extraction {i}/{len(chunks)}", end="\r")
        try:
            e, r = extract_from_chunk(chunk)
            all_entities.extend(e)
            all_relations.extend(r)
        except Exception as ex:
            print(f"\n  ⚠ chunk {chunk.chunk_id}: {ex}")
    print(f"\n  ✓ {len(all_entities)} entities, {len(all_relations)} relations from {len(chunks)} chunks")
    return all_entities, all_relations
