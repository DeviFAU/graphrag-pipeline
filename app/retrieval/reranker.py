from typing import List, Dict
from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL
from app.utils.helpers import parse_llm_json

client = OpenAI(api_key=OPENAI_API_KEY)


def rerank(query: str, results: List[Dict], top_k: int = 5) -> List[Dict]:
    """Re-rank vector results by relevance to query using LLM scoring."""
    if len(results) <= top_k:
        return results

    snippets = "\n".join(
        f"[{i}] {r['text'][:200]}" for i, r in enumerate(results)
    )
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{
            "role": "user",
            "content": (f"Query: {query}\n\nRank these passages by relevance (most→least). "
                        f"Return JSON: {{\"order\":[indices]}}\n\n{snippets}")
        }],
        max_tokens=100, temperature=0,
    )
    data  = parse_llm_json(resp.choices[0].message.content)
    order = data.get("order", list(range(len(results))))
    reranked = []
    for idx in order:
        if 0 <= idx < len(results):
            reranked.append(results[idx])
    # Add any missing
    seen = set(order)
    for i, r in enumerate(results):
        if i not in seen:
            reranked.append(r)
    return reranked[:top_k]
