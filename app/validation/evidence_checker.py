from typing import List, Tuple
from openai import OpenAI
from app.config import OPENAI_API_KEY, LLM_MODEL
from app.utils.helpers import parse_llm_json

client = OpenAI(api_key=OPENAI_API_KEY)

_SYS = """Check if claims in an answer are supported by the source context.
Return ONLY JSON:
{"supported":["claim1"],"unsupported":["claim2"],"flagged_phrases":["exact phrase"]}"""

def check_evidence(answer: str, context: str) -> Tuple[List[str], List[str], List[str]]:
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role":"system","content":_SYS},
                  {"role":"user","content":
                   f"Answer:\n{answer}\n\nContext:\n{context[:3000]}\n\nReturn JSON only."}],
        max_tokens=600, temperature=0,
    )
    data = parse_llm_json(resp.choices[0].message.content)
    return (data.get("supported",[]),
            data.get("unsupported",[]),
            data.get("flagged_phrases",[]))
