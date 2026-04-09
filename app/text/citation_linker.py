import re
from typing import List, Dict


def extract_citations(text: str) -> List[str]:
    """Extract citation markers like [1], [Smith 2020], (Author, 2021)."""
    patterns = [
        r'\[(\d+)\]',
        r'\[([A-Z][a-z]+\s+\d{4})\]',
        r'\(([A-Z][a-z]+(?:\s+et al\.?)?,?\s+\d{4})\)',
    ]
    found = []
    for p in patterns:
        found.extend(re.findall(p, text))
    return list(set(found))


def link_citations(chunks: list, sections: Dict[str, str]) -> Dict[str, List[str]]:
    """Map each chunk_id to citations found in it."""
    mapping = {}
    for chunk in chunks:
        cites = extract_citations(chunk.text)
        if cites:
            mapping[chunk.chunk_id] = cites
    return mapping
