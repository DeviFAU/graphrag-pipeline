from typing import Dict, List
from app.schema.models import TextChunk
from app.parsers.paper_parser import _detect_sections
from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from pathlib import Path


def parse_sections(text: str, source_file: str) -> Dict[str, List[TextChunk]]:
    """Returns {section_name: [chunks]} for structured documents."""
    sections = _detect_sections(text)
    result   = {}
    for section_name, section_text in sections:
        words  = section_text.split()
        chunks, idx, start = [], 0, 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            txt = " ".join(words[start:end])
            if len(txt) > 30:
                chunks.append(TextChunk(
                    chunk_id    = f"{Path(source_file).stem}_{section_name.lower().replace(' ','_')}_c{idx}",
                    source_file = source_file,
                    page        = None,
                    text        = txt,
                    section     = section_name,
                ))
                idx += 1
            start += CHUNK_SIZE - CHUNK_OVERLAP
        if chunks:
            result[section_name] = chunks
    return result
