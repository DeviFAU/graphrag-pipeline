import re
from pathlib import Path
from typing import List, Tuple
from app.schema.models import TextChunk, ParsedDocument, InputType
from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.utils.helpers import clean_text

_SECTION_PATTERN = re.compile(
    r'^(?:\d+\.?\s+)?(?:abstract|introduction|background|related work|methodology|'
    r'method|approach|results|evaluation|discussion|conclusion|references)',
    re.IGNORECASE | re.MULTILINE
)


def _chunk(text: str, source: str, page: int = None, section: str = None) -> List[TextChunk]:
    words  = text.split()
    chunks, idx, start = [], 0, 0
    while start < len(words):
        end  = min(start + CHUNK_SIZE, len(words))
        txt  = " ".join(words[start:end])
        if len(txt) > 30:
            chunks.append(TextChunk(
                chunk_id    = f"{Path(source).stem}_p{page or 0}_c{idx}",
                source_file = source, page=page, text=txt, section=section,
            ))
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def _detect_sections(text: str) -> List[Tuple[str, str]]:
    parts, matches = [], list(_SECTION_PATTERN.finditer(text))
    for i, m in enumerate(matches):
        start   = m.start()
        end     = matches[i+1].start() if i+1 < len(matches) else len(text)
        heading = m.group().strip().title()
        parts.append((heading, text[start:end].strip()))
    if not parts:
        parts = [("Main", text)]
    return parts


def parse_pdf(file_path: str) -> ParsedDocument:
    try:
        import PyPDF2
    except ImportError:
        raise ImportError("Run: pip install PyPDF2")

    full_text, page_chunks = "", []
    with open(file_path,"rb") as f:
        reader = PyPDF2.PdfReader(f)
        for i, page in enumerate(reader.pages, 1):
            text = clean_text(page.extract_text() or "")
            if text:
                full_text += f"\n{text}"
                page_chunks.extend(_chunk(text, file_path, page=i))

    sections = dict(_detect_sections(full_text))
    return ParsedDocument(source_file=file_path, input_type=InputType.PDF,
                          chunks=page_chunks, entities=[], relations=[], sections=sections)


def parse_text(file_path: str, itype: InputType = InputType.TEXT) -> ParsedDocument:
    with open(file_path,"r",encoding="utf-8",errors="ignore") as f:
        text = f.read()
    if itype == InputType.MARKDOWN:
        text = re.sub(r'#{1,6}\s*','', text)
        text = re.sub(r'\*{1,2}|_{1,2}','', text)
        text = re.sub(r'`{1,3}[^`]*`{1,3}','', text)
        text = re.sub(r'!\[.*?\]\(.*?\)','', text)
        text = re.sub(r'\[.*?\]\(.*?\)','', text)
    text = clean_text(text)
    sections = dict(_detect_sections(text))
    chunks   = _chunk(text, file_path)
    return ParsedDocument(source_file=file_path, input_type=itype,
                          chunks=chunks, entities=[], relations=[], sections=sections)
