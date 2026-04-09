from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any


class InputType(str, Enum):
    PDF             = "pdf"
    TEXT            = "text"
    MARKDOWN        = "markdown"
    ONTOLOGY_IMAGE  = "ontology_image"
    HANDDRAWN_GRAPH = "handdrawn_graph"
    GRAPH_IMAGE     = "graph_image"
    UNKNOWN_IMAGE   = "unknown_image"


@dataclass
class TextChunk:
    chunk_id:    str
    source_file: str
    page:        Optional[int]
    text:        str
    section:     Optional[str] = None
    metadata:    Dict = field(default_factory=dict)


@dataclass
class Entity:
    name:        str
    entity_type: str = "concept"       # concept | process | system | component | person | place
    description: str = ""
    source_file: str = ""
    aliases:     List[str] = field(default_factory=list)


@dataclass
class Relation:
    source:      str
    relation:    str
    target:      str
    confidence:  float = 1.0
    source_file: str = ""
    evidence:    str = ""              # text snippet supporting this relation


@dataclass
class ParsedImage:
    image_id:    str
    source_file: str
    input_type:  InputType
    entities:    List[Entity]
    relations:   List[Relation]
    description: str                   # human-readable summary of what the image shows
    raw_text:    str = ""              # any text visible in the image


@dataclass
class ParsedDocument:
    source_file: str
    input_type:  InputType
    chunks:      List[TextChunk]
    entities:    List[Entity]
    relations:   List[Relation]
    sections:    Dict[str, str] = field(default_factory=dict)


@dataclass
class QueryResult:
    question:          str
    answer:            str
    confidence:        float
    passed_validation: bool
    sources:           List[str]
    warning:           Optional[str]
    graph_context:     str
    vector_results:    List[Dict]
    supported_claims:  List[str] = field(default_factory=list)
    unsupported_claims:List[str] = field(default_factory=list)
    flagged_phrases:   List[str] = field(default_factory=list)
    validation_notes:  str = ""
