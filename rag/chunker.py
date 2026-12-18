"""Recursive, structure-aware chunking with overlap."""
import re
from dataclasses import dataclass, field

SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


@dataclass
class Chunk:
    text: str
    source: str
    loc: str = ""
    id: int = -1
    meta: dict = field(default_factory=dict)


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces, out = text.split(sep), []
    for i, p in enumerate(pieces):
        p = p + (sep if i < len(pieces) - 1 else "")
        out.extend(_split(p, size, rest) if len(p) > size else [p])
    return out


def chunk_text(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text).strip()
    pieces = _split(text, size, SEPARATORS)
    chunks, cur = [], ""
    for p in pieces:
        if len(cur) + len(p) <= size:
            cur += p
        else:
            if cur.strip():
                chunks.append(cur.strip())
            tail = cur[-overlap:] if overlap else ""
            # start overlap at a word boundary
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = tail + p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks
