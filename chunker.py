"""Step 1: read the documents and split them into small labelled chunks.

Strategy: split at headings first, because each section covers one topic.
If a section is longer than CHUNK_WORDS, cut it into overlapping windows.
This also handles documents too long for the LLM: any length becomes small chunks,
and only the best TOP_K chunks are ever sent.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from config import CHUNK_WORDS, DOCUMENTS_DIR, OVERLAP_WORDS
from privacy import redact


@dataclass
class Chunk:
    id: str        # e.g. "note_patient_a_march#3", used as the citation
    source: str    # file name
    patient: str   # "A", "B", ... or "" for policies
    text: str


def split_long(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    words = text.split(" ")
    if len(words) <= size:
        return [text]
    pieces, start = [], 0
    while True:
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            return pieces
        start += size - overlap


def chunk_document(path):
    text = redact(path.read_text(encoding="utf-8")).strip()
    title = text.splitlines()[0].lstrip("# ").strip()
    match = re.match(r"Patient (\w+)", title)
    patient = match.group(1).upper() if match else ""

    chunks = []
    for section in re.split(r"\n(?=## )", text):
        if section.startswith("# "):      # title block: only a name and identifiers
            continue
        heading, _, body = section.partition("\n")
        for piece in split_long(body.strip()):
            # Put the title in every chunk, so it always says which patient it is about.
            label = f"{title} | {heading.lstrip('# ').strip()}"
            chunks.append(Chunk(f"{path.stem}#{len(chunks) + 1}", path.name,
                                patient, f"{label}\n{piece}"))
    if not chunks:                        # a document with no "## " headings
        body = text.partition("\n")[2].strip() or text
        for piece in split_long(body):
            chunks.append(Chunk(f"{path.stem}#{len(chunks) + 1}", path.name,
                                patient, f"{title}\n{piece}"))
    return chunks


def load_chunks(folder=DOCUMENTS_DIR):
    chunks = [c for path in sorted(Path(folder).glob("*.md")) for c in chunk_document(path)]
    if not chunks:
        raise ValueError(f"No .md documents found in {folder}")
    return chunks
