"""Heading + table-aware chunker for the NAGA rules markdown (Option B).

Rules:
- Major sections ("anchors") set ruleset/division metadata. They are matched
  in TOC order with a forward-only cursor, so the repeated
  "ADULT MEN. WOMEN. ..." heading maps to no_gi the first time and gi the second.
- Every `##` heading starts a new prose chunk (no overlap).
- Tables are atomic chunks. Table fragments split by PDF page breaks
  (only blank / image lines between, same column count) are stitched back together.
- Tiny chunks (captions, footnotes) are merged into the previous chunk of the
  same major section.
- Oversized prose is split on paragraph / line boundaries, repeating the headings.

Run standalone for a preview:  python -m app.chunk --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CHUNKER_VERSION = "1.0"

MIN_WORDS = 40   # smaller prose chunks get merged into the previous chunk
MAX_WORDS = 500  # larger prose chunks get split (~650-700 tokens)

RULESETS = ("no_gi", "gi", "general")
DIVISIONS = {
    "no_gi": ["kids", "teens", "adults_masters_execs"],
    "gi": ["kids", "teens", "white", "blue", "purple", "brown_black"],
}
ALL_DIVISIONS = sorted({d for ds in DIVISIONS.values() for d in ds})

# (normalized heading, ruleset, divisions, human label) in document order.
ANCHORS = [
    ("NO GI RULES", "no_gi", ["all"], "NO GI RULES"),
    ("ADULT MEN. WOMEN. MASTERS. DIRECTORS & EXECUTIVES", "no_gi",
     ["adults_masters_execs"], "NO GI ADULT, MASTERS, DIRECTORS & EXECUTIVES"),
    ("TEENS NO GI", "no_gi", ["teens"], "NO GI TEENS"),
    ("KIDS NO GI", "no_gi", ["kids"], "NO GI KIDS"),
    ("GI RULES", "gi", ["all"], "GI RULES"),
    ("ADULT MEN. WOMEN. MASTERS. DIRECTORS & EXECUTIVES", "gi",
     ["white", "blue", "purple", "brown_black"], "GI ADULT, MASTERS, DIRECTORS & EXECUTIVES"),
    ("TEENS GI", "gi", ["teens"], "GI TEENS"),
    ("KIDS GI", "gi", ["kids"], "GI KIDS"),
]

# Belt sub-sections inside the GI adult section (heading prefix -> divisions).
GI_ADULT_BELTS = [
    ("WHITE BELT ", ["white"]),
    ("BLUE & PURPLE BELT ", ["blue", "purple"]),
    ("BROWN & BLACK BELT ", ["brown_black"]),
]

_IMAGE_RE = re.compile(r"^\s*<!--\s*image\s*-->\s*$")
_SEPARATOR_RE = re.compile(r"^\|[\s:\-|]+\|$")


def _norm(heading: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(heading)).strip().upper()


def _words(text: str) -> int:
    return len(text.split())


# --------------------------------------------------------------------------- blocks

@dataclass
class Block:
    kind: str                      # heading | table | text
    lines: list[str]
    line_no: int                   # 1-based line in the source markdown

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _parse_blocks(md: str) -> list[Block]:
    """Split markdown into heading / table / text blocks. Image placeholders are dropped."""
    blocks: list[Block] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or _IMAGE_RE.match(line):
            i += 1
            continue
        if line.startswith("## ") or line.startswith("# "):
            blocks.append(Block("heading", [line.lstrip("#").strip()], i + 1))
            i += 1
            continue
        start = i
        is_table = line.lstrip().startswith("|")
        buf = []
        while i < len(lines) and lines[i].strip() and not _IMAGE_RE.match(lines[i]):
            if lines[i].startswith("#") or lines[i].lstrip().startswith("|") != is_table:
                break
            buf.append(lines[i])
            i += 1
        blocks.append(Block("table" if is_table else "text", buf, start + 1))
    return _stitch_tables(blocks)


def _stitch_tables(blocks: list[Block]) -> list[Block]:
    """Merge table fragments split across PDF pages.

    _parse_blocks already skips blank/image lines, so two adjacent table blocks
    were separated only by those. Merge when column counts match; the
    fragment's fake header row becomes a data row.
    """
    out: list[Block] = []
    for b in blocks:
        prev = out[-1] if out else None
        if (
            b.kind == "table" and prev is not None and prev.kind == "table"
            and len(_cells(b.lines[0])) == len(_cells(prev.lines[0]))
        ):
            rows = [ln for ln in b.lines if not _SEPARATOR_RE.match(ln.strip())]
            prev.lines.extend(rows)
            continue
        out.append(Block(b.kind, list(b.lines), b.line_no))
    return out


def _compact_table(lines: list[str]) -> str:
    """Strip cell padding and the junk OCR header cell to save tokens."""
    out = []
    for idx, ln in enumerate(lines):
        if _SEPARATOR_RE.match(ln.strip()):
            out.append("|" + "---|" * len(_cells(ln)))
            continue
        cells = _cells(ln)
        if idx == 0 and cells and cells[0].upper().startswith("NAGA NORTH AMERICAN"):
            cells[0] = "Technique"
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------- chunks

@dataclass
class Chunk:
    ruleset: str
    divisions: list[str]
    section: str                   # major (anchor) section label
    headings: list[str]            # headings leading into this chunk
    block_type: str                # prose | table | toc | front_matter
    body: list[str] = field(default_factory=list)
    line_start: int = 0
    table_id: int | None = None

    @property
    def body_text(self) -> str:
        return "\n\n".join(self.body)

    @property
    def words(self) -> int:
        return _words(self.body_text) + sum(_words(h) for h in self.headings)

    def render(self) -> str:
        """Text stored in Chroma (and embedded): breadcrumb + headings + body."""
        crumb = f"[{self.section}" + (f" > {self.headings[-1]}" if self.headings else "") + "]"
        head = "\n".join([crumb] + [f"## {h}" for h in self.headings])
        return f"{head}\n\n{self.body_text}" if self.body else head


def _expand_divisions(ruleset: str, divisions: list[str]) -> list[str]:
    if divisions == ["all"]:
        return DIVISIONS.get(ruleset, ALL_DIVISIONS)
    return divisions


def build_chunks(md: str) -> list[Chunk]:
    blocks = _parse_blocks(md)

    anchor_idx = 0
    ruleset, divisions, section = "general", ["all"], "FRONT MATTER"
    block_type = "front_matter"
    in_gi_adult = False

    chunks: list[Chunk] = []
    current: Chunk | None = None
    pending_headings: list[str] = []   # heading context for the next chunk
    body_since_heading = False
    table_counter = 0

    def new_chunk(kind: str, line_no: int) -> Chunk:
        return Chunk(ruleset, list(divisions), section, list(pending_headings),
                     kind, line_start=line_no)

    def flush() -> None:
        nonlocal current
        if current is not None and current.body:
            chunks.append(current)
        current = None

    for b in blocks:
        if b.kind == "heading":
            heading = html.unescape(b.lines[0])
            norm = _norm(heading)
            flush()
            if anchor_idx < len(ANCHORS) and norm == ANCHORS[anchor_idx][0]:
                _, ruleset, divisions, section = ANCHORS[anchor_idx]
                divisions = list(divisions)
                in_gi_adult = section.startswith("GI ADULT")
                anchor_idx += 1
                block_type = "prose"
                pending_headings = [heading]
                body_since_heading = False
                continue
            if norm == "TABLE OF CONTENTS":
                section, block_type = "TABLE OF CONTENTS", "toc"
            elif section in ("FRONT MATTER", "TABLE OF CONTENTS"):
                section, block_type = "GENERAL", "prose"
            if in_gi_adult:
                for prefix, belts in GI_ADULT_BELTS:
                    if norm.startswith(prefix):
                        divisions = list(belts)
            # Consecutive headings with no body between them stack up as context.
            if body_since_heading:
                pending_headings = [heading]
            else:
                pending_headings.append(heading)
            body_since_heading = False
            continue

        if b.kind == "table":
            flush()
            body_since_heading = True
            table_counter += 1
            t = new_chunk("table", b.line_no)
            # Tables are self-contained; don't copy the preceding Markdown ## heading.
            t.headings = []
            t.table_id = table_counter
            t.body.append(_compact_table(b.lines))
            chunks.append(t)
            continue

        # text block
        body_since_heading = True
        if current is None:
            current = new_chunk(block_type, b.line_no)
        current.body.append(html.unescape(b.text))

    flush()

    if anchor_idx != len(ANCHORS):
        missing = [a[3] for a in ANCHORS[anchor_idx:]]
        raise ValueError(f"Section anchors not found in order: {missing}")

    chunks = _merge_small(chunks)
    chunks = _split_large(chunks)
    for c in chunks:
        c.divisions = _expand_divisions(c.ruleset, c.divisions)
    return chunks


def _merge_small(chunks: list[Chunk]) -> list[Chunk]:
    """Fold tiny prose chunks (captions, footnotes) into the previous chunk of the same section."""
    out: list[Chunk] = []
    carry: Chunk | None = None
    absorbed: list[str] | None = None
    for c in chunks:
        if carry is not None:  # tiny chunk with nothing before it: prepend to this one
            if carry.section == c.section and c.block_type != "table":
                c.headings = carry.headings + [h for h in c.headings if h not in carry.headings]
                c.body = carry.body + c.body
                c.line_start = carry.line_start
            else:
                out.append(carry)
            carry = None
        if absorbed is not None and c.headings == absorbed:
            # Footnote headings (e.g. "Teens Experts-Legal") were folded into the
            # previous chunk; don't let them label whatever comes next.
            c.headings = []
        if c.block_type != "table" and c.words < MIN_WORDS:
            prev = out[-1] if out else None
            if prev is not None and prev.section == c.section:
                extra = [f"## {h}" for h in c.headings if h not in prev.headings]
                prev.body.append("\n".join(extra + [c.body_text]).strip())
                absorbed = c.headings if extra else None
                continue
            carry = c
            continue
        out.append(c)
    if carry is not None:
        out.append(carry)
    return out


def _split_large(chunks: list[Chunk]) -> list[Chunk]:
    """Split prose over MAX_WORDS on paragraph (then line) boundaries; headings repeat."""
    out: list[Chunk] = []
    for c in chunks:
        if c.block_type == "table" or c.words <= MAX_WORDS:
            out.append(c)
            continue
        units: list[str] = []
        for para in c.body:
            if _words(para) > MAX_WORDS:
                units.extend(ln for ln in para.splitlines() if ln.strip())
            else:
                units.append(para)
        n_parts = -(-c.words // MAX_WORDS)
        target = c.words / n_parts
        part: list[str] = []
        for u in units:
            if part and _words("\n".join(part)) + _words(u) > target * 1.15:
                out.append(Chunk(c.ruleset, c.divisions, c.section, c.headings,
                                 c.block_type, part, c.line_start))
                part = []
            part.append(u)
        if part:
            out.append(Chunk(c.ruleset, c.divisions, c.section, c.headings,
                             c.block_type, part, c.line_start))
    return out


# --------------------------------------------------------------------------- records

def to_records(chunks: list[Chunk], source: str) -> list[dict]:
    """Shape chunks into DB records: doc_chunk_id, doc_chunk_tx, doc_vector_mtda."""
    records = []
    for i, c in enumerate(chunks, start=1):
        text = c.render()
        is_all = set(c.divisions) >= set(DIVISIONS.get(c.ruleset, ALL_DIVISIONS))
        meta: dict = {
            "doc_chunk_id": i,
            "source": source,
            "ruleset": c.ruleset,
            "division": "all" if is_all else ",".join(c.divisions),
            "is_all_divisions": is_all,
            "block_type": c.block_type,
            "section": c.section,
            "heading": c.headings[-1] if c.headings else "",
            "section_path": " > ".join([c.section] + c.headings),
            "line_start": c.line_start,
            "word_count": _words(text),
            "content_hash": hashlib.sha256(text.encode()).hexdigest()[:16],
            "chunker_version": CHUNKER_VERSION,
        }
        # Chroma metadata must be scalar, so divisions also become boolean flags
        # for filtering, e.g. where={"div_blue": True}.
        for d in ALL_DIVISIONS:
            meta[f"div_{d}"] = d in c.divisions
        if c.table_id is not None:
            meta["table_id"] = c.table_id
        records.append({"doc_chunk_id": i, "doc_chunk_tx": text, "doc_vector_mtda": meta})
    return records


def chunk_file(path: str | Path) -> list[dict]:
    path = Path(path)
    return to_records(build_chunks(path.read_text(encoding="utf-8")), path.name)


def chunk(file_path: str = "data/docs/naga-rules.md", dry_run: bool = False) -> dict:
    """Chunk the markdown and (unless dry_run) sync it into Chroma."""
    records = chunk_file(file_path)
    summary: dict = {"chunks": len(records), "by_block_type": {}, "by_section": {}}
    for r in records:
        m = r["doc_vector_mtda"]
        summary["by_block_type"][m["block_type"]] = summary["by_block_type"].get(m["block_type"], 0) + 1
        summary["by_section"][m["section"]] = summary["by_section"].get(m["section"], 0) + 1
    if dry_run:
        return {**summary, "records": records}
    from .db import upsert_records  # local import: dry runs need no DB / API key
    return {**summary, **upsert_records(records, source=Path(file_path).name)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Chunk the NAGA rules markdown.")
    ap.add_argument("file", nargs="?", default="data/docs/naga-rules.md")
    ap.add_argument("--dry-run", action="store_true", help="print chunks, do not write to Chroma")
    args = ap.parse_args()
    result = chunk(args.file, dry_run=args.dry_run)
    if args.dry_run:
        for r in result.pop("records"):
            m = r["doc_vector_mtda"]
            print(f"\n===== #{m['doc_chunk_id']} {m['ruleset']} | {m['division']} | "
                  f"{m['block_type']} | {m['word_count']}w | {m['section_path'][:90]}")
            print(r["doc_chunk_tx"][:400])
    print(json.dumps(result, indent=2))
