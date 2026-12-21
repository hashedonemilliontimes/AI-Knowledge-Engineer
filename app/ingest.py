from pathlib import Path
import re

import cv2
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
import fitz
import numpy as np
from rapidocr_onnxruntime import RapidOCR

pipeline_options = PdfPipelineOptions(
    do_ocr=True,
    do_table_structure=True,
    images_scale=2.5,  # ~180 DPI; helps outlined headings & small numbers
)
# If your installed Docling version exposes force_full_page_ocr on the OCR options:
if hasattr(pipeline_options, "ocr_options") and hasattr(
    pipeline_options.ocr_options, "force_full_page_ocr"
):
  pipeline_options.ocr_options.force_full_page_ocr = True

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
    }
)

_ocr = RapidOCR()

_FENCED_PG_RE = re.compile(
    r"```\s*\n\s*(\([^)]*PG\.\s*[–-]\s*\d+\))\s*\n\s*```",
    re.IGNORECASE,
)


def normalize_point_spacing(text: str) -> str:
  return re.sub(r"(\d+)([A-Za-z]+)", r"\1 \2", text)


def _normalize_entities(text: str) -> str:
  return text.replace("&amp;", "&")


def repair_toc(md: str) -> str:
  """Reattach detached TOC page-number blocks to NO GI / GI ADULT division lines."""
  detached = _FENCED_PG_RE.findall(md)
  if not detached:
    return md

  # Strip fenced PG blocks (including surrounding blank lines)
  cleaned = re.sub(
      r"(?:\r?\n)*```\s*\n\s*\([^)]*PG\.\s*[–-]\s*\d+\)\s*\n\s*```(?:\r?\n)*",
      "\n",
      md,
      flags=re.IGNORECASE,
  )

  # Match both "- NO GI ADULT..." and "- – NO GI ADULT...", with & or &amp;
  no_gi_target = re.compile(
      r"^(\s*-\s*(?:[–-]\s*)?NO GI ADULT, MASTERS, DIRECTORS (?:&|&amp;) EXECUTIVES)\s*$",
      re.MULTILINE,
  )
  gi_target = re.compile(
      r"^(\s*-\s*(?:[–-]\s*)?GI ADULT, MASTERS, DIRECTORS (?:&|&amp;) EXECUTIVES)\s*$",
      re.MULTILINE,
  )

  # Pair detached blocks by page number when present, otherwise in order
  no_gi_suffix = next((s for s in detached if "24" in s), None)
  gi_suffix = next((s for s in detached if "78" in s), None)

  remaining = list(detached)
  if no_gi_suffix and no_gi_target.search(cleaned):
    cleaned = no_gi_target.sub(
        lambda m: f"{_normalize_entities(m.group(1))} {no_gi_suffix}",
        cleaned,
        count=1,
    )
    remaining.remove(no_gi_suffix)

  if gi_suffix and gi_target.search(cleaned):
    cleaned = gi_target.sub(
        lambda m: f"{_normalize_entities(m.group(1))} {gi_suffix}",
        cleaned,
        count=1,
    )
    remaining.remove(gi_suffix)

  # Fallback positional stitch for any other detached PG blocks
  for target in (no_gi_target, gi_target):
    if not remaining:
      break
    if target.search(cleaned):
      suffix = remaining.pop(0)
      cleaned = target.sub(
          lambda m: f"{_normalize_entities(m.group(1))} {suffix}",
          cleaned,
          count=1,
      )

  return cleaned


def _find_page_for_snippet(pdf_path: str, snippet: str) -> int | None:
  """Best-effort 1-based page lookup using text preceding the broken table."""
  cleaned = " ".join(snippet.split())
  if len(cleaned) < 20:
    return None
  probe = cleaned[-80:].lower()
  with fitz.open(pdf_path) as doc:
    for idx, page in enumerate(doc):
      page_txt = " ".join(page.get_text("text").split()).lower()
      if probe in page_txt:
        return idx + 1
  return None


def _ocr_inverted_left_half(
    pdf_path: str,
    page_num_1based: int,
    clip_rect: tuple[float, float, float, float] | None = None,
) -> list[str]:
  """OCR inverted white-on-black labels from the left side of a page/clip."""
  with fitz.open(pdf_path) as doc:
    if not (1 <= page_num_1based <= len(doc)):
      return []
    page = doc[page_num_1based - 1]
    page_rect = page.rect
    rect = fitz.Rect(*clip_rect) if clip_rect else page_rect
    # Focus on the left ~62% where NAGA dark label cells sit
    left_rect = fitz.Rect(
        rect.x0, rect.y0, rect.x0 + (rect.width * 0.62), rect.y1
    )
    pix = page.get_pixmap(clip=left_rect, matrix=fitz.Matrix(3, 3))

  img = np.frombuffer(pix.tobytes("png"), dtype=np.uint8)
  bgr = cv2.imdecode(img, cv2.IMREAD_COLOR)
  gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
  inverted = cv2.bitwise_not(gray)

  result, _ = _ocr(inverted)
  if not result:
    return []

  items = []
  for box, text, _ in result:
    txt = normalize_point_spacing(text.strip())
    if not txt or "NAGA" in txt.upper() or "POINTS" == txt.upper():
      continue
    y_center = sum(p[1] for p in box) / len(box)
    items.append((y_center, txt))
  items.sort(key=lambda t: t[0])
  return [txt for _, txt in items]


def _parse_single_col_table(block: str) -> list[str] | None:
  lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
  if len(lines) < 3:
    return None
  if not all(ln.startswith("|") and ln.endswith("|") for ln in lines):
    return None

  rows = []
  for i, ln in enumerate(lines):
    if i == 1 and re.fullmatch(r"[\|\s:\-]+", ln):
      continue
    cols = [normalize_point_spacing(c.strip()) for c in ln.strip("|").split("|")]
    if len(cols) != 1:
      return None
    rows.append(cols[0])
  return rows


def _rebuild_two_col_table(labels: list[str], values: list[str]) -> str:
  if len(labels) > len(values):
    labels = labels[-len(values) :]
  elif len(values) > len(labels):
    labels = [""] * (len(values) - len(labels)) + labels

  out = ["| Technique / Category | Points |", "| --- | --- |"]
  for lbl, val in zip(labels, values):
    out.append(f"| {lbl or '[UNREADABLE]'} | {val} |")
  return "\n".join(out)


def _repair_markdown_tables(
    markdown: str,
    pdf_path: str,
    table_clips: dict[int, tuple[float, float, float, float]] | None = None,
) -> str:
  table_clips = table_clips or {}
  blocks = markdown.split("\n\n")
  repaired: list[str] = []

  for i, block in enumerate(blocks):
    values = _parse_single_col_table(block)
    if values is not None:
      prev_context = "\n".join(blocks[max(0, i - 2) : i])
      page_num = _find_page_for_snippet(pdf_path, prev_context)
      if page_num is None and len(table_clips) == 1:
        page_num = next(iter(table_clips))

      if page_num is not None:
        labels = _ocr_inverted_left_half(
            pdf_path, page_num, table_clips.get(page_num)
        )
        if labels:
          repaired.append(_rebuild_two_col_table(labels, values))
          continue

    repaired.append(block)

  return normalize_point_spacing("\n\n".join(repaired))


def ingest(
    file_path: str,
    table_clips: dict[int, tuple[float, float, float, float]] | None = None,
) -> str:
  source = Path(file_path)
  result = converter.convert(source)
  markdown = result.document.export_to_markdown()

  markdown = repair_toc(markdown)
  markdown = _repair_markdown_tables(markdown, str(source), table_clips)

  out_file = source.with_suffix(".md")
  out_file.write_text(markdown, encoding="utf-8")
  return markdown