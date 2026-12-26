"""3GPP / ITU-T / O-RAN / TM Forum Spec-Aware Chunker.

Preserves specification hierarchy (e.g., ``TS 38.331 § 5.3.1``), Markdown/ASCII
parameter tables, ASN.1 / Information Element (IE) blocks, and telecom acronyms
so downstream retrieval and Gemma-3n prompts stay accurate and token-efficient.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .glossary import (
    TELECOM_ACRONYMS,
    extract_ie_identifiers,
    extract_numeric_tokens,
    extract_spec_ids,
    normalize_spec_id,
)

# Matches headings such as:
#   # 5.3.1 RRC connection establishment
#   ## Clause 5.3.3.2 Initiation
#   5.7.4 Standardized 5QI to QoS characteristics mapping
#   Annex A.1 Normative requirements
_HEADING_RE = re.compile(
    r"^(?P<hashes>#{1,6}\s+)?"
    r"(?:(?:Clause|Section|Subclause|Annex)\s+)?"
    r"(?P<clause>[A-Z]?\d+(?:\.\d+)*)"
    r"(?:\s*[:\-–—.]?\s+)"
    r"(?P<title>[A-Za-z0-9][^\n]{1,140})$"
)

_MD_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s+(?P<title>.+)$")
_TABLE_CAPTION_RE = re.compile(
    r"^(?:Table|Figure)\s+(?P<id>[A-Z]?\d+(?:\.\d+)*(?:-\d+)?)\s*[:\-–—]?\s*(?P<title>.*)$",
    re.IGNORECASE,
)
_ASN1_START_RE = re.compile(r"^\s*(?:```asn1|--\s*ASN1START|[A-Z][A-Za-z0-9-]+\s*::=\s*(?:SEQUENCE|CHOICE|ENUMERATED|INTEGER))")
_ASN1_END_RE = re.compile(r"^\s*(?:```|--\s*ASN1STOP|\}\s*$)")


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token + whitespace words blend)."""
    if not text:
        return 0
    word_est = int(len(text.split()) * 1.28)
    char_est = max(1, (len(text) + 3) // 4)
    return max(1, (word_est + char_est) // 2)


@dataclass
class TelecomChunk:
    """Self-contained specification chunk with hierarchical metadata."""

    chunk_id: str
    doc_id: str
    spec_id: str
    clause_id: str
    clause_path: str
    section_title: str
    text: str
    content_type: str = "prose"  # "prose" | "table" | "asn1_ie" | "mixed"
    release: str = ""
    acronyms: List[str] = field(default_factory=list)
    ie_fields: List[str] = field(default_factory=list)
    numeric_tokens: List[str] = field(default_factory=list)
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        """Compact citation label suitable for Gemma-3n context headers."""
        parts = [self.spec_id or self.doc_id]
        if self.clause_id:
            parts.append(f"§ {self.clause_id}")
        if self.section_title:
            parts.append(self.section_title[:70])
        return " | ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TelecomChunk":
        return cls(
            chunk_id=str(data.get("chunk_id", "")),
            doc_id=str(data.get("doc_id", "")),
            spec_id=str(data.get("spec_id", "")),
            clause_id=str(data.get("clause_id", "")),
            clause_path=str(data.get("clause_path", "")),
            section_title=str(data.get("section_title", "")),
            text=str(data.get("text", "")),
            content_type=str(data.get("content_type", "prose")),
            release=str(data.get("release", "")),
            acronyms=list(data.get("acronyms", [])),
            ie_fields=list(data.get("ie_fields", [])),
            numeric_tokens=list(data.get("numeric_tokens", [])),
            token_count=int(data.get("token_count", 0) or estimate_tokens(str(data.get("text", "")))),
            metadata=dict(data.get("metadata", {})),
        )


def _detect_acronyms(text: str) -> List[str]:
    upper = text.upper()
    found: List[str] = []
    for acr in TELECOM_ACRONYMS:
        if len(acr) < 2:
            continue
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(acr) + r"(?![A-Za-z0-9])", upper):
            found.append(acr)
    return found


def _is_table_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if "|" in s and s.count("|") >= 2:
        return True
    if re.match(r"^\+[-=+:]+\+$", s):
        return True
    return False


def _deterministic_chunk_id(doc_id: str, clause_id: str, idx: int, text: str) -> str:
    digest = hashlib.sha1(f"{doc_id}|{clause_id}|{idx}|{text[:120]}".encode("utf-8")).hexdigest()[:8]
    safe_doc = re.sub(r"[^A-Za-z0-9._-]+", "_", doc_id).strip("_") or "doc"
    safe_clause = re.sub(r"[^A-Za-z0-9._-]+", "_", clause_id or "root").strip("_")
    return f"{safe_doc}__{safe_clause}__{idx:02d}_{digest}"


def _clause_depth(clause_id: str) -> int:
    if not clause_id:
        return 0
    return len(clause_id.split("."))


class SpecAwareChunker:
    """Structure-aware chunker tailored for telecom specification documents.

    Key properties:
    - Splits on numbered telecom clauses (e.g. ``5.3.1``, ``5.7.4``, ``A.1``)
      and maintains a hierarchical breadcrumb trail (``5 -> 5.3 -> 5.3.1``).
    - Keeps Markdown/ASCII tables intact inside dedicated ``table`` chunks
      (repeating the table header row if an oversized table must be split).
    - Keeps ASN.1 / Information Element definitions intact inside ``asn1_ie`` chunks.
    - Respects ``max_tokens`` with controlled sentence-boundary overlap to avoid
      context fragmentation while maintaining high Token Efficiency.
    """

    def __init__(
        self,
        max_tokens: int = 240,
        overlap_tokens: int = 35,
        min_chunk_tokens: int = 24,
        include_header_prefix: bool = True,
    ) -> None:
        if max_tokens < 40:
            raise ValueError("max_tokens must be >= 40")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens must be in [0, max_tokens)")
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_chunk_tokens = min_chunk_tokens
        self.include_header_prefix = include_header_prefix

    def chunk_document(
        self,
        text: str,
        doc_id: str,
        spec_id: Optional[str] = None,
        release: str = "",
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TelecomChunk]:
        """Split a raw specification document into enriched ``TelecomChunk`` items."""
        resolved_spec = normalize_spec_id(spec_id) if spec_id else ""
        if not resolved_spec:
            detected = extract_spec_ids(f"{doc_id}\n{text[:400]}")
            resolved_spec = detected[0] if detected else doc_id

        if not release:
            rel_m = re.search(r"\b(Rel(?:ease)?[\s-]*\d{2})\b", text[:600], re.IGNORECASE)
            if rel_m:
                release = rel_m.group(1)

        sections = self._parse_sections(text)
        chunks: List[TelecomChunk] = []

        for sec in sections:
            clause_id = sec["clause_id"]
            clause_path = sec["clause_path"]
            section_title = sec["title"]
            blocks = self._extract_typed_blocks(sec["lines"])

            local_idx = 0
            for block_type, block_text in blocks:
                if not block_text.strip():
                    continue
                if block_type == "table":
                    pieces = self._split_table_preserving_header(block_text)
                elif block_type == "asn1_ie":
                    pieces = self._split_by_lines_budget(block_text)
                else:
                    pieces = self._split_prose_budget(block_text)

                for piece in pieces:
                    piece = piece.strip()
                    if not piece:
                        continue
                    prefix = f"[{resolved_spec}"
                    if clause_id:
                        prefix += f" § {clause_id}"
                    if section_title:
                        prefix += f": {section_title}"
                    prefix += "]\n"
                    full_text = f"{prefix}{piece}" if self.include_header_prefix else piece
                    cid = _deterministic_chunk_id(doc_id, clause_id, local_idx, full_text)
                    local_idx += 1

                    chunks.append(
                        TelecomChunk(
                            chunk_id=cid,
                            doc_id=doc_id,
                            spec_id=resolved_spec,
                            clause_id=clause_id,
                            clause_path=clause_path,
                            section_title=section_title,
                            text=full_text,
                            content_type=block_type,
                            release=release,
                            acronyms=_detect_acronyms(full_text),
                            ie_fields=extract_ie_identifiers(full_text),
                            numeric_tokens=extract_numeric_tokens(full_text),
                            token_count=estimate_tokens(full_text),
                            metadata=dict(extra_metadata or {}),
                        )
                    )

        return chunks

    def _parse_sections(self, text: str) -> List[Dict[str, Any]]:
        """Parse document lines into clause-hierarchical sections."""
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        sections: List[Dict[str, Any]] = []
        hierarchy: List[Tuple[int, str, str]] = []  # (depth, clause_id, title)

        current: Dict[str, Any] = {
            "clause_id": "",
            "clause_path": "",
            "title": "",
            "lines": [],
        }

        def flush_current() -> None:
            if any(line.strip() for line in current["lines"]):
                sections.append(current.copy())

        for line in lines:
            stripped = line.strip()
            heading_match = _HEADING_RE.match(stripped)
            # Avoid misclassifying pure table rows or numeric list values as headings
            if heading_match and not _is_table_line(stripped):
                clause_id = heading_match.group("clause").strip()
                title = heading_match.group("title").strip().rstrip(".")
                # Guard against false positives like "100 MHz bandwidth..."
                if not re.match(r"^(?:kHz|MHz|GHz|ms|s|dB|Gbps|Mbps|Gbit/s|%)\b", title, re.IGNORECASE):
                    flush_current()
                    depth = _clause_depth(clause_id)
                    while hierarchy and hierarchy[-1][0] >= depth:
                        hierarchy.pop()
                    hierarchy.append((depth, clause_id, title))
                    clause_path = " > ".join(f"{c} {t}" for _, c, t in hierarchy)
                    current = {
                        "clause_id": clause_id,
                        "clause_path": clause_path,
                        "title": title,
                        "lines": [],
                    }
                    continue

            md_match = _MD_HEADING_RE.match(stripped)
            if md_match:
                flush_current()
                depth = len(md_match.group("hashes"))
                title = md_match.group("title").strip()
                while hierarchy and hierarchy[-1][0] >= depth:
                    hierarchy.pop()
                hierarchy.append((depth, "", title))
                clause_path = " > ".join(f"{c} {t}".strip() for _, c, t in hierarchy)
                current = {
                    "clause_id": current["clause_id"] if depth > 2 else "",
                    "clause_path": clause_path,
                    "title": title,
                    "lines": [],
                }
                continue

            current["lines"].append(line)

        flush_current()
        if not sections and text.strip():
            sections.append({"clause_id": "", "clause_path": "", "title": "", "lines": lines})
        return sections

    def _extract_typed_blocks(self, lines: List[str]) -> List[Tuple[str, str]]:
        """Segment a section into prose, table, and ASN.1/IE blocks."""
        blocks: List[Tuple[str, str]] = []
        buf: List[str] = []
        mode = "prose"
        i = 0
        n = len(lines)

        def flush() -> None:
            nonlocal buf
            joined = "\n".join(buf).strip()
            if joined:
                blocks.append((mode, joined))
            buf = []

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # Check for Table caption immediately followed by table rows
            if _TABLE_CAPTION_RE.match(stripped) and i + 1 < n:
                lookahead = i + 1
                while lookahead < n and not lines[lookahead].strip():
                    lookahead += 1
                if lookahead < n and _is_table_line(lines[lookahead]):
                    if mode != "table":
                        flush()
                        mode = "table"
                    buf.append(line)
                    i += 1
                    continue

            # Table lines
            if _is_table_line(line):
                if mode != "table":
                    flush()
                    mode = "table"
                buf.append(line)
                i += 1
                continue
            elif mode == "table":
                flush()
                mode = "prose"

            # ASN.1 / IE definition block
            if mode != "asn1_ie" and _ASN1_START_RE.match(line):
                flush()
                mode = "asn1_ie"
                buf.append(line)
                i += 1
                continue
            elif mode == "asn1_ie":
                buf.append(line)
                if _ASN1_END_RE.match(line):
                    flush()
                    mode = "prose"
                i += 1
                continue

            buf.append(line)
            i += 1

        flush()
        return blocks

    def _split_table_preserving_header(self, table_text: str) -> List[str]:
        """Keep table intact if within budget, otherwise split rows while repeating header."""
        if estimate_tokens(table_text) <= self.max_tokens:
            return [table_text]

        lines = [ln for ln in table_text.split("\n") if ln.strip()]
        header_lines: List[str] = []
        data_lines: List[str] = []

        for idx, ln in enumerate(lines):
            if idx == 0 and _TABLE_CAPTION_RE.match(ln.strip()):
                header_lines.append(ln)
            elif len(header_lines) <= 2 and (
                re.match(r"^\s*\|?\s*[:\-]+\s*\|", ln) or not data_lines and len(header_lines) < 2
            ):
                header_lines.append(ln)
            else:
                data_lines.append(ln)

        if not data_lines:
            return [table_text]

        header_str = "\n".join(header_lines)
        header_toks = estimate_tokens(header_str)
        pieces: List[str] = []
        cur_rows: List[str] = []
        cur_toks = header_toks

        for row in data_lines:
            rtoks = estimate_tokens(row)
            if cur_rows and cur_toks + rtoks > self.max_tokens:
                pieces.append(header_str + "\n" + "\n".join(cur_rows))
                cur_rows = [row]
                cur_toks = header_toks + rtoks
            else:
                cur_rows.append(row)
                cur_toks += rtoks

        if cur_rows:
            pieces.append(header_str + "\n" + "\n".join(cur_rows))
        return pieces

    def _split_by_lines_budget(self, block_text: str) -> List[str]:
        if estimate_tokens(block_text) <= self.max_tokens:
            return [block_text]
        lines = block_text.split("\n")
        pieces: List[str] = []
        cur: List[str] = []
        cur_toks = 0
        for ln in lines:
            lt = estimate_tokens(ln)
            if cur and cur_toks + lt > self.max_tokens:
                pieces.append("\n".join(cur))
                cur = [ln]
                cur_toks = lt
            else:
                cur.append(ln)
                cur_toks += lt
        if cur:
            pieces.append("\n".join(cur))
        return pieces

    def _split_prose_budget(self, prose_text: str) -> List[str]:
        """Split prose on sentence boundaries with controlled token overlap."""
        if estimate_tokens(prose_text) <= self.max_tokens:
            return [prose_text]

        # Split into paragraphs first, then sentences
        sentences: List[str] = []
        for para in re.split(r"\n\s*\n", prose_text):
            para = para.strip()
            if not para:
                continue
            # Avoid splitting inside spec numbers like TS 38.331 or clause 5.3.1
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])", para)
            sentences.extend(p.strip() for p in parts if p.strip())

        if not sentences:
            return [prose_text]

        pieces: List[str] = []
        cur: List[str] = []
        cur_toks = 0

        for sent in sentences:
            st = estimate_tokens(sent)
            if cur and cur_toks + st > self.max_tokens:
                pieces.append(" ".join(cur))
                # Build trailing overlap buffer within overlap_tokens
                overlap_buf: List[str] = []
                ov_toks = 0
                for prev in reversed(cur):
                    pt = estimate_tokens(prev)
                    if ov_toks + pt <= self.overlap_tokens:
                        overlap_buf.insert(0, prev)
                        ov_toks += pt
                    else:
                        break
                cur = overlap_buf + [sent]
                cur_toks = ov_toks + st
            else:
                cur.append(sent)
                cur_toks += st

        if cur:
            tail = " ".join(cur)
            if pieces and estimate_tokens(tail) < self.min_chunk_tokens:
                pieces[-1] = pieces[-1] + " " + tail
            else:
                pieces.append(tail)

        return pieces


def chunk_corpus(
    documents: Iterable[Dict[str, Any]],
    *,
    max_tokens: int = 240,
    overlap_tokens: int = 35,
) -> List[TelecomChunk]:
    """Chunk an iterable of raw document dicts or pass through pre-chunked records.

    Supported document dict keys:
        - ``text`` (or ``content`` / ``chunk_text``)
        - ``doc_id`` (or ``id`` / ``source``)
        - optional ``spec_id``, ``clause_id``, ``section_title``, ``release``, ``metadata``
    """
    chunker = SpecAwareChunker(max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    all_chunks: List[TelecomChunk] = []
    for idx, doc in enumerate(documents):
        text = str(doc.get("text") or doc.get("content") or doc.get("chunk_text") or "").strip()
        if not text:
            continue
        doc_id = str(doc.get("doc_id") or doc.get("id") or doc.get("source") or f"doc_{idx:04d}")
        spec_id = doc.get("spec_id")
        release = str(doc.get("release", ""))
        meta = dict(doc.get("metadata", {}))

        # If already marked as pre-chunked (e.g., TelcoRetrieve-Chunks dataset)
        if doc.get("pre_chunked") or (doc.get("chunk_id") and doc.get("clause_id")):
            resolved_spec = normalize_spec_id(str(spec_id)) if spec_id else (extract_spec_ids(text)[:1] or [doc_id])[0]
            all_chunks.append(
                TelecomChunk(
                    chunk_id=str(doc.get("chunk_id") or _deterministic_chunk_id(doc_id, str(doc.get("clause_id", "")), idx, text)),
                    doc_id=doc_id,
                    spec_id=resolved_spec,
                    clause_id=str(doc.get("clause_id", "")),
                    clause_path=str(doc.get("clause_path", "")),
                    section_title=str(doc.get("section_title", "")),
                    text=text,
                    content_type=str(doc.get("content_type", "table" if "|" in text else "prose")),
                    release=release,
                    acronyms=_detect_acronyms(text),
                    ie_fields=extract_ie_identifiers(text),
                    numeric_tokens=extract_numeric_tokens(text),
                    token_count=estimate_tokens(text),
                    metadata=meta,
                )
            )
        else:
            all_chunks.extend(
                chunker.chunk_document(
                    text=text,
                    doc_id=doc_id,
                    spec_id=str(spec_id) if spec_id else None,
                    release=release,
                    extra_metadata=meta,
                )
            )
    return all_chunks
