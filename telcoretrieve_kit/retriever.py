"""Hybrid Multi-Stage Telecom Retriever & Cross-Signal Reranker.

Implements:
1. Okapi BM25+ with bidirectional telecom acronym/synonym query expansion
   and hierarchical field weighting (spec ID, clause, title, body, tables).
2. Dense Vector Retrieval with pluggable neural embedders (e.g.,
   ``farbodtavakkoli/OTel-Embedding-600M``, SentenceTransformers, Ollama) and a
   deterministic pure-Python char/word n-gram signed-hashing TF-IDF fallback
   (automatically accelerated by NumPy if installed).
3. Reciprocal Rank Fusion (RRF) across sparse and dense rankings.
4. Cross-Signal Telecom Reranker (exact Spec ID, Clause §, numeric/timer/unit,
   ASN.1 IE identifier, content-type alignment, acronym overlap, lexical coverage)
   plus optional neural cross-encoder hook (``farbodtavakkoli/OTel-Reranker-0.6B``).
5. Token-Budgeted Extractive Context Compressor to maximize Zindi's 30% Token
   Efficiency metric without sacrificing Answer Accuracy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .chunker import TelecomChunk, estimate_tokens
from .glossary import (
    expand_telecom_query,
    extract_clause_refs,
    extract_ie_identifiers,
    extract_numeric_tokens,
    extract_spec_ids,
    tokenize_telecom,
)

try:  # Optional acceleration when NumPy is installed
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None


@dataclass
class RetrievalResult:
    """Single ranked chunk returned by retrieval/reranking."""

    chunk: TelecomChunk
    score: float
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_signals: Dict[str, float] = field(default_factory=dict)


class BM25PlusIndex:
    """Okapi BM25+ index with optional telecom field boosts and acronym expansion."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        delta: float = 0.5,
        use_glossary_expansion: bool = True,
        use_field_weighting: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.use_glossary_expansion = use_glossary_expansion
        self.use_field_weighting = use_field_weighting

        self.chunks: List[TelecomChunk] = []
        self.doc_freqs: Dict[str, int] = defaultdict(int)
        self.term_freqs: List[Dict[str, float]] = []
        self.doc_lens: List[float] = []
        self.avg_dl: float = 1.0
        self.idf: Dict[str, float] = {}

    def _chunk_weighted_terms(self, chunk: TelecomChunk) -> Dict[str, float]:
        counts: Dict[str, float] = defaultdict(float)
        if not self.use_field_weighting:
            for tok in tokenize_telecom(chunk.text, remove_stopwords=True, split_compounds=False):
                counts[tok] += 1.0
            return dict(counts)

        # Body tokens (split camelCase & hyphenated IEs)
        for tok in tokenize_telecom(chunk.text, remove_stopwords=True, split_compounds=True):
            counts[tok] += 1.0

        # Higher weight on structured metadata fields
        header_text = f"{chunk.spec_id} {chunk.clause_id} {chunk.section_title} {chunk.clause_path}"
        for tok in tokenize_telecom(header_text, remove_stopwords=True, split_compounds=True):
            counts[tok] += 1.5

        for ie in chunk.ie_fields:
            for tok in tokenize_telecom(ie, remove_stopwords=False, split_compounds=True):
                counts[tok] += 1.2

        for num in chunk.numeric_tokens:
            counts[num] += 1.4

        return dict(counts)

    def fit(self, chunks: Sequence[TelecomChunk]) -> "BM25PlusIndex":
        self.chunks = list(chunks)
        self.doc_freqs = defaultdict(int)
        self.term_freqs = []
        self.doc_lens = []

        for ch in self.chunks:
            tf = self._chunk_weighted_terms(ch)
            self.term_freqs.append(tf)
            dl = sum(tf.values()) or 1.0
            self.doc_lens.append(dl)
            for term in tf:
                self.doc_freqs[term] += 1

        n = len(self.chunks)
        self.avg_dl = (sum(self.doc_lens) / n) if n else 1.0
        self.idf = {
            term: math.log(((n + 1.0) / (df + 0.5)) + 1.0)
            for term, df in self.doc_freqs.items()
        }
        return self

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Return list of ``(chunk_idx, score)`` sorted descending."""
        if not self.chunks:
            return []

        if self.use_glossary_expansion:
            expanded_q, added = expand_telecom_query(query)
            base_tokens = tokenize_telecom(query, remove_stopwords=True, split_compounds=True)
            exp_tokens = tokenize_telecom(" ".join(added), remove_stopwords=True, split_compounds=True)
            q_weights: Dict[str, float] = defaultdict(float)
            for t in base_tokens:
                q_weights[t] += 1.0
            # Lower weight for expanded terms prevents query drift while bridging acronym gaps
            for t in exp_tokens:
                q_weights[t] += 0.55
            _ = expanded_q
        else:
            raw_tokens = tokenize_telecom(query, remove_stopwords=True, split_compounds=False)
            q_weights = Counter(raw_tokens)

        if not q_weights:
            return []

        scores: List[Tuple[int, float]] = []
        k1 = self.k1
        b = self.b
        delta = self.delta
        avg_dl = self.avg_dl

        for idx, tf_map in enumerate(self.term_freqs):
            dl = self.doc_lens[idx]
            norm_len = k1 * (1.0 - b + b * (dl / avg_dl))
            total = 0.0
            for term, q_w in q_weights.items():
                f = tf_map.get(term, 0.0)
                if f <= 0.0:
                    continue
                idf = self.idf.get(term, 0.0)
                total += q_w * idf * (((f * (k1 + 1.0)) / (f + norm_len)) + delta)
            if total > 0.0:
                scores.append((idx, total))

        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:top_k]


def _stable_hash_bucket(feature: str, dim: int) -> Tuple[int, float]:
    """Deterministic signed feature hashing via BLAKE2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    bucket = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return bucket, sign


class HashingNgramEmbedder:
    """Zero-dependency deterministic dense embedder using word + char n-grams.

    Designed for telecom specs where camelCase IE fields, hyphenated acronyms
    (``S-NSSAI``, ``50G-PON``), and morphological forms matter. Uses IDF scaling
    across the indexed corpus and signed random projection into ``dim`` floats.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.idf: Dict[str, float] = {}

    @staticmethod
    def _extract_features(text: str, *, expand: bool = False) -> Counter:
        source = expand_telecom_query(text, max_expansions=8)[0] if expand else text
        tokens = tokenize_telecom(source, remove_stopwords=True, split_compounds=True)
        feats: Counter = Counter()

        for tok in tokens:
            feats[f"w:{tok}"] += 1.0
            # Character 4-grams capture morphology and camelCase/hyphen prefixes
            if len(tok) >= 4:
                padded = f"^{tok}$"
                for i in range(len(padded) - 3):
                    feats[f"c:{padded[i:i+4]}"] += 0.35

        # Word bigrams capture phrases like "subcarrier spacing", "radio resource", "higher speed"
        for i in range(len(tokens) - 1):
            feats[f"b:{tokens[i]}_{tokens[i+1]}"] += 0.85

        return feats

    def fit(self, texts: Sequence[str]) -> "HashingNgramEmbedder":
        df: Dict[str, int] = defaultdict(int)
        n = max(1, len(texts))
        for txt in texts:
            for feat in self._extract_features(txt, expand=False):
                df[feat] += 1
        self.idf = {f: math.log((n + 1.0) / (c + 1.0)) + 1.0 for f, c in df.items()}
        return self

    def embed_one(self, text: str, *, expand: bool = False) -> List[float]:
        vec = [0.0] * self.dim
        feats = self._extract_features(text, expand=expand)
        for feat, tf in feats.items():
            weight = (1.0 + math.log(tf)) * self.idf.get(feat, 1.5)
            bucket, sign = _stable_hash_bucket(feat, self.dim)
            vec[bucket] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec

    def embed(self, texts: Sequence[str], *, expand: bool = False) -> List[List[float]]:
        return [self.embed_one(t, expand=expand) for t in texts]


def make_sentence_transformer_embedder(
    model_name: str = "farbodtavakkoli/OTel-Embedding-600M",
    device: Optional[str] = None,
    batch_size: int = 32,
) -> Callable[[Sequence[str]], List[List[float]]]:
    """Create a SentenceTransformers embedder (e.g. Zindi OTel-Embedding-600M)."""
    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer(model_name, device=device, trust_remote_code=True)

    def _encode(texts: Sequence[str]) -> List[List[float]]:
        arr = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in arr]

    return _encode


def make_ollama_embedder(
    model_name: str = "nomic-embed-text",
    base_url: Optional[str] = None,
    timeout: int = 60,
) -> Callable[[Sequence[str]], List[List[float]]]:
    """Create a local Ollama embedding adapter using Python stdlib only."""
    host = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")

    def _encode(texts: Sequence[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for txt in texts:
            payload = json.dumps({"model": model_name, "input": txt}).encode("utf-8")
            req = urllib.request.Request(
                f"{host}/api/embed",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            vec = data["embeddings"][0] if "embeddings" in data else data["embedding"]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([float(v) / norm for v in vec])
        return vectors

    return _encode


class DenseVectorIndex:
    """Dense similarity index with optional NumPy acceleration and pluggable embedders."""

    def __init__(
        self,
        embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
        dim: int = 384,
    ) -> None:
        self.custom_embed_fn = embed_fn
        self.fallback_embedder = HashingNgramEmbedder(dim=dim)
        self.chunks: List[TelecomChunk] = []
        self._vectors: List[List[float]] = []
        self._np_matrix: Any = None

    def _chunk_text(self, ch: TelecomChunk) -> str:
        return f"{ch.spec_id} {ch.clause_id} {ch.section_title}\n{ch.text}"

    def fit(self, chunks: Sequence[TelecomChunk]) -> "DenseVectorIndex":
        self.chunks = list(chunks)
        texts = [self._chunk_text(ch) for ch in self.chunks]
        if self.custom_embed_fn is not None:
            self._vectors = self.custom_embed_fn(texts)
        else:
            self.fallback_embedder.fit(texts)
            self._vectors = self.fallback_embedder.embed(texts)

        if _np is not None and self._vectors:
            self._np_matrix = _np.asarray(self._vectors, dtype=_np.float32)
        else:
            self._np_matrix = None
        return self

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        if not self.chunks:
            return []
        if self.custom_embed_fn is not None:
            q_vec = self.custom_embed_fn([query])[0]
        else:
            q_vec = self.fallback_embedder.embed_one(query, expand=True)

        if self._np_matrix is not None and _np is not None:
            q_arr = _np.asarray(q_vec, dtype=_np.float32)
            sims = self._np_matrix @ q_arr
            ranked = sorted(enumerate(sims.tolist()), key=lambda p: (-p[1], p[0]))
            return [(idx, float(sc)) for idx, sc in ranked[:top_k] if sc > 0.0]

        scores: List[Tuple[int, float]] = []
        for idx, d_vec in enumerate(self._vectors):
            dot = sum(a * b for a, b in zip(q_vec, d_vec))
            if dot > 0.0:
                scores.append((idx, dot))
        scores.sort(key=lambda pair: (-pair[1], pair[0]))
        return scores[:top_k]


def make_hf_cross_encoder(
    model_name: str = "farbodtavakkoli/OTel-Reranker-0.6B",
    device: Optional[str] = None,
) -> Callable[[str, Sequence[str]], List[float]]:
    """Create a HuggingFace/SentenceTransformers CrossEncoder reranker hook."""
    from sentence_transformers import CrossEncoder  # type: ignore

    model = CrossEncoder(model_name, device=device, trust_remote_code=True)

    def _score(query: str, texts: Sequence[str]) -> List[float]:
        pairs = [(query, t) for t in texts]
        vals = model.predict(pairs, show_progress_bar=False)
        return [float(v) for v in vals]

    return _score


class CrossSignalReranker:
    """Telecom-specific Cross-Signal Reranker with optional neural cross-encoder blend.

    Signals fused deterministically:
    - Normalized RRF fusion score
    - Exact Spec ID match / mismatch disambiguation (e.g. ``TS 38.331`` vs ``TS 38.413``)
    - Exact Clause/Table reference match (e.g. ``§ 5.3.1``, ``Table 5.7.4-1``)
    - Exact numeric/unit/timer parameter overlap (e.g. ``T300``, ``30khz``, ``49.7664gbit/s``)
    - Exact ASN.1 / IE identifier overlap (e.g. ``RRCSetupRequest``, ``ue-Identity``)
    - Telecom acronym/glossary alignment with chunk title & acronym index
    - Content-type match boost (table queries -> ``table`` chunks; IE queries -> ``asn1_ie``)
    - Distinct query-term coverage ratio
    """

    _TABLE_QUERY_HINTS = (
        "table", "mapping", "value", "values", "delay", "budget", "rate",
        "spacing", "maximum", "minimum", "threshold", "bandwidth", "priority",
        "parameter", "parameters", "wavelength", "latency", "5qi", "numerology",
    )
    _IE_QUERY_HINTS = (
        "ie", "information element", "asn.1", "field", "message", "container",
        "mandatory", "optional", "enum", "sequence", "payload", "endpoint",
    )

    def __init__(
        self,
        neural_scorer: Optional[Callable[[str, Sequence[str]], List[float]]] = None,
        neural_weight: float = 0.45,
    ) -> None:
        self.neural_scorer = neural_scorer
        self.neural_weight = neural_weight

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalResult],
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        if not candidates:
            return []

        q_specs = set(extract_spec_ids(query))
        q_clauses = set(extract_clause_refs(query))
        q_nums = set(extract_numeric_tokens(query))
        q_ies = {ie.lower() for ie in extract_ie_identifiers(query)}
        q_expanded, q_exp_added = expand_telecom_query(query)
        q_tokens = set(tokenize_telecom(q_expanded, remove_stopwords=True, split_compounds=True))
        q_lower = query.lower()
        wants_table = any(h in q_lower for h in self._TABLE_QUERY_HINTS)
        wants_ie = any(h in q_lower for h in self._IE_QUERY_HINTS)

        max_rrf = max((c.rrf_score for c in candidates), default=1.0) or 1.0

        neural_scores: Optional[List[float]] = None
        if self.neural_scorer is not None:
            raw_n = self.neural_scorer(query, [c.chunk.text for c in candidates])
            # Sigmoid normalize arbitrary logits into (0, 1)
            neural_scores = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, s)))) for s in raw_n]

        reranked: List[RetrievalResult] = []
        for idx, cand in enumerate(candidates):
            ch = cand.chunk
            ch_text_low = ch.text.lower()
            ch_title_low = f"{ch.spec_id} {ch.clause_id} {ch.section_title} {ch.clause_path}".lower()
            ch_tokens = set(tokenize_telecom(ch.text, remove_stopwords=True, split_compounds=True))

            # 1. Normalized RRF base score
            base_rrf = cand.rrf_score / max_rrf

            # 2. Spec ID alignment (boost match; penalize explicit conflicting spec)
            spec_sig = 0.0
            if q_specs:
                chunk_specs = {ch.spec_id} | set(extract_spec_ids(ch.text))
                if q_specs & chunk_specs:
                    spec_sig = 0.34
                else:
                    spec_sig = -0.10

            # 3. Clause reference alignment
            clause_sig = 0.0
            if q_clauses:
                if ch.clause_id.upper() in q_clauses:
                    clause_sig = 0.30
                elif any(cl.lower() in ch_text_low or cl.lower() in ch.clause_path.lower() for cl in q_clauses):
                    clause_sig = 0.16

            # 4. Numeric / timer / unit parameter match
            num_sig = 0.0
            if q_nums:
                ch_nums = set(ch.numeric_tokens) | set(extract_numeric_tokens(ch.text))
                hits = len(q_nums & ch_nums)
                if hits:
                    num_sig = 0.24 * (hits / len(q_nums))

            # 5. IE / ASN.1 identifier exact match
            ie_sig = 0.0
            if q_ies:
                ch_ies = {x.lower() for x in ch.ie_fields}
                hits = sum(1 for ie in q_ies if ie in ch_ies or ie in ch_text_low)
                if hits:
                    ie_sig = 0.24 * (hits / len(q_ies))

            # 6. Title + Acronym/Glossary phrase alignment
            title_tokens = set(tokenize_telecom(ch_title_low, remove_stopwords=True, split_compounds=True))
            title_hits = len(q_tokens & title_tokens)
            title_sig = 0.16 * (title_hits / max(1, min(len(q_tokens), 6)))

            exp_sig = 0.0
            phrase_sig = 0.0
            if q_exp_added:
                # Word-boundary phrase matching (never substring-match short acronyms like 'nf' inside 'inference')
                phrase_hits = 0.0
                for phrase in q_exp_added:
                    p_low = phrase.lower().strip()
                    if not p_low:
                        continue
                    # Match phrase with flexible whitespace/hyphen between words on word boundaries
                    p_pat = r"(?<![a-z0-9])" + re.sub(r"[\s-]+", r"[\\s-]+", re.escape(p_low)) + r"(?![a-z0-9])"
                    if re.search(p_pat, ch_text_low):
                        phrase_hits += 1.0
                    else:
                        p_toks = tokenize_telecom(p_low, remove_stopwords=True, split_compounds=False)
                        if len(p_toks) >= 2:
                            # Require the leading head token (e.g. '50', 'higher', 'near', '5g') to prevent generic tail matches
                            head_pat = r"(?<![a-z0-9])" + re.escape(p_toks[0]) + r"(?![a-z0-9])"
                            if re.search(head_pat, ch_text_low):
                                bi_hits = sum(
                                    1
                                    for i in range(len(p_toks) - 1)
                                    if re.search(
                                        r"(?<![a-z0-9])" + re.escape(p_toks[i]) + r"[\s-]+" + re.escape(p_toks[i + 1]) + r"(?![a-z0-9])",
                                        ch_text_low,
                                    )
                                )
                                if bi_hits:
                                    phrase_hits += min(0.85, bi_hits / max(1, len(p_toks) - 1))
                phrase_sig = 0.24 * min(1.0, phrase_hits / max(1, min(len(q_exp_added), 3)))

                exp_toks = set(tokenize_telecom(" ".join(q_exp_added), remove_stopwords=True, split_compounds=True))
                if exp_toks:
                    exp_sig = 0.12 * (len(exp_toks & ch_tokens) / len(exp_toks))

            # 7. Content type alignment (stronger boost for parameter/value tables & ASN.1 IEs)
            type_sig = 0.0
            if wants_table and ch.content_type == "table":
                type_sig += 0.20
            if wants_ie and ch.content_type == "asn1_ie":
                type_sig += 0.18

            # 8. Lexical coverage (use unexpanded query tokens too so exact wording wins cleanly)
            raw_q_toks = set(tokenize_telecom(query, remove_stopwords=True, split_compounds=True))
            cov_sig = 0.14 * (len(q_tokens & ch_tokens) / max(1, len(q_tokens))) + 0.14 * (
                len(raw_q_toks & ch_tokens) / max(1, len(raw_q_toks))
            )

            heuristic_score = (
                0.55 * base_rrf
                + spec_sig
                + clause_sig
                + num_sig
                + ie_sig
                + title_sig
                + phrase_sig
                + exp_sig
                + type_sig
                + cov_sig
            )

            if neural_scores is not None:
                final_score = (1.0 - self.neural_weight) * heuristic_score + self.neural_weight * neural_scores[idx]
            else:
                final_score = heuristic_score

            signals = {
                "base_rrf": round(base_rrf, 4),
                "spec": round(spec_sig, 4),
                "clause": round(clause_sig, 4),
                "numeric": round(num_sig, 4),
                "ie": round(ie_sig, 4),
                "title": round(title_sig, 4),
                "phrase": round(phrase_sig, 4),
                "glossary_exp": round(exp_sig, 4),
                "content_type": round(type_sig, 4),
                "coverage": round(cov_sig, 4),
            }
            if neural_scores is not None:
                signals["neural"] = round(neural_scores[idx], 4)

            reranked.append(
                RetrievalResult(
                    chunk=ch,
                    score=round(final_score, 6),
                    bm25_rank=cand.bm25_rank,
                    dense_rank=cand.dense_rank,
                    rrf_score=cand.rrf_score,
                    rerank_signals=signals,
                )
            )

        reranked.sort(key=lambda r: (-r.score, r.chunk.chunk_id))
        return reranked[:top_k]


class HybridTelcoRetriever:
    """End-to-end Multi-Stage Hybrid Retriever: BM25+ + Dense + RRF + Cross-Signal Rerank."""

    def __init__(
        self,
        *,
        rrf_k: int = 40,
        bm25_weight: float = 1.0,
        dense_weight: float = 0.85,
        candidate_pool: int = 20,
        use_glossary_expansion: bool = True,
        embed_fn: Optional[Callable[[Sequence[str]], List[List[float]]]] = None,
        neural_reranker: Optional[Callable[[str, Sequence[str]], List[float]]] = None,
    ) -> None:
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.candidate_pool = candidate_pool

        self.bm25 = BM25PlusIndex(
            use_glossary_expansion=use_glossary_expansion,
            use_field_weighting=True,
        )
        self.dense = DenseVectorIndex(embed_fn=embed_fn)
        self.reranker = CrossSignalReranker(neural_scorer=neural_reranker)
        self.chunks: List[TelecomChunk] = []

    def index(self, chunks: Sequence[TelecomChunk]) -> "HybridTelcoRetriever":
        self.chunks = list(chunks)
        self.bm25.fit(self.chunks)
        self.dense.fit(self.chunks)
        return self

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
    ) -> List[RetrievalResult]:
        """Retrieve chunks using one of:
        - ``"bm25_only"``: BM25+ channel only
        - ``"dense_only"``: Dense vector channel only
        - ``"hybrid_rrf"``: BM25+ & Dense fused via Reciprocal Rank Fusion
        - ``"hybrid_rerank"``: Full Hybrid RRF + Cross-Signal Reranker
        """
        if not self.chunks:
            return []

        pool_k = max(self.candidate_pool, top_k * 3)

        if mode == "bm25_only":
            hits = self.bm25.search(query, top_k=top_k)
            return [
                RetrievalResult(chunk=self.chunks[i], score=sc, bm25_rank=rank, rrf_score=sc)
                for rank, (i, sc) in enumerate(hits, start=1)
            ]

        if mode == "dense_only":
            hits = self.dense.search(query, top_k=top_k)
            return [
                RetrievalResult(chunk=self.chunks[i], score=sc, dense_rank=rank, rrf_score=sc)
                for rank, (i, sc) in enumerate(hits, start=1)
            ]

        bm25_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.dense.search(query, top_k=pool_k)

        bm25_ranks = {idx: rank for rank, (idx, _) in enumerate(bm25_hits, start=1)}
        dense_ranks = {idx: rank for rank, (idx, _) in enumerate(dense_hits, start=1)}

        candidate_ids = set(bm25_ranks) | set(dense_ranks)
        fused: List[RetrievalResult] = []
        for idx in candidate_ids:
            rrf = 0.0
            b_rank = bm25_ranks.get(idx)
            d_rank = dense_ranks.get(idx)
            if b_rank is not None:
                rrf += self.bm25_weight / (self.rrf_k + b_rank)
            if d_rank is not None:
                rrf += self.dense_weight / (self.rrf_k + d_rank)
            fused.append(
                RetrievalResult(
                    chunk=self.chunks[idx],
                    score=rrf,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                    rrf_score=rrf,
                )
            )

        fused.sort(key=lambda r: (-r.rrf_score, r.chunk.chunk_id))

        if mode == "hybrid_rrf":
            return fused[:top_k]
        if mode == "hybrid_rerank":
            return self.reranker.rerank(query, fused[:pool_k], top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")


def compress_context_for_budget(
    results: Sequence[RetrievalResult],
    query: str,
    max_tokens: int = 240,
    max_chunks: int = 3,
) -> Tuple[str, List[str]]:
    """Build a token-budgeted cited context block optimized for Zindi Token Efficiency.

    Preserves exact ``[SPEC § CLAUSE]`` headers and extracts only the highest-signal
    sentences or table rows per chunk so Gemma-3n receives crisp evidence with zero bloat.

    Returns:
        (formatted_context_string, list_of_citations)
    """
    if not results:
        return "", []

    q_exp, _ = expand_telecom_query(query)
    q_tokens = set(tokenize_telecom(q_exp, remove_stopwords=True, split_compounds=True))
    q_nums = set(extract_numeric_tokens(query))
    q_ies = {x.lower() for x in extract_ie_identifiers(query)}

    selected_blocks: List[str] = []
    citations: List[str] = []
    used_tokens = 0

    for res in results[:max_chunks]:
        ch = res.chunk
        header = f"[{ch.citation()}]"
        header_toks = estimate_tokens(header)
        remaining = max_tokens - used_tokens - header_toks
        if remaining < 20:
            break

        # Remove duplicate leading header line if chunker already embedded one
        body = re.sub(r"^\[[^\]]+\]\s*\n?", "", ch.text).strip()

        if estimate_tokens(body) <= remaining:
            snippet = body
        elif ch.content_type == "table" or "|" in body:
            snippet = _compress_table_body(body, q_tokens, q_nums, remaining)
        else:
            snippet = _compress_prose_body(body, q_tokens, q_nums, q_ies, remaining)

        if not snippet.strip():
            continue

        block = f"{header}\n{snippet.strip()}"
        selected_blocks.append(block)
        citations.append(ch.citation())
        used_tokens += estimate_tokens(block)

    return "\n\n".join(selected_blocks), citations


def _compress_table_body(body: str, q_tokens: Set[str], q_nums: Set[str], budget: int) -> str:
    lines = [ln.strip() for ln in body.split("\n") if ln.strip()]
    if not lines:
        return ""
    header_lines: List[str] = []
    data_rows: List[Tuple[float, int, str]] = []

    for idx, ln in enumerate(lines):
        if idx < 3 and (ln.lower().startswith("table ") or re.match(r"^\|?\s*[-:]+\s*\|", ln) or idx == 0):
            header_lines.append(ln)
            continue
        row_toks = set(tokenize_telecom(ln, remove_stopwords=True, split_compounds=True))
        row_nums = set(extract_numeric_tokens(ln))
        sc = float(len(q_tokens & row_toks)) + 2.0 * float(len(q_nums & row_nums))
        data_rows.append((sc, idx, ln))

    out = list(header_lines)
    toks = estimate_tokens("\n".join(out))
    # Sort rows by relevance, then restore original row order for selected rows
    ranked = sorted(data_rows, key=lambda x: (-x[0], x[1]))
    chosen: List[Tuple[int, str]] = []
    for _, orig_idx, ln in ranked:
        lt = estimate_tokens(ln)
        if toks + lt <= budget:
            chosen.append((orig_idx, ln))
            toks += lt
    chosen.sort(key=lambda x: x[0])
    out.extend(ln for _, ln in chosen)
    return "\n".join(out)


def _compress_prose_body(
    body: str,
    q_tokens: Set[str],
    q_nums: Set[str],
    q_ies: Set[str],
    budget: int,
) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
    if not sentences:
        return body[: budget * 4]

    scored: List[Tuple[float, int, str]] = []
    for idx, sent in enumerate(sentences):
        s_toks = set(tokenize_telecom(sent, remove_stopwords=True, split_compounds=True))
        s_nums = set(extract_numeric_tokens(sent))
        low = sent.lower()
        score = (
            float(len(q_tokens & s_toks))
            + 2.2 * float(len(q_nums & s_nums))
            + 2.0 * float(sum(1 for ie in q_ies if ie in low))
            + (0.3 if idx == 0 else 0.0)
        )
        scored.append((score, idx, sent))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: List[Tuple[int, str]] = []
    toks = 0
    for _, idx, sent in scored:
        st = estimate_tokens(sent)
        if toks + st <= budget or not chosen:
            chosen.append((idx, sent))
            toks += st
        if toks >= budget:
            break
    chosen.sort(key=lambda x: x[0])
    return " ".join(s for _, s in chosen)
