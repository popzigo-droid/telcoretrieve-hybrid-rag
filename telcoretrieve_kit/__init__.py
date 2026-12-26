"""TelcoRetrieve Hybrid RAG Kit (MIT Open-Source).

Spec-aware chunking, hybrid BM25+ & dense retrieval with Reciprocal Rank Fusion,
cross-signal telecom reranking, token-budgeted context compression, and
Zindi-compliant submission/evaluation tooling for 3GPP, ITU-T, O-RAN,
TM Forum, and CAMARA standards.
"""

from .chunker import SpecAwareChunker, TelecomChunk, chunk_corpus
from .generator import (
    EvidenceGroundedGenerator,
    GemmaPromptBuilder,
    HuggingFaceGemmaGenerator,
    OllamaGenerator,
    normalize_answer,
)
from .glossary import (
    TELECOM_ACRONYMS,
    expand_telecom_query,
    extract_clause_refs,
    extract_ie_identifiers,
    extract_numeric_tokens,
    extract_spec_ids,
    tokenize_telecom,
)
from .pipeline import (
    EvaluationReport,
    QuestionItem,
    SubmissionRow,
    TelcoRetrievePipeline,
    compute_retrieval_metrics,
    compute_zindi_composite,
)
from .retriever import (
    BM25PlusIndex,
    CrossSignalReranker,
    DenseVectorIndex,
    HybridTelcoRetriever,
    RetrievalResult,
    compress_context_for_budget,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "TELECOM_ACRONYMS",
    "expand_telecom_query",
    "extract_clause_refs",
    "extract_ie_identifiers",
    "extract_numeric_tokens",
    "extract_spec_ids",
    "tokenize_telecom",
    "SpecAwareChunker",
    "TelecomChunk",
    "chunk_corpus",
    "BM25PlusIndex",
    "DenseVectorIndex",
    "CrossSignalReranker",
    "HybridTelcoRetriever",
    "RetrievalResult",
    "compress_context_for_budget",
    "GemmaPromptBuilder",
    "EvidenceGroundedGenerator",
    "OllamaGenerator",
    "HuggingFaceGemmaGenerator",
    "normalize_answer",
    "QuestionItem",
    "SubmissionRow",
    "EvaluationReport",
    "TelcoRetrievePipeline",
    "compute_retrieval_metrics",
    "compute_zindi_composite",
]
