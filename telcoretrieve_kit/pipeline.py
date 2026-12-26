"""End-to-End Zindi TelcoRetrieve Submission & Evaluation Pipeline.

Handles:
- Loading raw or pre-chunked telecom specification corpora (JSON / JSONL / CSV / TXT / MD)
- Loading Zindi-compatible question files (CSV / JSON / JSONL; MCQ A-E and TRUE/FALSE)
- Multi-stage Hybrid RAG retrieval, token-budgeted context compression, prompt assembly
- Generating Zindi-compliant submission CSV (``ID,input_prompt,answer``)
- Computing IR metrics (Recall@1/3/5, MRR, NDCG@5), Accuracy, Prompt Token stats,
  local Token Efficiency proxy, Zindi Composite Score (0.7*Acc + 0.3*TokEff), and Latency
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .chunker import TelecomChunk, chunk_corpus, estimate_tokens
from .generator import (
    AnswerGenerator,
    EvidenceGroundedGenerator,
    GemmaPromptBuilder,
    HuggingFaceGemmaGenerator,
    OllamaGenerator,
    normalize_answer,
)
from .retriever import HybridTelcoRetriever, RetrievalResult, compress_context_for_budget


@dataclass
class QuestionItem:
    """Normalized telecom evaluation/test question (MCQ A-E or TRUE/FALSE)."""

    question_id: str
    question: str
    question_type: str = "mcq"  # "mcq" | "tf"
    options: Dict[str, str] = field(default_factory=dict)
    gold_answer: Optional[str] = None
    relevant_spec_ids: List[str] = field(default_factory=list)
    relevant_clauses: List[str] = field(default_factory=list)
    relevant_chunk_ids: List[str] = field(default_factory=list)


@dataclass
class SubmissionRow:
    """Single row of Zindi submission CSV plus diagnostic metadata."""

    ID: str
    input_prompt: str
    answer: str
    prompt_tokens: int = 0
    citations: List[str] = field(default_factory=list)
    retrieved_chunk_ids: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class EvaluationReport:
    """Aggregated retrieval, answer accuracy, token efficiency, and latency metrics."""

    mode: str
    num_questions: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg_at_5: float
    accuracy: float
    passes_zindi_80pct_gate: bool
    avg_prompt_tokens: float
    token_efficiency_proxy: float
    zindi_composite_score: float
    avg_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def is_chunk_relevant(chunk: TelecomChunk, item: QuestionItem) -> bool:
    """Determine if a retrieved chunk matches ground-truth relevance annotations."""
    if item.relevant_chunk_ids and chunk.chunk_id in item.relevant_chunk_ids:
        return True
    if item.relevant_spec_ids and item.relevant_clauses:
        spec_match = chunk.spec_id.upper() in {s.upper() for s in item.relevant_spec_ids}
        clause_match = any(
            chunk.clause_id.upper() == cl.upper() or chunk.clause_id.upper().startswith(cl.upper() + ".")
            for cl in item.relevant_clauses
        )
        if spec_match and clause_match:
            return True
    elif item.relevant_spec_ids and not item.relevant_clauses:
        if chunk.spec_id.upper() in {s.upper() for s in item.relevant_spec_ids}:
            return True
    return False


def compute_retrieval_metrics(
    per_question_results: Sequence[Tuple[QuestionItem, Sequence[RetrievalResult]]],
) -> Dict[str, float]:
    """Compute Recall@1, Recall@3, Recall@5, MRR, and NDCG@5 across annotated queries."""
    annotated = [
        (item, res)
        for item, res in per_question_results
        if (item.relevant_chunk_ids or item.relevant_spec_ids)
    ]
    if not annotated:
        return {"recall_at_1": 0.0, "recall_at_3": 0.0, "recall_at_5": 0.0, "mrr": 0.0, "ndcg_at_5": 0.0}

    r1 = r3 = r5 = mrr = ndcg5 = 0.0
    n = len(annotated)

    for item, results in annotated:
        rels = [1 if is_chunk_relevant(r.chunk, item) else 0 for r in results[:5]]
        if any(rels[:1]):
            r1 += 1.0
        if any(rels[:3]):
            r3 += 1.0
        if any(rels[:5]):
            r5 += 1.0

        # Reciprocal Rank
        rr = 0.0
        for rank_idx, rel in enumerate(rels, start=1):
            if rel:
                rr = 1.0 / rank_idx
                break
        mrr += rr

        # NDCG@5 (binary relevance)
        dcg = sum(rel / math.log2(rank_idx + 1) for rank_idx, rel in enumerate(rels, start=1) if rel)
        num_rel = sum(rels)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, max(1, num_rel) + 1)) if num_rel else 1.0
        ndcg5 += (dcg / idcg) if num_rel else 0.0

    return {
        "recall_at_1": round(r1 / n, 4),
        "recall_at_3": round(r3 / n, 4),
        "recall_at_5": round(r5 / n, 4),
        "mrr": round(mrr / n, 4),
        "ndcg_at_5": round(ndcg5 / n, 4),
    }


def compute_zindi_composite(
    accuracy: float,
    avg_prompt_tokens: float,
    *,
    min_ref_tokens: float = 120.0,
    max_ref_tokens: float = 1200.0,
) -> Tuple[float, float]:
    """Compute local Token Efficiency proxy and Zindi weighted composite score.

    Official Zindi formula: ``0.7 * Accuracy + 0.3 * Token_Efficiency`` (with an
    80% minimum Accuracy qualification gate). Exact leaderboard Token Efficiency
    is normalized across all submitted prompts; locally we measure a deterministic
    proxy on ``[min_ref_tokens, max_ref_tokens]`` alongside raw average tokens.
    """
    if max_ref_tokens <= min_ref_tokens:
        eff = 1.0
    else:
        eff = 1.0 - (avg_prompt_tokens - min_ref_tokens) / (max_ref_tokens - min_ref_tokens)
        eff = max(0.0, min(1.0, eff))
    composite = 0.7 * accuracy + 0.3 * eff
    return round(eff, 4), round(composite, 4)


def load_corpus(path: str | Path, *, max_tokens: int = 240, overlap_tokens: int = 35) -> List[TelecomChunk]:
    """Load corpus from a JSON/JSONL/CSV/TXT/MD file or a directory of files."""
    p = Path(path)
    docs: List[Dict[str, Any]] = []

    if p.is_dir():
        for file_path in sorted(p.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
                docs.append(
                    {
                        "doc_id": file_path.stem,
                        "text": file_path.read_text(encoding="utf-8", errors="replace"),
                        "metadata": {"filename": file_path.name},
                    }
                )
    elif p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    docs.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            docs.extend(raw)
        elif isinstance(raw, dict) and "documents" in raw:
            docs.extend(raw["documents"])
        elif isinstance(raw, dict) and "chunks" in raw:
            docs.extend(raw["chunks"])
    elif p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                docs.append(dict(row))
    else:
        docs.append({"doc_id": p.stem, "text": p.read_text(encoding="utf-8", errors="replace")})

    return chunk_corpus(docs, max_tokens=max_tokens, overlap_tokens=overlap_tokens)


def load_questions(path: str | Path) -> List[QuestionItem]:
    """Load Zindi-compatible question sets from CSV, JSON, or JSONL."""
    p = Path(path)
    raw_rows: List[Dict[str, Any]] = []

    if p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            raw_rows.extend(dict(r) for r in csv.DictReader(f))
    elif p.suffix.lower() == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    raw_rows.append(json.loads(line))
    elif p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        raw_rows.extend(data if isinstance(data, list) else data.get("questions", []))
    else:
        raise ValueError(f"Unsupported questions file format: {p.suffix}")

    items: List[QuestionItem] = []
    for idx, row in enumerate(raw_rows):
        qid = str(row.get("ID") or row.get("id") or row.get("question_id") or f"Q_{idx+1:04d}")
        qtext = str(row.get("question") or row.get("Question") or row.get("query") or "").strip()

        options: Dict[str, str] = {}
        if isinstance(row.get("options"), dict):
            for k, v in row["options"].items():
                if str(v).strip():
                    options[str(k).strip().upper()] = str(v).strip()
        elif isinstance(row.get("options"), str) and row["options"].strip().startswith("{"):
            parsed = json.loads(row["options"])
            for k, v in parsed.items():
                if str(v).strip():
                    options[str(k).strip().upper()] = str(v).strip()
        else:
            for letter in ("A", "B", "C", "D", "E"):
                for col in (f"option_{letter}", f"Option_{letter}", f"option_{letter.lower()}", letter):
                    val = row.get(col)
                    if val is not None and str(val).strip():
                        options[letter] = str(val).strip()
                        break

        explicit_type = str(row.get("question_type") or row.get("type") or "").strip().lower()
        if explicit_type in ("tf", "true_false", "true/false", "boolean"):
            qtype = "tf"
        elif explicit_type in ("mcq", "multiple_choice", "multiple-choice"):
            qtype = "mcq"
        else:
            qtype = "mcq" if options else "tf"

        gold = row.get("gold_answer") or row.get("answer") or row.get("Answer")
        gold_str = normalize_answer(str(gold), qtype, options) if gold is not None and str(gold).strip() else None

        rel_specs = _as_str_list(row.get("relevant_spec_ids"))
        rel_clauses = _as_str_list(row.get("relevant_clauses"))
        rel_chunks = _as_str_list(row.get("relevant_chunk_ids"))

        items.append(
            QuestionItem(
                question_id=qid,
                question=qtext,
                question_type=qtype,
                options=options,
                gold_answer=gold_str,
                relevant_spec_ids=rel_specs,
                relevant_clauses=rel_clauses,
                relevant_chunk_ids=rel_chunks,
            )
        )
    return items


def _as_str_list(val: Any) -> List[str]:
    if not val:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [x.strip() for x in val.split(";") if x.strip()]
    return [str(val).strip()]


def write_zindi_submission(rows: Sequence[SubmissionRow], output_csv: str | Path) -> Path:
    """Write validated Zindi submission CSV with exact header ``ID,input_prompt,answer``."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: Set[str] = set()

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["ID", "input_prompt", "answer"])
        for row in rows:
            if row.ID in seen_ids:
                raise ValueError(f"Duplicate question ID detected: {row.ID}")
            seen_ids.add(row.ID)
            if not row.input_prompt.strip():
                raise ValueError(f"Empty input_prompt for question ID: {row.ID}")
            if row.answer not in {"A", "B", "C", "D", "E", "TRUE", "FALSE"}:
                raise ValueError(f"Invalid Zindi answer '{row.answer}' for ID: {row.ID}")
            writer.writerow([row.ID, row.input_prompt, row.answer])

    return out_path


class TelcoRetrievePipeline:
    """High-level orchestration pipeline from corpus + questions -> Zindi submission & report."""

    def __init__(
        self,
        retriever: Optional[HybridTelcoRetriever] = None,
        generator: Optional[AnswerGenerator] = None,
        prompt_builder: Optional[GemmaPromptBuilder] = None,
        *,
        top_k: int = 5,
        context_chunks: int = 3,
        context_token_budget: int = 240,
        compress_context: bool = True,
    ) -> None:
        self.retriever = retriever or HybridTelcoRetriever()
        self.generator: AnswerGenerator = generator or EvidenceGroundedGenerator()
        self.prompt_builder = prompt_builder or GemmaPromptBuilder()
        self.top_k = top_k
        self.context_chunks = context_chunks
        self.context_token_budget = context_token_budget
        self.compress_context = compress_context

    def index_chunks(self, chunks: Sequence[TelecomChunk]) -> "TelcoRetrievePipeline":
        self.retriever.index(chunks)
        return self

    def run(
        self,
        questions: Sequence[QuestionItem],
        *,
        retrieval_mode: str = "hybrid_rerank",
    ) -> Tuple[List[SubmissionRow], EvaluationReport]:
        """Run retrieval, prompt assembly, answer generation, and metric evaluation."""
        rows: List[SubmissionRow] = []
        per_q_results: List[Tuple[QuestionItem, List[RetrievalResult]]] = []
        latencies_ms: List[float] = []
        prompt_tokens_list: List[int] = []
        correct_count = 0
        graded_count = 0

        for item in questions:
            t0 = time.perf_counter()
            # Combine question text with option keywords only weakly for retrieval if MCQ
            retrieval_query = item.question
            results = self.retriever.retrieve(retrieval_query, top_k=self.top_k, mode=retrieval_mode)
            per_q_results.append((item, results))

            if self.compress_context:
                context_str, citations = compress_context_for_budget(
                    results,
                    query=item.question,
                    max_tokens=self.context_token_budget,
                    max_chunks=self.context_chunks,
                )
            else:
                top_r = results[: self.context_chunks]
                context_str = "\n\n".join(r.chunk.text for r in top_r)
                citations = [r.chunk.citation() for r in top_r]

            prompt = self.prompt_builder.build_prompt(
                question=item.question,
                context=context_str,
                question_type=item.question_type,
                options=item.options,
            )
            answer = self.generator.generate(
                prompt,
                question=item.question,
                question_type=item.question_type,
                options=item.options,
                retrieved=results,
            )
            answer = normalize_answer(answer, item.question_type, item.options)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            p_toks = estimate_tokens(prompt)

            latencies_ms.append(elapsed_ms)
            prompt_tokens_list.append(p_toks)

            if item.gold_answer is not None:
                graded_count += 1
                if answer == item.gold_answer:
                    correct_count += 1

            rows.append(
                SubmissionRow(
                    ID=item.question_id,
                    input_prompt=prompt,
                    answer=answer,
                    prompt_tokens=p_toks,
                    citations=citations,
                    retrieved_chunk_ids=[r.chunk.chunk_id for r in results],
                    latency_ms=round(elapsed_ms, 3),
                )
            )

        ir = compute_retrieval_metrics(per_q_results)
        accuracy = round(correct_count / graded_count, 4) if graded_count else 0.0
        avg_toks = round(sum(prompt_tokens_list) / max(1, len(prompt_tokens_list)), 2)
        tok_eff, composite = compute_zindi_composite(accuracy, avg_toks)
        avg_lat = round(sum(latencies_ms) / max(1, len(latencies_ms)), 3)

        report = EvaluationReport(
            mode=retrieval_mode,
            num_questions=len(questions),
            recall_at_1=ir["recall_at_1"],
            recall_at_3=ir["recall_at_3"],
            recall_at_5=ir["recall_at_5"],
            mrr=ir["mrr"],
            ndcg_at_5=ir["ndcg_at_5"],
            accuracy=accuracy,
            passes_zindi_80pct_gate=(accuracy >= 0.80) if graded_count else False,
            avg_prompt_tokens=avg_toks,
            token_efficiency_proxy=tok_eff,
            zindi_composite_score=composite,
            avg_latency_ms=avg_lat,
        )
        return rows, report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TelcoRetrieve Hybrid RAG Pipeline (Zindi CSV Submission & Eval)"
    )
    parser.add_argument("--corpus", required=True, help="Path to corpus JSON/JSONL/CSV or spec directory")
    parser.add_argument("--questions", required=True, help="Path to questions CSV/JSON/JSONL")
    parser.add_argument("--output-csv", required=True, help="Destination Zindi submission CSV")
    parser.add_argument("--diagnostics-json", default=None, help="Optional diagnostics & metrics JSON path")
    parser.add_argument(
        "--mode",
        choices=["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    parser.add_argument(
        "--backend",
        choices=["offline", "ollama", "hf-gemma"],
        default="offline",
        help="Answer generator backend (use 'hf-gemma' for official google/gemma-3n-e4b-it)",
    )
    parser.add_argument("--model", default="google/gemma-3n-e4b-it", help="Model name for hf-gemma or ollama")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--context-budget", type=int, default=240, help="Max context tokens for Token Efficiency")
    args = parser.parse_args(argv)

    chunks = load_corpus(args.corpus)
    questions = load_questions(args.questions)

    if args.backend == "hf-gemma":
        gen: AnswerGenerator = HuggingFaceGemmaGenerator(model_id=args.model)
    elif args.backend == "ollama":
        gen = OllamaGenerator(model_name=args.model)
    else:
        gen = EvidenceGroundedGenerator()

    pipe = TelcoRetrievePipeline(
        generator=gen,
        top_k=args.top_k,
        context_token_budget=args.context_budget,
    ).index_chunks(chunks)

    rows, report = pipe.run(questions, retrieval_mode=args.mode)
    write_zindi_submission(rows, args.output_csv)

    if args.diagnostics_json:
        diag_path = Path(args.diagnostics_json)
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(
            json.dumps(
                {
                    "report": report.to_dict(),
                    "rows": [asdict(r) for r in rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(json.dumps(report.to_dict(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
