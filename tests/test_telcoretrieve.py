"""Comprehensive unit, integration, and benchmark tests for telcoretrieve_kit."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from telcoretrieve_kit import (
    BM25PlusIndex,
    CrossSignalReranker,
    DenseVectorIndex,
    EvidenceGroundedGenerator,
    GemmaPromptBuilder,
    HybridTelcoRetriever,
    QuestionItem,
    SpecAwareChunker,
    SubmissionRow,
    TelcoRetrievePipeline,
    chunk_corpus,
    compress_context_for_budget,
    compute_retrieval_metrics,
    compute_zindi_composite,
    expand_telecom_query,
    extract_clause_refs,
    extract_ie_identifiers,
    extract_numeric_tokens,
    extract_spec_ids,
    normalize_answer,
    tokenize_telecom,
)
from telcoretrieve_kit.pipeline import load_corpus, load_questions, main as pipeline_main, write_zindi_submission
from telcoretrieve_kit.telecom_eval import (
    build_telecom_benchmark_corpus,
    build_telecom_benchmark_questions,
    run_benchmark,
)


class TestGlossaryAndExtractors(unittest.TestCase):
    def test_extract_spec_ids_multiple_standards(self) -> None:
        text = "Compare 3GPP TS 38.331, TS23.501, ITU-T G.9804.1, TMF 641, and O-RAN.WG3.E2AP."
        specs = extract_spec_ids(text)
        self.assertIn("TS 38.331", specs)
        self.assertIn("TS 23.501", specs)
        self.assertIn("G.9804.1", specs)
        self.assertIn("TMF641", specs)
        self.assertIn("O-RAN.WG3.E2AP", specs)

    def test_extract_clause_and_table_refs(self) -> None:
        text = "See TS 38.331 § 5.3.3 and Table 5.7.4-1 alongside Clause 10.2.1."
        refs = extract_clause_refs(text)
        self.assertEqual(refs, ["5.3.3", "5.7.4-1", "10.2.1"])

    def test_extract_numeric_tokens_units_timers(self) -> None:
        text = "Start T300 on SRB0 at 30 kHz, 100 MHz bandwidth, mu = 2, 5QI 82, 49.7664 Gbit/s, PER 10^-5."
        nums = extract_numeric_tokens(text)
        for expected in ("t300", "srb0", "30khz", "100mhz", "mu=2", "5qi82", "49.7664gbit/s", "10^-5"):
            self.assertIn(expected, nums)

    def test_extract_ie_identifiers_asn1_and_camelcase(self) -> None:
        text = "RRCSetupRequest carries ue-Identity, establishmentCause, and serviceOrderItem."
        ies = extract_ie_identifiers(text)
        self.assertIn("RRCSetupRequest", ies)
        self.assertIn("ue-Identity", ies)
        self.assertIn("establishmentCause", ies)
        self.assertIn("serviceOrderItem", ies)

    def test_expand_telecom_query_bidirectional_and_boundary_safe(self) -> None:
        expanded, added = expand_telecom_query("What DL rate does 50G-PON use for S-NSSAI?")
        self.assertIn("50 gigabit capable passive optical network", expanded.lower())
        self.assertIn("single network slice selection assistance information", expanded.lower())
        # Ensure 'PON' did not independently fire once '50G-PON' matched
        self.assertNotIn("passive optical network", [a.lower() for a in added])

        rev_exp, rev_added = expand_telecom_query("Radio Resource Control establishment")
        self.assertIn("RRC", rev_added)
        self.assertIn("RRC", rev_exp)

    def test_tokenize_telecom_splits_camelcase_and_keeps_base(self) -> None:
        toks = tokenize_telecom("RRCSetupRequest ue-Identity TS 38.331")
        self.assertIn("rrcsetuprequest", toks)
        self.assertIn("rrc", toks)
        self.assertIn("setup", toks)
        self.assertIn("ue-identity", toks)
        self.assertIn("identity", toks)


class TestSpecAwareChunker(unittest.TestCase):
    def test_preserves_clause_hierarchy_tables_and_asn1(self) -> None:
        doc = """# 5.3 Radio Resource Control
General overview paragraph for NR connection control.

# 5.3.3 RRC connection establishment
Start timer T300 and send RRCSetupRequest on SRB0.
```asn1
RRCSetupRequest-IEs ::= SEQUENCE {
    ue-Identity InitialUE-Identity,
    establishmentCause EstablishmentCause
}
```

# 7.1 Timers
Table 7.1.1-1: RRC Timers
| Timer | Start | Stop |
| --- | --- | --- |
| T300 | RRCSetupRequest | RRCSetup |
| T310 | N310 out-of-sync | N311 in-sync |
"""
        chunker = SpecAwareChunker(max_tokens=160, overlap_tokens=20)
        chunks = chunker.chunk_document(doc, doc_id="3GPP_TS_38_331", spec_id="TS 38.331", release="Rel-17")
        types = {c.content_type for c in chunks}
        self.assertIn("prose", types)
        self.assertIn("asn1_ie", types)
        self.assertIn("table", types)

        asn1_chunks = [c for c in chunks if c.content_type == "asn1_ie"]
        self.assertEqual(asn1_chunks[0].spec_id, "TS 38.331")
        self.assertEqual(asn1_chunks[0].clause_id, "5.3.3")
        self.assertIn("5.3", asn1_chunks[0].clause_path)
        self.assertIn("establishmentCause", asn1_chunks[0].ie_fields)

        table_chunks = [c for c in chunks if c.content_type == "table"]
        self.assertEqual(table_chunks[0].clause_id, "7.1")
        self.assertIn("t300", table_chunks[0].numeric_tokens)

    def test_oversized_table_repeats_header_on_split(self) -> None:
        rows = ["Table 1.1: Big Table", "| ID | Value | Description |", "| --- | --- | --- |"]
        for i in range(25):
            rows.append(f"| {i} | {i * 10} ms | Standardized telecom forwarding profile entry number {i} |")
        chunker = SpecAwareChunker(max_tokens=90, overlap_tokens=10)
        chunks = chunker.chunk_document("# 1.1 Big\n" + "\n".join(rows), doc_id="TEST_SPEC", spec_id="TS 23.501")
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertEqual(ch.content_type, "table")
            self.assertIn("| ID | Value | Description |", ch.text)

    def test_chunk_corpus_accepts_pre_chunked_records(self) -> None:
        records = [
            {
                "chunk_id": "pre_001",
                "doc_id": "TS_38_331",
                "spec_id": "TS 38.331",
                "clause_id": "5.3.3",
                "section_title": "RRC establishment",
                "text": "UE starts T300 on SRB0.",
                "pre_chunked": True,
            }
        ]
        chunks = chunk_corpus(records)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, "pre_001")
        self.assertEqual(chunks[0].citation(), "TS 38.331 | § 5.3.3 | RRC establishment")


class TestHybridRetrieverAndReranker(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = chunk_corpus(build_telecom_benchmark_corpus(), max_tokens=220, overlap_tokens=30)
        cls.retriever = HybridTelcoRetriever(use_glossary_expansion=True).index(cls.chunks)

    def test_bm25_and_dense_return_ranked_results(self) -> None:
        bm25_res = self.retriever.retrieve("RRCSetupRequest T300 SRB0", top_k=3, mode="bm25_only")
        dense_res = self.retriever.retrieve("RRCSetupRequest T300 SRB0", top_k=3, mode="dense_only")
        self.assertEqual(len(bm25_res), 3)
        self.assertEqual(len(dense_res), 3)
        self.assertEqual(bm25_res[0].chunk.spec_id, "TS 38.331")
        self.assertEqual(dense_res[0].chunk.spec_id, "TS 38.331")

    def test_hybrid_rrf_populates_both_rank_channels(self) -> None:
        res = self.retriever.retrieve("TS 38.211 Table 4.2-1 numerology mu = 2", top_k=5, mode="hybrid_rrf")
        self.assertGreater(len(res), 0)
        self.assertTrue(any(r.bm25_rank is not None and r.dense_rank is not None for r in res))
        self.assertEqual(res[0].chunk.spec_id, "TS 38.211")

    def test_cross_signal_reranker_disambiguates_5g_vs_lte_spec(self) -> None:
        res = self.retriever.retrieve(
            "In TS 38.331 § 5.3.3, which IE is inside RRCSetupRequest-IEs?",
            top_k=3,
            mode="hybrid_rerank",
        )
        self.assertEqual(res[0].chunk.spec_id, "TS 38.331")
        self.assertEqual(res[0].chunk.clause_id, "5.3.3")
        self.assertGreater(res[0].rerank_signals["spec"], 0.0)
        self.assertGreater(res[0].rerank_signals["clause"], 0.0)

    def test_custom_embedder_and_neural_reranker_hooks(self) -> None:
        # Verify pluggable dense & neural cross-encoder hooks work seamlessly
        def fake_embed(texts):
            return [[1.0 if "50g" in t.lower() or "49.7664" in t else 0.1, 0.5] for t in texts]

        def fake_rerank(query, texts):
            return [2.0 if "49.7664" in t else -1.0 for t in texts]

        custom = HybridTelcoRetriever(embed_fn=fake_embed, neural_reranker=fake_rerank).index(self.chunks)
        res = custom.retrieve("50G-PON nominal line rate", top_k=2, mode="hybrid_rerank")
        self.assertEqual(res[0].chunk.spec_id, "G.9804.1")
        self.assertIn("neural", res[0].rerank_signals)

    def test_compress_context_for_budget_reduces_tokens_and_preserves_citations(self) -> None:
        res = self.retriever.retrieve("TS 23.501 Table 5.7.4-1 5QI 82", top_k=3, mode="hybrid_rerank")
        raw_total = sum(r.chunk.token_count for r in res)
        compressed, citations = compress_context_for_budget(res, "5QI 82 Packet Delay Budget", max_tokens=140, max_chunks=3)
        self.assertGreater(len(citations), 0)
        self.assertIn("TS 23.501", compressed)
        self.assertIn("82", compressed)
        self.assertLessEqual(len(compressed.split()), raw_total)


class TestPromptNormalizationAndGenerator(unittest.TestCase):
    def test_normalize_answer_mcq_and_tf_variants(self) -> None:
        opts = {"A": "x", "B": "y", "C": "z", "D": "w"}
        self.assertEqual(normalize_answer("Answer: C.", "mcq", opts), "C")
        self.assertEqual(normalize_answer("(b)", "mcq", opts), "B")
        self.assertEqual(normalize_answer("Final Answer: TRUE", "tf"), "TRUE")
        self.assertEqual(normalize_answer("false - contradicts Table 4.2-1", "tf"), "FALSE")

    def test_gemma_prompt_builder_formats_mcq_and_tf(self) -> None:
        builder = GemmaPromptBuilder()
        mcq = builder.build_prompt("What timer?", "[TS 38.331 § 5.3.3]\nStart T300.", "mcq", {"A": "T300", "B": "T310"})
        self.assertIn("Options:", mcq)
        self.assertIn("A. T300", mcq)
        self.assertIn("Answer (single letter A-E):", mcq)

        tf = builder.build_prompt("T300 is started on SRB0.", "[TS 38.331 § 5.3.3]\nStart T300.", "tf")
        self.assertIn("Answer (TRUE or FALSE):", tf)

    def test_evidence_grounded_generator_detects_cross_row_and_entity_contradictions(self) -> None:
        chunks = chunk_corpus(build_telecom_benchmark_corpus(), max_tokens=220, overlap_tokens=30)
        ret = HybridTelcoRetriever().index(chunks)
        gen = EvidenceGroundedGenerator()

        # Cross-row table falsehood: T3512 is 54 min, not 15 s (15 s belongs to T3510)
        q_false = "In TS 24.501 Table 10.2.1, the periodic registration timer T3512 has a default value of 15 s."
        res_f = ret.retrieve(q_false, top_k=3, mode="hybrid_rerank")
        self.assertEqual(gen.generate("", question=q_false, question_type="tf", options={}, retrieved=res_f), "FALSE")

        # True statement verified against table
        q_true = "In TS 23.501 § 5.7.4, standardized 5QI 5 is a Non-GBR flow with Default Priority Level 10 used for IMS Signalling."
        res_t = ret.retrieve(q_true, top_k=3, mode="hybrid_rerank")
        self.assertEqual(gen.generate("", question=q_true, question_type="tf", options={}, retrieved=res_t), "TRUE")

    def test_empty_corpus_handles_queries_safely(self) -> None:
        bm25 = BM25PlusIndex().fit([])
        dense = DenseVectorIndex().fit([])
        hyb = HybridTelcoRetriever().index([])
        self.assertEqual(bm25.search("TS 38.331"), [])
        self.assertEqual(dense.search("TS 38.331"), [])
        self.assertEqual(hyb.retrieve("TS 38.331"), [])
        ctx, cits = compress_context_for_budget([], "TS 38.331")
        self.assertEqual((ctx, cits), ("", []))


class TestPipelineIOAndMetrics(unittest.TestCase):
    def test_retrieval_and_zindi_composite_metrics_math(self) -> None:
        chunks = chunk_corpus(build_telecom_benchmark_corpus(), max_tokens=220, overlap_tokens=30)
        ret = HybridTelcoRetriever().index(chunks)
        q1 = build_telecom_benchmark_questions()[0]
        r1 = ret.retrieve(q1.question, top_k=5, mode="hybrid_rerank")
        ir = compute_retrieval_metrics([(q1, r1)])
        self.assertEqual(ir["recall_at_1"], 1.0)
        self.assertEqual(ir["mrr"], 1.0)

        eff, comp = compute_zindi_composite(0.90, 228.0, min_ref_tokens=120.0, max_ref_tokens=1200.0)
        self.assertAlmostEqual(eff, 0.9, places=3)
        self.assertAlmostEqual(comp, 0.9, places=3)

    def test_write_zindi_submission_enforces_schema_and_rejects_bad_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub.csv"
            rows = [
                SubmissionRow(ID="Q1", input_prompt="Prompt 1", answer="A"),
                SubmissionRow(ID="Q2", input_prompt="Prompt 2", answer="FALSE"),
            ]
            write_zindi_submission(rows, out)
            with out.open("r", encoding="utf-8", newline="") as f:
                parsed = list(csv.DictReader(f))
            self.assertEqual(len(parsed), 2)
            self.assertEqual(list(parsed[0].keys()), ["ID", "input_prompt", "answer"])
            self.assertEqual(parsed[1]["answer"], "FALSE")

            # Invalid answer must raise ValueError
            with self.assertRaises(ValueError):
                write_zindi_submission([SubmissionRow(ID="Q3", input_prompt="P", answer="MAYBE")], out)

            # Duplicate ID must raise ValueError
            with self.assertRaises(ValueError):
                write_zindi_submission(
                    [
                        SubmissionRow(ID="Q1", input_prompt="P1", answer="A"),
                        SubmissionRow(ID="Q1", input_prompt="P2", answer="B"),
                    ],
                    out,
                )

    def test_end_to_end_cli_pipeline_json_csv_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            corpus_path = tmp_dir / "corpus.json"
            q_csv_path = tmp_dir / "questions.csv"
            out_csv = tmp_dir / "submission.csv"
            diag_json = tmp_dir / "diagnostics.json"

            corpus_path.write_text(json.dumps(build_telecom_benchmark_corpus()[:4]), encoding="utf-8")
            with q_csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["ID", "question", "option_A", "option_B", "option_C", "option_D", "answer"])
                w.writerow(["Z_01", "Which timer starts on RRCSetupRequest in TS 38.331?", "T300", "T310", "T311", "T3510", "A"])
                w.writerow(["Z_02", "In TS 38.331, RRCReconfiguration is sent on SRB1.", "", "", "", "", "TRUE"])

            rc = pipeline_main(
                [
                    "--corpus",
                    str(corpus_path),
                    "--questions",
                    str(q_csv_path),
                    "--output-csv",
                    str(out_csv),
                    "--diagnostics-json",
                    str(diag_json),
                    "--mode",
                    "hybrid_rerank",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())
            self.assertTrue(diag_json.exists())

            loaded_qs = load_questions(q_csv_path)
            self.assertEqual(loaded_qs[0].question_type, "mcq")
            self.assertEqual(loaded_qs[1].question_type, "tf")

            with out_csv.open("r", encoding="utf-8", newline="") as f:
                sub_rows = list(csv.DictReader(f))
            self.assertEqual(len(sub_rows), 2)
            self.assertEqual(sub_rows[0]["answer"], "A")
            self.assertEqual(sub_rows[1]["answer"], "TRUE")

    def test_load_corpus_directory_markdown_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "spec1.md").write_text("# 4.1 Test Clause\nTS 38.331 timer T300 starts on SRB0.", encoding="utf-8")
            chunks_dir = load_corpus(d)
            self.assertEqual(len(chunks_dir), 1)
            self.assertEqual(chunks_dir[0].spec_id, "TS 38.331")

            jsonl = d / "corpus.jsonl"
            jsonl.write_text(json.dumps({"doc_id": "D1", "spec_id": "TMF641", "text": "# 4.1 API\nPOST /serviceOrder"}) + "\n", encoding="utf-8")
            chunks_jsonl = load_corpus(jsonl)
            self.assertEqual(len(chunks_jsonl), 1)
            self.assertEqual(chunks_jsonl[0].spec_id, "TMF641")

    def test_builtin_telecom_benchmark_hybrid_rerank_beats_pure_bm25(self) -> None:
        summary = run_benchmark(context_budget=210)
        base = summary["reports"]["pure_bm25_baseline"]
        best = summary["reports"]["hybrid_rerank"]
        deltas = summary["deltas_hybrid_rerank_vs_pure_bm25"]

        self.assertGreater(best["recall_at_1"], base["recall_at_1"])
        self.assertGreater(best["mrr"], base["mrr"])
        self.assertGreater(best["ndcg_at_5"], base["ndcg_at_5"])
        self.assertGreaterEqual(best["recall_at_5"], 0.95)
        self.assertTrue(best["passes_zindi_80pct_gate"])
        self.assertGreater(deltas["prompt_token_reduction_pct"], 10.0)
        self.assertGreater(deltas["delta_zindi_composite"], 0.0)


if __name__ == "__main__":
    unittest.main()
