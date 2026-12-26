# TelcoRetrieve Hybrid RAG Kit (`v1.0.0`, MIT)

Open-source, spec-aware multi-stage **Telecom Hybrid RAG Engine** engineered for the **Zindi TelcoRetrieve Challenge: Unlocking Telco Knowledge** (ITU × GSMA × AMD).

## Competition Alignment (Zindi Rules Verified)
- **Target Evaluation Metric:** Weighted composite score **`0.7 × Accuracy + 0.3 × Token Efficiency`** with a mandatory **`>= 80%` Accuracy qualification gate**.
- **Mandated Generator:** `google/gemma-3n-e4b-it` (supported via `HuggingFaceGemmaGenerator` and local `OllamaGenerator`, plus a deterministic zero-dependency `EvidenceGroundedGenerator` for CI/offline verification).
- **Exact Submission CSV Schema:** `ID,input_prompt,answer` (`A`–`E` for MCQ; `TRUE`/`FALSE` for boolean questions).
- **Open-Source & Reproducibility:** 100% MIT-licensed Python 3 standard-library core (`0` mandatory dependencies), with clean plug-in adapters for `farbodtavakkoli/OTel-Embedding-600M`, `farbodtavakkoli/OTel-Reranker-0.6B`, `numpy`, `sentence-transformers`, `transformers`, and Ollama — ready for Zindi's Top-10 48-hour AMD GPU code review.

---

## Architecture

1. **Spec-Aware Telecom Chunker (`telcoretrieve_kit/chunker.py`):**
   - Preserves standard IDs (`TS 38.331`, `ITU-T G.9804.1`, `TMF641`, `O-RAN.WG3.E2AP`, `CAMARA-QoD`) and hierarchical clause breadcrumbs (`§ 5.3 -> § 5.3.3`).
   - Isolates Markdown/ASCII parameter tables (repeating headers if split) and ASN.1 / IE definition blocks so structured facts stay intact.
   - Extracts acronyms, IE fields (`RRCSetupRequest`, `ue-Identity`, `establishmentCause`), and numeric/timer/unit tokens (`T300`, `30 kHz`, `5QI 82`, `49.7664 Gbit/s`).
2. **Domain Glossary & Entity Extractors (`telcoretrieve_kit/glossary.py`):**
   - Bidirectional 3GPP / ITU-T / O-RAN / TM Forum / CAMARA acronym expander (`RRC`, `5QI`, `NGAP`, `NAS`, `S-NSSAI`, `SUCI`, `SCS`, `BWP`, `Near-RT RIC`, `50G-PON`, `QoD`, `TMF641`, etc.) with longest-first hyphen-safe boundary matching.
3. **Hybrid Multi-Stage Retriever (`telcoretrieve_kit/retriever.py`):**
   - **Stage 1a (Sparse):** Field-weighted Okapi **BM25+** with dampened bidirectional telecom glossary expansion.
   - **Stage 1b (Dense):** Pluggable neural embedder (`OTel-Embedding-600M` / SentenceTransformers / Ollama) with deterministic signed-hashing char/word n-gram TF-IDF vector fallback (NumPy-accelerated when available).
   - **Stage 2 (Fusion):** **Reciprocal Rank Fusion (RRF)**.
   - **Stage 3 (Cross-Signal Reranker):** Fuses normalized RRF with exact Spec ID match/conflict disambiguation, Clause § match, numeric/timer/unit overlap, IE/ASN.1 match, exact expansion-phrase matching, table/IE content-type boosts, lexical coverage, and optional `OTel-Reranker-0.6B` cross-encoder blending.
   - **Stage 4 (Token-Budgeted Extractive Compressor):** Trims retrieved chunks to highest-signal sentences/table rows under a configurable token budget to maximize Zindi's **30% Token Efficiency** weight.
4. **Submission & Evaluation Pipeline (`telcoretrieve_kit/pipeline.py`):**
   - Loads raw specs or pre-chunked `TelcoRetrieve-Chunks` (JSON/JSONL/CSV/TXT/MD) and Zindi CSV/JSON questions.
   - Outputs schema-validated `ID,input_prompt,answer` CSV plus optional diagnostics JSON (`Recall@1/3/5`, `MRR`, `NDCG@5`, `Accuracy`, prompt token count, composite score, latency).

---

## Measured Built-in Telecom Benchmark

20 telecom specifications (including realistic LTE `TS 36.xxx` / `TS 23.401` / `TS 24.301`, XGS-PON `G.9807.1`, `O-RAN.WG2.A1AP`, and `TMF622` sibling distractors), 42 chunks, 24 questions (16 MCQ + 8 TRUE/FALSE), run via `python -m telcoretrieve_kit.telecom_eval`:

| Mode | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 | Acc (Offline) | Avg Prompt Tokens | Token Eff. Proxy | Zindi Composite (0.7/0.3) | Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pure_bm25_baseline` | 0.8333 | 1.0000 | 1.0000 | 0.9167 | 0.9202 | 0.8750 | 400.5 | 0.7403 | 0.8346 | 7.8 ms |
| `dense_only` | 0.9167 | 1.0000 | 1.0000 | 0.9514 | 0.9475 | 0.9583 | 321.8 | 0.8131 | 0.9147 | 8.4 ms |
| `hybrid_rrf` | 0.8750 | 1.0000 | 1.0000 | 0.9306 | 0.9361 | 0.9167 | 319.7 | 0.8151 | 0.8862 | 10.3 ms |
| **`hybrid_rerank`** | **0.9583** | **1.0000** | **1.0000** | **0.9792** | **0.9773** | **0.9583** | **319.3** | **0.8155** | **0.9155** | **19.3 ms** |

**Measured Gain (`hybrid_rerank` vs `pure_bm25_baseline`):**
- **Recall@1:** `+12.50 pp` (`0.8333 -> 0.9583`)
- **MRR:** `+6.25 pp` (`0.9167 -> 0.9792`)
- **NDCG@5:** `+5.71 pp` (`0.9202 -> 0.9773`)
- **Accuracy:** `+8.33 pp` (`0.8750 -> 0.9583`, passes Zindi `>= 80%` gate)
- **Prompt Token Reduction:** `-20.28%` (`400.5 -> 319.3` avg tokens)
- **Zindi Composite (`0.7*Acc + 0.3*TokEff`):** `+8.09 pp` (`0.8346 -> 0.9155`)

---

## Quickstart

```bash
# 1. Run built-in multi-standard telecom benchmark (zero dependencies)
python -m telcoretrieve_kit.telecom_eval

# 2. Run unit & integration test suite
python -m unittest discover -s tests -v

# 3. Run Zindi submission pipeline (offline dry-run)
python -m telcoretrieve_kit.pipeline \
  --corpus data/telcoretrieve_chunks.jsonl \
  --questions data/test_questions.csv \
  --output-csv submissions/submission.csv \
  --diagnostics-json submissions/diagnostics.json \
  --mode hybrid_rerank \
  --context-budget 210

# 4. Run with official Zindi generator (google/gemma-3n-e4b-it on GPU)
pip install -e ".[ml]"
python -m telcoretrieve_kit.pipeline \
  --corpus data/telcoretrieve_chunks.jsonl \
  --questions data/test_questions.csv \
  --output-csv submissions/gemma3n_submission.csv \
  --backend hf-gemma \
  --model google/gemma-3n-e4b-it \
  --mode hybrid_rerank \
  --context-budget 220
```

## License

Released under the [MIT License](LICENSE).
