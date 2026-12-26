"""Zindi Gemma-3n Prompt Builder, Answer Normalizer, and Pluggable Generators.

Aligned with the official Zindi TelcoRetrieve Challenge specification:
- Mandated generator model: ``google/gemma-3n-e4b-it``
- Required submission columns: ``ID``, ``input_prompt``, ``answer``
- Valid answers: ``A``..``E`` (multiple choice) or ``TRUE``/``FALSE`` (boolean)
- Evaluation: ``0.7 * Accuracy + 0.3 * Token Efficiency`` (with >= 80% accuracy gate)
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

from .glossary import (
    expand_telecom_query,
    extract_ie_identifiers,
    extract_numeric_tokens,
    extract_spec_ids,
    tokenize_telecom,
)
from .retriever import RetrievalResult

DEFAULT_SYSTEM_PROMPT = (
    "You are a precise telecommunications standards expert (3GPP, ITU-T, O-RAN, TM Forum, CAMARA). "
    "Answer strictly from the cited standard excerpts. "
    "Output ONLY the final answer: a single letter (A-E) for multiple-choice questions, "
    "or TRUE / FALSE for true/false questions. Do not add explanations."
)


class AnswerGenerator(Protocol):
    """Protocol for answer generators (Gemma-3n HF, Ollama, or offline solver)."""

    def generate(
        self,
        prompt: str,
        *,
        question: str,
        question_type: str,
        options: Dict[str, str],
        retrieved: Sequence[RetrievalResult],
    ) -> str:
        ...


class GemmaPromptBuilder:
    """Concise, token-efficient prompt assembler for ``google/gemma-3n-e4b-it``."""

    def __init__(self, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> None:
        self.system_prompt = system_prompt.strip()

    def build_prompt(
        self,
        question: str,
        context: str,
        question_type: str = "mcq",
        options: Optional[Dict[str, str]] = None,
    ) -> str:
        """Assemble the exact ``input_prompt`` sent to Gemma-3n and recorded in Zindi CSV."""
        parts = [f"System: {self.system_prompt}"]
        if context.strip():
            parts.append(f"Context:\n{context.strip()}")
        parts.append(f"Question: {question.strip()}")

        if question_type == "mcq" and options:
            opt_lines = [f"{k}. {v.strip()}" for k, v in sorted(options.items()) if str(v).strip()]
            parts.append("Options:\n" + "\n".join(opt_lines))
            parts.append("Answer (single letter A-E):")
        else:
            parts.append("Answer (TRUE or FALSE):")

        return "\n\n".join(parts)


def normalize_answer(
    raw_output: str,
    question_type: str,
    options: Optional[Dict[str, str]] = None,
) -> str:
    """Strictly parse raw generator output into Zindi-compliant ``A``-``E`` or ``TRUE``/``FALSE``."""
    cleaned = raw_output.strip().upper()
    cleaned = re.sub(r"^(?:ANSWER|FINAL ANSWER|OPTION)\s*[:\-]\s*", "", cleaned).strip()

    if question_type == "tf":
        if re.search(r"\bTRUE\b", cleaned) and not re.search(r"\bFALSE\b", cleaned):
            return "TRUE"
        if re.search(r"\bFALSE\b", cleaned) and not re.search(r"\bTRUE\b", cleaned):
            return "FALSE"
        # Check leading token
        m = re.match(r"^(TRUE|FALSE)\b", cleaned)
        if m:
            return m.group(1)
        return "TRUE" if cleaned.startswith("T") else "FALSE"

    valid_letters = sorted(options.keys()) if options else ["A", "B", "C", "D", "E"]
    valid_set = {k.upper() for k in valid_letters}

    # Exact single letter or letter with punctuation (e.g. "B." or "(C)")
    m_exact = re.match(r"^[\(\[\*]*([A-E])[\)\]\*\.:]?(?:\s|$)", cleaned)
    if m_exact and m_exact.group(1) in valid_set:
        return m_exact.group(1)

    # Search for explicit option letter mention
    m_any = re.search(r"\b([A-E])\b", cleaned)
    if m_any and m_any.group(1) in valid_set:
        return m_any.group(1)

    return valid_letters[0] if valid_letters else "A"


class HuggingFaceGemmaGenerator:
    """Production HuggingFace Transformers adapter for ``google/gemma-3n-e4b-it``.

    Designed for local 24 GB VRAM GPU servers and Zindi's AMD GPU evaluation nodes.
    Imports ``torch`` and ``transformers`` lazily so core package stays zero-dependency.
    """

    def __init__(
        self,
        model_id: str = "google/gemma-3n-e4b-it",
        max_new_tokens: int = 12,
        device_map: str = "auto",
        load_in_4bit: bool = False,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.load_in_4bit = load_in_4bit
        self._tokenizer = None
        self._model = None

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        kwargs = {
            "device_map": self.device_map,
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        }
        if self.load_in_4bit:
            kwargs["load_in_4bit"] = True
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        self._model.eval()

    def generate(
        self,
        prompt: str,
        *,
        question: str,
        question_type: str,
        options: Dict[str, str],
        retrieved: Sequence[RetrievalResult],
    ) -> str:
        _ = (question, retrieved)
        self._lazy_load()
        import torch  # type: ignore

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        gen_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
        raw = self._tokenizer.decode(gen_tokens, skip_special_tokens=True)
        return normalize_answer(raw, question_type, options)


class OllamaGenerator:
    """Local Ollama HTTP generator adapter (pure stdlib, zero external deps)."""

    def __init__(
        self,
        model_name: str = "gemma3n:e4b",
        base_url: Optional[str] = None,
        timeout: int = 120,
    ) -> None:
        self.model_name = model_name
        self.base_url = (base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        *,
        question: str,
        question_type: str,
        options: Dict[str, str],
        retrieved: Sequence[RetrievalResult],
    ) -> str:
        _ = (question, retrieved)
        payload = json.dumps(
            {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 16},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return normalize_answer(str(data.get("response", "")), question_type, options)


class EvidenceGroundedGenerator:
    """Deterministic zero-dependency offline solver for CI, benchmarks, and dry-runs.

    Scores candidate MCQ options or True/False statements purely from the
    retrieved context chunks (lexical overlap, exact numeric/timer/unit/IE/spec
    verification, and negation contradiction checks).
    """

    _NEGATION_WORDS = {"not", "never", "cannot", "no", "prohibited", "forbidden", "without", "excluded", "none"}

    def generate(
        self,
        prompt: str,
        *,
        question: str,
        question_type: str,
        options: Dict[str, str],
        retrieved: Sequence[RetrievalResult],
    ) -> str:
        _ = prompt
        if not retrieved:
            return "TRUE" if question_type == "tf" else (sorted(options.keys())[0] if options else "A")

        if question_type == "tf":
            return self._solve_true_false(question, retrieved)
        return self._solve_mcq(question, options, retrieved)

    def _solve_mcq(
        self,
        question: str,
        options: Dict[str, str],
        retrieved: Sequence[RetrievalResult],
    ) -> str:
        if not options:
            return "A"

        q_exp, _ = expand_telecom_query(question)
        q_tokens = set(tokenize_telecom(q_exp, remove_stopwords=True, split_compounds=True))
        q_nums = set(extract_numeric_tokens(question))
        q_specs = set(extract_spec_ids(question))
        # Extract key integer selectors like "mu = 2" -> "2", "5QI 82" -> "82"
        q_selector_nums = set(re.findall(r"(?:mu\s*=\s*|5qi\s*|qci\s*|sst\s*)(\d+)", question, re.IGNORECASE))

        best_letter = sorted(options.keys())[0]
        best_score = -1e9

        top_chunks = list(retrieved[:3])
        for letter in sorted(options.keys()):
            opt_text = str(options[letter]).strip()
            if not opt_text:
                continue
            opt_exp, _ = expand_telecom_query(opt_text)
            opt_tokens = set(tokenize_telecom(opt_exp, remove_stopwords=True, split_compounds=True))
            opt_nums = set(extract_numeric_tokens(opt_text))
            opt_ies = {x.lower() for x in extract_ie_identifiers(opt_text)}
            opt_specs = set(extract_spec_ids(opt_text))
            opt_plain_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", opt_text))
            opt_low = opt_text.lower()

            score = 0.0
            for rank_idx, res in enumerate(top_chunks):
                # Emphasize top-ranked chunk strongly so secondary distractors don't override #1
                rank_w = 1.0 / (1.0 + 1.15 * rank_idx)
                ch_text = res.chunk.text
                ch_low = ch_text.lower()
                ch_tokens = set(tokenize_telecom(ch_text, remove_stopwords=True, split_compounds=True))
                ch_nums = set(res.chunk.numeric_tokens) | set(extract_numeric_tokens(ch_text))
                ch_plain_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ch_text))
                ch_specs = {res.chunk.spec_id} | set(extract_spec_ids(ch_text))

                # Exact substring match of option phrase inside chunk
                exact_bonus = 2.6 if len(opt_low) >= 4 and opt_low in ch_low else 0.0

                # Exact numeric/timer/unit match
                num_score = 0.0
                if opt_nums:
                    matched = len(opt_nums & ch_nums)
                    unmatched = len(opt_nums - ch_nums)
                    num_score = 2.2 * matched - 1.5 * unmatched
                elif opt_plain_nums:
                    matched = len(opt_plain_nums & ch_plain_nums)
                    unmatched = len(opt_plain_nums - ch_plain_nums)
                    num_score = 1.8 * matched - 1.2 * unmatched

                # IE / Spec match
                ie_score = 2.4 * sum(1 for ie in opt_ies if ie in ch_low)
                spec_score = 2.2 * len(opt_specs & ch_specs) - 1.2 * len(opt_specs - ch_specs)

                # Row / Sentence / Clause-level co-occurrence & token proximity
                cooccur = 0.0
                for seg in re.split(r"(?<=[.!?])\s+|\n+", ch_text):
                    seg_clean = seg.strip()
                    if not seg_clean:
                        continue
                    seg_toks = set(tokenize_telecom(seg_clean, remove_stopwords=True, split_compounds=True))
                    if not seg_toks:
                        continue
                    seg_nums = set(extract_numeric_tokens(seg_clean))
                    seg_plain = set(re.findall(r"\b\d+(?:\.\d+)?\b", seg_clean))
                    seg_cells = [c.strip() for c in seg_clean.split("|") if c.strip()] if "|" in seg_clean else []

                    # Table row key match (e.g., "| 2 | 60 kHz | Normal, Extended | 4 |" for mu=2)
                    row_key_hit = bool(seg_cells and q_selector_nums and seg_cells[0] in q_selector_nums)
                    q_ov = len(q_tokens & seg_toks)
                    o_ov = len(opt_tokens & seg_toks)
                    o_num_ov = len(opt_nums & seg_nums) if opt_nums else len(opt_plain_nums & seg_plain)

                    if row_key_hit and (o_ov > 0 or o_num_ov > 0):
                        # Strong boost when option values appear in the EXACT matching table row!
                        o_ratio = (o_ov + 2 * o_num_ov) / max(1, len(opt_tokens) + len(opt_nums))
                        cooccur = max(cooccur, 5.5 * o_ratio)
                    elif o_ov > 0 and (q_ov > 0 or (q_nums and (q_nums & seg_nums))):
                        # Split clause on conjunctions/commas to reward tight syntactic proximity
                        # (e.g., "downstream ... 49.7664 Gbit/s, while upstream ... 12.4416 Gbit/s")
                        sub_best = 0.0
                        for sub in re.split(r"[,;]\s+(?:while|whereas|paired with|and|by contrast)\b|,\s+", seg_clean, flags=re.IGNORECASE):
                            sub_toks = set(tokenize_telecom(sub, remove_stopwords=True, split_compounds=True))
                            sq = len(q_tokens & sub_toks)
                            so = len(opt_tokens & sub_toks)
                            if sq > 0 and so > 0:
                                sub_best = max(sub_best, (so / max(1, len(opt_tokens))) * (1.6 + 0.65 * min(sq, 5)))
                        base_seg = (o_ov / max(1, len(opt_tokens))) * (1.0 + 0.35 * min(q_ov, 4))
                        cooccur = max(cooccur, base_seg, sub_best)

                # General lexical overlap (excluding pure overlap with question)
                distinct_opt = opt_tokens - q_tokens
                lex = (
                    len(distinct_opt & ch_tokens) / max(1, len(distinct_opt))
                    if distinct_opt
                    else len(opt_tokens & ch_tokens) / max(1, len(opt_tokens))
                )

                # Spec mismatch penalty when query names a spec explicitly
                spec_pen = -1.5 if (q_specs and not (q_specs & ch_specs)) else 0.0

                score += rank_w * (exact_bonus + num_score + ie_score + spec_score + 2.4 * cooccur + 1.1 * lex + spec_pen)

            if score > best_score:
                best_score = score
                best_letter = letter

        return best_letter

    def _solve_true_false(self, question: str, retrieved: Sequence[RetrievalResult]) -> str:
        evidence_chunks = list(retrieved[:2])
        evidence = "\n".join(r.chunk.text for r in evidence_chunks)
        ev_low = evidence.lower()
        q_low = question.lower()

        # 1. Check explicit numeric/unit/timer existence globally first
        q_nums = extract_numeric_tokens(question)
        ev_nums = set(extract_numeric_tokens(evidence))
        q_plain = set(re.findall(r"\b\d+(?:\.\d+)?\b", question))
        ev_plain = set(re.findall(r"\b\d+(?:\.\d+)?\b", evidence))

        def _num_supported(tok: str, text_low: str, nums_set: set, plain_set: set) -> bool:
            if tok in nums_set:
                return True
            # Handle table-split selectors like "5qi5", "qci1", "sst2", "mu=2"
            m = re.match(r"^(5qi|qci|sst|mu)=?(\d+)$", tok)
            if m and m.group(1) in text_low and m.group(2) in plain_set:
                return True
            return False

        if q_nums and any(not _num_supported(n, ev_low, ev_nums, ev_plain) for n in q_nums):
            return "FALSE"

        spec_digits = set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(extract_spec_ids(question))))
        # Also ignore table/clause ref numbers like "10.2.1" or "4.2-1" or "5.7.4"
        ref_digits = set(
            re.findall(
                r"\b\d+(?:\.\d+)?\b",
                " ".join(
                    re.findall(
                        r"(?:§|table|clause|section)\s*[A-Z]?\d+(?:\.\d+)*(?:-\d+)?",
                        question,
                        re.IGNORECASE,
                    )
                ),
            )
        )
        claim_nums = q_plain - spec_digits - ref_digits
        if claim_nums and any(num not in ev_plain for num in claim_nums):
            return "FALSE"

        # 2. Check explicit IE identifier presence
        q_ies = extract_ie_identifiers(question)
        if q_ies and all(ie.lower() not in ev_low for ie in q_ies):
            return "FALSE"

        # 3. Single-segment (sentence or table row) verification!
        # Prevents cross-row table falsehoods (e.g. T3512 paired with T3510's 15 s)
        # and cross-chunk entity swaps (e.g. Non-RT RIC paired with Near-RT RIC's 10 ms - 1 s).
        q_exp, _ = expand_telecom_query(question)
        q_tokens = set(tokenize_telecom(q_exp, remove_stopwords=True, split_compounds=True))
        segments = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", evidence) if s.strip() and not s.strip().startswith("[")]

        best_seg = ""
        best_seg_score = -1.0
        for seg in segments:
            s_toks = set(tokenize_telecom(seg, remove_stopwords=True, split_compounds=True))
            s_nums = set(extract_numeric_tokens(seg))
            s_plain = set(re.findall(r"\b\d+(?:\.\d+)?\b", seg))
            ov = (
                float(len(q_tokens & s_toks))
                + 2.0 * float(len(set(q_nums) & s_nums))
                + 1.8 * float(len(claim_nums & s_plain))
            )
            if ov > best_seg_score:
                best_seg_score = ov
                best_seg = seg

        if not best_seg:
            return "FALSE"

        # All claim numeric/timer tokens MUST appear together in the supporting sentence/row
        seg_nums = set(extract_numeric_tokens(best_seg))
        seg_plain = set(re.findall(r"\b\d+(?:\.\d+)?\b", best_seg))
        if len(q_nums) >= 2 and not all(_num_supported(n, ev_low, seg_nums, seg_plain) for n in q_nums):
            return "FALSE"
        if claim_nums and not all(num in seg_plain for num in claim_nums):
            return "FALSE"

        # Check polarity / entity contrast in best matching chunk (e.g. Non-RT vs Near-RT)
        if "non-rt" in q_low and "near-real-time" in best_seg.lower() and "non-real-time" not in best_seg.lower():
            return "FALSE"
        if "near-rt" in q_low and "non-real-time" in best_seg.lower() and "near-real-time" not in best_seg.lower():
            return "FALSE"

        q_words = set(re.findall(r"[a-z]+", q_low))
        s_words = set(re.findall(r"[a-z]+", best_seg.lower()))
        q_neg = bool(q_words & self._NEGATION_WORDS)
        s_neg = bool(s_words & self._NEGATION_WORDS)
        if q_neg != s_neg:
            return "FALSE"

        # Verify meaningful alignment with the winning segment or top chunk
        seg_toks = set(tokenize_telecom(best_seg, remove_stopwords=True, split_compounds=True))
        top_toks = set(tokenize_telecom(evidence_chunks[0].chunk.text, remove_stopwords=True, split_compounds=True))
        overlap_ratio = len(q_tokens & (seg_toks | top_toks)) / max(1, len(q_tokens))
        return "TRUE" if overlap_ratio >= 0.42 else "FALSE"
