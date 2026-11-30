"""Reproduce camera-ready analyses using only checked-in cached outputs.

Run from the repository root with:
    PYTHONPATH=. python3 scripts/camera_ready_analysis.py
"""
import csv
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app import pipeline, scorer
from app.acronym_map import lookup_acronym, lookup_phrase_alias
from app.dictionary import get_max_term_tokens, get_term_strings
from app.letter_composer import MAX_LETTER_WINDOW, compose_letter_acronym_spans
from app.tokenizer import normalize, separators, tokenize
from scripts import comparison_real_audio as comparison
from scripts import evaluate_accuracy as evaluation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "camera_ready"
COMPARE_CSV = ROOT / "reports" / "comparison_real_audio.csv"
TRANSCRIPT_DIR = ROOT / "data" / "stt_transcripts"
EXPECTED_DIR = ROOT / "data" / "volunteer_audio"
SEED = 20261130
BOOTSTRAPS = 10_000
CORRECTORS = ("mozhi", "ollama_naive", "ollama_dict")
CORRECTOR_COLUMNS = {
    "mozhi": "mozhi_corrected",
    "ollama_naive": "ollama_naive_corrected",
    "ollama_dict": "ollama_dict_corrected",
}


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_records() -> list[dict]:
    with COMPARE_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cached = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in TRANSCRIPT_DIR.glob("*.json")
    }
    if len(rows) != 32:
        raise ValueError(f"Expected 32 cached comparison rows, found {len(rows)}")
    records = []
    for row in rows:
        name = row["file"]
        if name not in cached:
            raise ValueError(f"Missing cached STT transcript for {name}")
        stt_text = cached[name]["transcript"]
        if stt_text != row["stt_text"]:
            raise ValueError(f"{name}: cached STT differs from comparison CSV")
        expected_path = EXPECTED_DIR / f"{name}.expected.txt"
        expected_text = expected_path.read_text(encoding="utf-8").strip()
        if expected_text != row["expected_text"].strip():
            raise ValueError(f"{name}: expected text differs from comparison CSV")
        records.append({**row, "stt_text": stt_text, "expected_text": expected_text})
    return records


def load_e0() -> dict:
    history = [
        {
            "commit": "7b091a8",
            "finding": "The earliest reachable pipeline version already has DP selection; no pre-DP greedy implementation is available in this repository history.",
        }
    ]
    cache_languages = sorted(
        {
            json.loads(path.read_text(encoding="utf-8")).get("detected_language")
            for path in TRANSCRIPT_DIR.glob("*.json")
        }
    )
    behavior = [
        "tokenize() preserves source-case tokens and character offsets; normalize() lowercases only for matching and strips surrounding apostrophes.",
        "Punctuation is excluded from token matching but is not globally deleted from the transcript.",
        "Corrections splice canonical dictionary casing into matched spans; all untouched source text, including punctuation, remains verbatim.",
    ]
    return {
        "target_tag": "paper-final-benchmark",
        "target_commit": "4f2ebb8bbf5454ab9261c5955582cecc63c51a62",
        "selector_history": history,
        "ablation_selector": "standalone greedy left-to-right selector, because no pre-DP implementation exists in reachable history",
        "cached_transcripts": len(list(TRANSCRIPT_DIR.glob("*.json"))),
        "cached_detected_languages": cache_languages,
        "whisper_call_source": {
            "model_default": 'parser.add_argument("--model", default="base.en")',
            "model_load": 'WhisperModel(args.model, device="cpu", compute_type="int8")',
            "transcribe": 'model.transcribe(str(audio_path), beam_size=5)',
            "language_argument": "omitted; faster-whisper receives its default language=None",
            "cache_provenance_limit": "Cached JSON records detected_language=en but do not record the model name or transcribe arguments; source defaults/call sites are verified, but the prior run's exact runtime invocation cannot be independently recovered from cache metadata.",
        },
        "casing_punctuation_three_lines": behavior,
        "text_scoring": "Word-level, case-insensitive and punctuation-insensitive; expected transcripts retain the historical trailing acronym annotation line, as in the tagged evaluation.",
    }


def make_result(name: str, stt: str, expected: str, corrector) -> evaluation.FileResult:
    return evaluation.evaluate_pair(name, stt, expected, corrector=corrector, stt_source="cached")


def score_correctors(records: list[dict]) -> tuple[list[dict], dict]:
    per_record = []
    scored: dict[str, dict] = {}
    for record in records:
        name, stt, expected = record["file"], record["stt_text"], record["expected_text"]
        mozhi = pipeline.correct_text(stt)
        outputs = {
            "mozhi": (mozhi.corrected_text, mozhi),
        }
        stt_words = evaluation.to_words(stt)
        for corrector, column in (
            ("ollama_naive", "ollama_naive_corrected"),
            ("ollama_dict", "ollama_dict_corrected"),
        ):
            output = record[column]
            method = corrector
            matches = comparison.synthetic_matches(stt_words, output, method)
            outputs[corrector] = (output, SimpleNamespace(corrected_text=output, matches=matches))

        scored[name] = {}
        row = {"file": name}
        for corrector in CORRECTORS:
            output, result = outputs[corrector]
            file_result = make_result(
                name,
                stt,
                expected,
                corrector=lambda _text, value=result: value,
            )
            stt_errors = [r for r in file_result.rows if r.row_type == "stt_error"]
            phonetic = [r for r in stt_errors if r.category == evaluation.PHONETIC]
            catches = [r for r in phonetic if r.fixed]
            regressions = [r for r in file_result.rows if r.row_type == "regression"]
            metric = {
                "ref_words": file_result.raw.ref_words,
                "raw_errors": file_result.raw.errors,
                "corrected_errors": file_result.corrected.errors,
                "phonetic_errors": len(phonetic),
                "catches": len(catches),
                "regressions": len(regressions),
                "raw_correct_words": sum(
                    block.hyp_end - block.hyp_start
                    for block in evaluation.align(
                        [w.norm for w in evaluation.to_words(stt)],
                        [w.norm for w in evaluation.to_words(expected)],
                    )
                    if block.tag == "equal"
                ),
            }
            scored[name][corrector] = {
                "file_result": file_result,
                "result": result,
                "metrics": metric,
                "stt_text": stt,
                "expected_text": expected,
                "output_text": output,
            }
            for key, value in metric.items():
                row[f"{corrector}_{key}"] = value
        per_record.append(row)
    return per_record, scored


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def one_sample_tests(values: list[float]) -> dict:
    nonzero = [value for value in values if abs(value) > 1e-12]
    positives = sum(value > 0 for value in nonzero)
    n = len(nonzero)
    if not n:
        sign_p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(positives, n - positives) + 1)) / (2**n)
        sign_p = min(1.0, 2 * tail)

    abs_values = [abs(value) for value in nonzero]
    sorted_values = sorted((value, index) for index, value in enumerate(abs_values))
    rank2 = [0] * n
    position = 0
    while position < n:
        end = position + 1
        while end < n and sorted_values[end][0] == sorted_values[position][0]:
            end += 1
        average_rank2 = (position + 1 + end)  # 2 * average of 1-based ranks
        for _, original_index in sorted_values[position:end]:
            rank2[original_index] = average_rank2
        position = end
    positive_sum = sum(rank for rank, value in zip(rank2, nonzero) if value > 0)
    total = sum(rank2)
    distribution = [0] * (total + 1)
    distribution[0] = 1
    for rank in rank2:
        for subtotal in range(total - rank, -1, -1):
            if distribution[subtotal]:
                distribution[subtotal + rank] += distribution[subtotal]
    observed_distance = abs(2 * positive_sum - total)
    wilcoxon_p = sum(
        count for subtotal, count in enumerate(distribution)
        if abs(2 * subtotal - total) >= observed_distance
    ) / (2**n) if n else 1.0
    return {
        "n_nonzero": n,
        "positive": positives,
        "negative": n - positives,
        "sign_test_two_sided_p": sign_p,
        "wilcoxon_t_plus": positive_sum / 2,
        "wilcoxon_t_minus": (total - positive_sum) / 2,
        "wilcoxon_signed_rank_exact_two_sided_p": min(1.0, wilcoxon_p),
    }


def confidence_intervals(per_record: list[dict]) -> dict:
    names = [row["file"] for row in per_record]
    vectors = {
        corrector: [
            {
                key: row[f"{corrector}_{key}"]
                for key in ("ref_words", "raw_errors", "corrected_errors", "phonetic_errors", "catches", "regressions")
            }
            for row in per_record
        ]
        for corrector in CORRECTORS
    }
    rng = random.Random(SEED)
    samples = [[rng.randrange(len(names)) for _ in names] for _ in range(BOOTSTRAPS)]
    ci = {}
    sampled_deltas = defaultdict(list)
    for corrector, rows in vectors.items():
        draws = defaultdict(list)
        for indices in samples:
            aggregate = [rows[i] for i in indices]
            refs = sum(row["ref_words"] for row in aggregate)
            raw = sum(row["raw_errors"] for row in aggregate)
            corrected = sum(row["corrected_errors"] for row in aggregate)
            phonetic = sum(row["phonetic_errors"] for row in aggregate)
            catches = sum(row["catches"] for row in aggregate)
            regressions = sum(row["regressions"] for row in aggregate)
            delta = (raw - corrected) / refs
            draws["raw_wer"].append(raw / refs)
            draws["corrected_wer"].append(corrected / refs)
            draws["delta_wer"].append(delta)
            if phonetic:
                draws["catch_rate"].append(catches / phonetic)
            draws["regressions_per_1000_reference_words"].append(regressions * 1000 / refs)
            sampled_deltas[corrector].append(delta)
        refs = sum(row["ref_words"] for row in rows)
        raw = sum(row["raw_errors"] for row in rows)
        corrected = sum(row["corrected_errors"] for row in rows)
        phonetic = sum(row["phonetic_errors"] for row in rows)
        catches = sum(row["catches"] for row in rows)
        regressions = sum(row["regressions"] for row in rows)
        point = {
            "raw_wer": raw / refs,
            "corrected_wer": corrected / refs,
            "delta_wer": (raw - corrected) / refs,
            "catch_rate": catches / phonetic if phonetic else math.nan,
            "regressions_per_1000_reference_words": regressions * 1000 / refs,
        }
        ci[corrector] = {
            key: {
                "estimate": point[key] if math.isfinite(point[key]) else None,
                "ci95_percentile": (
                    [percentile(values, 0.025), percentile(values, 0.975)]
                    if values else None
                ),
            }
            for key, values in draws.items()
        }
        per_file_delta = [
            (row[f"{corrector}_raw_errors"] - row[f"{corrector}_corrected_errors"])
            / row[f"{corrector}_ref_words"]
            for row in per_record
        ]
        ci[corrector]["per_record_delta_vs_zero_tests"] = one_sample_tests(per_file_delta)

    paired = {}
    for other in ("ollama_naive", "ollama_dict"):
        differences = [
            left - right
            for left, right in zip(sampled_deltas["mozhi"], sampled_deltas[other])
        ]
        per_file = []
        for row in per_record:
            mozhi_delta = (row["mozhi_raw_errors"] - row["mozhi_corrected_errors"]) / row["mozhi_ref_words"]
            other_delta = (row[f"{other}_raw_errors"] - row[f"{other}_corrected_errors"]) / row[f"{other}_ref_words"]
            per_file.append(mozhi_delta - other_delta)
        paired[f"mozhi_minus_{other}_delta_wer"] = {
            "estimate": statistics.mean(per_file),
            "ci95_percentile": [percentile(differences, 0.025), percentile(differences, 0.975)],
            "tests_on_per_recording_paired_delta_wer": one_sample_tests(per_file),
        }
    return {
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
        "resampling_unit": "recording, paired across all correctors",
        "percentile_method": "linear interpolation at (n - 1) * p",
        "delta_wer_definition": "raw WER minus corrected WER; positive means fewer errors after correction",
        "paired_delta_definition": "Mozhi delta WER minus comparator delta WER; positive favors Mozhi",
        "correctors": ci,
        "paired_comparisons": paired,
    }


def spoken_expected(name: str, expected_text: str) -> str:
    if not name.startswith("vol"):
        return expected_text
    lines = expected_text.splitlines()
    if len(lines) > 1 and re.fullmatch(r"[A-Z0-9][A-Z0-9.+/#_-]*(?:\s+[A-Z0-9][A-Z0-9.+/#_-]*)*", lines[-1].strip()):
        return "\n".join(lines[:-1]).strip()
    return expected_text


def term_occurrences(expected_text: str) -> list[tuple[str, int, int]]:
    expected = [word.norm for word in evaluation.to_words(expected_text)]
    occurrences = []
    unique_terms = sorted(set(get_term_strings()), key=str.casefold)
    for term in unique_terms:
        term_words = [word.norm for word in evaluation.to_words(term)]
        if not term_words:
            continue
        for start in range(len(expected) - len(term_words) + 1):
            if expected[start : start + len(term_words)] == term_words:
                occurrences.append((term, start, start + len(term_words)))
    return occurrences


def aligned_reference_hits(hypothesis: str, expected: str, occurrences: list[tuple[str, int, int]]) -> set[int]:
    hyp_words = [word.norm for word in evaluation.to_words(hypothesis)]
    exp_words = [word.norm for word in evaluation.to_words(expected)]
    ref_to_hyp = {}
    for block in evaluation.align(hyp_words, exp_words):
        if block.tag == "equal":
            for offset in range(block.ref_end - block.ref_start):
                ref_to_hyp[block.ref_start + offset] = block.hyp_start + offset
    correct = set()
    for index, (_, start, end) in enumerate(occurrences):
        mapped = [ref_to_hyp.get(ref_index) for ref_index in range(start, end)]
        if (
            all(value is not None for value in mapped)
            and mapped == list(range(mapped[0], mapped[0] + len(mapped)))
        ):
            correct.add(index)
    return correct


def domain_accuracy(records: list[dict], scored: dict) -> tuple[list[dict], dict]:
    rows_by_term = {}
    total_occurrences = defaultdict(int)
    total_correct = defaultdict(int)
    for record in records:
        name = record["file"]
        expected = spoken_expected(name, record["expected_text"])
        occurrences = term_occurrences(expected)
        raw_correct = aligned_reference_hits(record["stt_text"], expected, occurrences)
        correct_by_corrector = {
            corrector: aligned_reference_hits(scored[name][corrector]["output_text"], expected, occurrences)
            for corrector in CORRECTORS
        }
        for index, (term, _, _) in enumerate(occurrences):
            cell = rows_by_term.setdefault(term, {"occurrences": 0, "raw_correct": 0, **{c + "_correct": 0 for c in CORRECTORS}})
            cell["occurrences"] += 1
            cell["raw_correct"] += index in raw_correct
            for corrector in CORRECTORS:
                cell[corrector + "_correct"] += index in correct_by_corrector[corrector]
        total_occurrences["all"] += len(occurrences)
        total_correct["raw"] += len(raw_correct)
        for corrector in CORRECTORS:
            total_correct[corrector] += len(
                aligned_reference_hits(scored[name][corrector]["output_text"], expected, occurrences)
            )
    rows = []
    for term, data in sorted(rows_by_term.items(), key=lambda item: item[0].casefold()):
        row = {"term": term, **data}
        row["raw_accuracy"] = data["raw_correct"] / data["occurrences"]
        for corrector in CORRECTORS:
            row[corrector + "_accuracy"] = data[corrector + "_correct"] / data["occurrences"]
        rows.append(row)
    aggregate = {
        "term": "__ALL__",
        "occurrences": total_occurrences["all"],
        "raw_correct": total_correct["raw"],
        "raw_accuracy": total_correct["raw"] / total_occurrences["all"] if total_occurrences["all"] else math.nan,
    }
    for corrector in CORRECTORS:
        aggregate[corrector + "_correct"] = total_correct[corrector]
        aggregate[corrector + "_accuracy"] = total_correct[corrector] / total_occurrences["all"] if total_occurrences["all"] else math.nan
    rows.append(aggregate)
    return rows, aggregate


def classify_edit(match, stt_text: str, expected_text: str) -> dict:
    stt_words = evaluation.to_words(stt_text)
    expected_words = evaluation.to_words(expected_text)
    covered = [
        index for index, word in enumerate(stt_words)
        if word.start >= match.start and word.end <= match.end
    ]
    raw_words = [word.norm for word in stt_words[covered[0] : covered[-1] + 1]] if covered else []
    ref_by_hyp = defaultdict(set)
    if covered:
        for block in evaluation.align(
            [word.norm for word in stt_words],
            [word.norm for word in expected_words],
        ):
            if block.hyp_start < covered[-1] + 1 and block.hyp_end > covered[0]:
                if block.tag == "equal":
                    for hyp_index in range(max(block.hyp_start, covered[0]), min(block.hyp_end, covered[-1] + 1)):
                        ref_by_hyp[hyp_index].add(block.ref_start + hyp_index - block.hyp_start)
                else:
                    ref_span = set(range(block.ref_start, block.ref_end))
                    for hyp_index in range(max(block.hyp_start, covered[0]), min(block.hyp_end, covered[-1] + 1)):
                        ref_by_hyp[hyp_index].update(ref_span)
    ref_indices = sorted({index for hyp_index in covered for index in ref_by_hyp[hyp_index]})
    if ref_indices:
        ref_span = [word.norm for word in expected_words[min(ref_indices) : max(ref_indices) + 1]]
    else:
        ref_span = []
    replacement_words = [word.norm for word in evaluation.to_words(match.replacement)]
    if raw_words != ref_span and replacement_words == ref_span:
        outcome = "fix"
    elif raw_words == ref_span and replacement_words != ref_span:
        outcome = "regression"
    else:
        outcome = "neutral"
    return {
        "outcome": outcome,
        "raw_span": " ".join(word.text for word in stt_words[covered[0] : covered[-1] + 1]) if covered else "",
        "reference_span": " ".join(word.text for word in expected_words[min(ref_indices) : max(ref_indices) + 1]) if ref_indices else "",
        "corrected_span": match.replacement,
    }


def collect_edits(scored: dict) -> list[dict]:
    rows = []
    for name in sorted(scored):
        for corrector in CORRECTORS:
            item = scored[name][corrector]
            for index, match in enumerate(item["result"].matches, start=1):
                if match.original == match.replacement:
                    continue
                classified = classify_edit(match, item["stt_text"], item["expected_text"])
                rows.append({
                    "file": name,
                    "corrector": corrector,
                    "edit": index,
                    "raw_span": classified["raw_span"],
                    "corrected_span": classified["corrected_span"],
                    "reference_span": classified["reference_span"],
                    "score": getattr(match, "score", ""),
                    "method": match.method,
                    "outcome": classified["outcome"],
                })
    return rows


def spans_csv(scored: dict) -> list[dict]:
    rows = []
    for name in sorted(scored):
        for corrector in CORRECTORS:
            item = scored[name][corrector]
            file_result = item["file_result"]
            stt_words = evaluation.to_words(item["stt_text"])
            expected_words = evaluation.to_words(item["expected_text"])
            groups = evaluation.build_groups(stt_words, item["result"].matches)
            regions, _ = evaluation.find_regions(stt_words, expected_words, groups)
            for row, region in zip(file_result.rows, regions):
                is_catch = row.row_type == "stt_error" and row.category == evaluation.PHONETIC and row.fixed
                is_regression = row.row_type == "regression"
                if not is_catch and not is_regression:
                    continue
                overlapping = []
                if region.stt_start < region.stt_end:
                    start_char = stt_words[region.stt_start].start
                    end_char = stt_words[region.stt_end - 1].end
                    overlapping = [
                        match for match in item["result"].matches
                        if match.start < end_char and match.end > start_char
                    ]
                rows.append({
                    "file": name,
                    "corrector": corrector,
                    "outcome": "catch" if is_catch else "regression",
                    "category": row.category,
                    "raw_span": row.stt,
                    "corrected_span": row.corrected,
                    "reference_span": row.expected,
                    "score": ";".join(
                        f"{match.score:.3f}" for match in overlapping if hasattr(match, "score")
                    ),
                    "method": ";".join(match.method for match in overlapping),
                    "score_note": "" if corrector == "mozhi" else "Cached LLM output has no confidence score",
                })
    return rows


def net_gain(edits: list[dict], per_record: list[dict], domain_totals: dict) -> list[dict]:
    rows = []
    for corrector in CORRECTORS:
        selected = [row for row in edits if row["corrector"] == corrector]
        correct_edits = sum(row["outcome"] == "fix" for row in selected)
        wrong_edits = len(selected) - correct_edits
        precision = correct_edits / (correct_edits + wrong_edits) if correct_edits + wrong_edits else math.nan
        counts = {
            key: sum(row[f"{corrector}_{key}"] for row in per_record)
            for key in ("ref_words", "raw_errors", "corrected_errors", "phonetic_errors", "catches", "regressions", "raw_correct_words")
        }
        recall = counts["catches"] / counts["phonetic_errors"] if counts["phonetic_errors"] else math.nan
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else math.nan
        rows.append({
            "corrector": corrector,
            **counts,
            "correct_edits": correct_edits,
            "wrong_edits": wrong_edits,
            "edit_precision": precision,
            "edit_recall_catches_over_phonetic_errors": recall,
            "edit_f1": f1,
            "regressions_per_1000_raw_correct_words": counts["regressions"] * 1000 / counts["raw_correct_words"] if counts["raw_correct_words"] else math.nan,
            "domain_term_occurrences": domain_totals["occurrences"],
            "domain_term_accuracy_raw": domain_totals["raw_accuracy"],
            "domain_term_accuracy_corrected": domain_totals[corrector + "_accuracy"],
            "domain_terms_correct_raw": domain_totals["raw_correct"],
            "domain_terms_corrected": domain_totals[corrector + "_correct"],
        })
    return rows


def fuzzy_match(candidate: str, domain_terms: list[str], threshold: float, weights: tuple[float, float, float],
                guards: dict, score_cache: dict):
    component_key = ("components", candidate)
    matrices = score_cache.get(component_key)
    if matrices is None:
        base = np.empty((len(domain_terms), 3), dtype=np.float64)
        fused = np.empty_like(base)
        use_fused = " " in candidate
        fused_candidate = candidate.replace(" ", "") if use_fused else candidate
        for index, term in enumerate(domain_terms):
            base[index] = component_scores(candidate, term)
            fused[index] = component_scores(fused_candidate, term) if use_fused and " " not in term else base[index]
        matrices = (base, fused)
        score_cache[component_key] = matrices

    mask_key = ("mask", candidate, guards["never_pairs"], guards["morphology"])
    allowed = score_cache.get(mask_key)
    if allowed is None:
        candidate_words = set(candidate.casefold().split())
        allowed = np.ones(len(domain_terms), dtype=bool)
        for index, term in enumerate(domain_terms):
            term_folded = term.casefold()
            blocked = guards["never_pairs"] and any(
                term_folded == blocked_term and blocked_candidate in candidate_words
                for blocked_candidate, blocked_term in pipeline.NEVER_MATCH_PAIRS
            )
            inflected = guards["morphology"] and pipeline.is_ordinary_inflection(candidate, term)
            allowed[index] = not (blocked or inflected)
        score_cache[mask_key] = allowed

    weight_array = np.asarray(weights)
    base_scores = matrices[0] @ weight_array
    fused_scores = matrices[1] @ weight_array
    totals = np.maximum(base_scores, fused_scores)
    totals[~allowed] = -1.0
    best_index = int(np.argmax(totals))
    best_score = float(totals[best_index])
    if best_score > 0 and best_score >= threshold:
        term = domain_terms[best_index]
        components = matrices[1][best_index] if fused_scores[best_index] > base_scores[best_index] else matrices[0][best_index]
        breakdown = {
            "metaphone": float(components[0]),
            "surface": float(components[1]),
            "token_sort": float(components[2]),
            "total": best_score,
        }
        return term, best_score, breakdown
    return None, 0.0, None


def component_scores(candidate: str, term: str) -> tuple[float, float, float]:
    return (
        scorer.metaphone_score(candidate, term),
        scorer.surface_score(candidate, term),
        scorer.token_sort_score(candidate, term),
    )


def variant_correct(text: str, *, terms: list[str] | None = None, threshold: float | None = None,
                    weights: tuple[float, float, float] = (0.40, 0.35, 0.25),
                    selector: str = "exact_first", guards: dict | None = None, score_cache: dict | None = None):
    guards = guards or {"letter_composer": True, "never_pairs": True, "morphology": True, "stopwords": True}
    score_cache = score_cache if score_cache is not None else {}
    domain_terms = get_term_strings() if terms is None else terms
    cutoff = pipeline.DEFAULT_THRESHOLD if threshold is None else threshold
    max_window = max(get_max_term_tokens(), pipeline._max_acronym_map_tokens())
    tokens = tokenize(text)
    normalized = [normalize(token.text) for token in tokens]
    gaps = separators(text, tokens)
    composed = {}
    if guards["letter_composer"]:
        for start in range(len(tokens)):
            for term, consumed in compose_letter_acronym_spans(
                normalized[start : start + MAX_LETTER_WINDOW],
                gaps=gaps[start : start + MAX_LETTER_WINDOW - 1],
            ):
                composed[(start, consumed)] = term

    candidates: list[dict[int, tuple]] = [dict() for _ in tokens]
    for start in range(len(tokens)):
        for width in range(1, min(max_window, len(tokens) - start) + 1):
            candidate = " ".join(normalized[start : start + width])
            acronym = lookup_acronym(candidate)
            if acronym:
                candidates[start][width] = (acronym, "acronym_map", 1.0, {})
                continue
            alias = lookup_phrase_alias(candidate)
            if alias:
                candidates[start][width] = (alias, "phrase_alias", 1.0, {})
                continue
            if (start, width) in composed:
                candidates[start][width] = (composed[(start, width)], "letter_composed", 1.0, {})
                continue
            words = candidate.split()
            if guards["stopwords"] and words and all(word in pipeline.FUZZY_STOPWORDS for word in words):
                continue
            term, score, breakdown = fuzzy_match(candidate, domain_terms, cutoff, weights, guards, score_cache)
            if term:
                candidates[start][width] = (term, "fuzzy", score, breakdown)
    for (start, width), term in composed.items():
        if width > max_window:
            candidates[start][width] = (term, "letter_composed", 1.0, {})

    choice: list[int | None] = [None] * len(tokens)
    if selector == "greedy":
        position = 0
        while position < len(tokens):
            widths = sorted(candidates[position])
            if widths:
                choice[position] = widths[0]
                position += widths[0]
            else:
                position += 1
    else:
        exact_first = selector == "exact_first"
        dp_exact = [0] * (len(tokens) + 1)
        dp_score = [0.0] * (len(tokens) + 1)
        for position in range(len(tokens) - 1, -1, -1):
            best_key = (dp_exact[position + 1], dp_score[position + 1])
            best_width = None
            for width, (_, method, score, _) in candidates[position].items():
                exact = method in ("acronym_map", "phrase_alias", "letter_composed") or score >= 1.0 - 1e-9
                key = (
                    dp_exact[position + width] + (width if exact_first and exact else 0),
                    dp_score[position + width] + score,
                )
                if key > best_key or (key == best_key and (best_width is None or width > best_width)):
                    best_key, best_width = key, width
            dp_exact[position], dp_score[position] = best_key
            choice[position] = best_width

    matches = []
    position = 0
    while position < len(tokens):
        width = choice[position]
        if width is None:
            position += 1
            continue
        replacement, method, score, breakdown = candidates[position][width]
        span = tokens[position : position + width]
        matches.append(pipeline.Match(
            original=text[span[0].start : span[-1].end],
            replacement=replacement,
            start=span[0].start,
            end=span[-1].end,
            method=method,
            score=score,
            score_breakdown=breakdown,
        ))
        position += width
    corrected = text
    for match in sorted(matches, key=lambda match: match.start, reverse=True):
        corrected = corrected[: match.start] + match.replacement + corrected[match.end :]
    return pipeline.CorrectionResult(text, corrected, sorted(matches, key=lambda match: match.start), 0.0)


def config_metrics(config: str, results: list[evaluation.FileResult]) -> dict:
    refs = sum(result.raw.ref_words for result in results)
    raw_errors = sum(result.raw.errors for result in results)
    corrected_errors = sum(result.corrected.errors for result in results)
    rows = [row for result in results for row in result.rows]
    phonetic = [row for row in rows if row.row_type == "stt_error" and row.category == evaluation.PHONETIC]
    catches = sum(row.fixed for row in phonetic)
    regressions = sum(row.row_type == "regression" for row in rows)
    return {
        "configuration": config,
        "raw_wer": raw_errors / refs,
        "corrected_wer": corrected_errors / refs,
        "catches": catches,
        "phonetic_errors": len(phonetic),
        "regressions": regressions,
        "ref_words": refs,
    }


def run_e3(records: list[dict], scored: dict) -> list[dict]:
    variants = []
    default_guards = {"letter_composer": True, "never_pairs": True, "morphology": True, "stopwords": True}
    configs = [
        ("greedy_selector", "greedy", default_guards, None, None),
        ("sum_score_dp_no_exact_first", "sum_score", default_guards, None, None),
        ("no_letter_composer", "exact_first", {**default_guards, "letter_composer": False}, None, None),
        ("no_NEVER_MATCH_PAIRS", "exact_first", {**default_guards, "never_pairs": False}, None, None),
        ("no_morphology_guard", "exact_first", {**default_guards, "morphology": False}, None, None),
        ("no_stopword_list", "exact_first", {**default_guards, "stopwords": False}, None, None),
        ("M_only", "exact_first", default_guards, (1.0, 0.0, 0.0), None),
        ("J_only", "exact_first", default_guards, (0.0, 1.0, 0.0), None),
        ("R_only", "exact_first", default_guards, (0.0, 0.0, 1.0), None),
    ]
    default_results = []
    for record in records:
        default_results.append(scored[record["file"]]["mozhi"]["file_result"])
    variants.append(config_metrics("full_system", default_results))

    mirror = variant_correct(records[0]["stt_text"], guards=default_guards)
    reference = pipeline.correct_text(records[0]["stt_text"])
    if mirror.corrected_text != reference.corrected_text or [
        (m.original, m.replacement, m.method, m.score) for m in mirror.matches
    ] != [
        (m.original, m.replacement, m.method, m.score) for m in reference.matches
    ]:
        raise AssertionError("Standalone candidate/DP mirror does not reproduce app.pipeline")
    all_configs = list(configs)
    for threshold in [round(0.80 + 0.02 * index, 2) for index in range(8)]:
        all_configs.append((f"threshold_{threshold:.2f}", "exact_first", default_guards, None, threshold))
    for m in range(11):
        for j in range(11 - m):
            r = 10 - m - j
            weights = (m / 10, j / 10, r / 10)
            all_configs.append((
                f"weights_M{weights[0]:.1f}_J{weights[1]:.1f}_R{weights[2]:.1f}",
                "exact_first", default_guards, weights, pipeline.DEFAULT_THRESHOLD,
            ))
    results_by_config = {config[0]: [] for config in all_configs}
    for record_number, record in enumerate(records, start=1):
        print(f"E3 recording {record_number}/{len(records)}", flush=True)
        cache = {}
        for name, selector, guards, weights, threshold in all_configs:
            result = variant_correct(
                record["stt_text"], selector=selector, guards=guards,
                weights=weights or (0.40, 0.35, 0.25), threshold=threshold, score_cache=cache,
            )
            results_by_config[name].append(make_result(
                record["file"], record["stt_text"], record["expected_text"],
                corrector=lambda _text, value=result: value,
            ))
    variants.extend(
        config_metrics(name, results_by_config[name])
        for name, *_ in all_configs
    )
    for row in variants:
        row["development_set_sensitivity"] = True
    return variants


def write_blockers() -> tuple[dict, dict]:
    # ponytail: Do not substitute other hardware or fabricate audio; record the unmet prerequisites.
    processor = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        processor = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    hardware = {
        "status": "blocked",
        "required_hardware": "Ryzen 5 5600X desktop",
        "observed_platform": platform.platform(),
        "observed_processor": processor,
        "requested_protocol": "3 warm-ups + 10 timed correct_text() calls; dictionary sizes 25/50/100/200/319 with 5 seeds; synthetic 1000/2000/5000-term dictionaries; transcript lengths 25/50/100/200/400; per-transcript timings for 32 recordings; cProfile top-10 for 122-word transcript",
        "reason": "The current execution host is an Apple M4 Mac, not the specified Ryzen 5 5600X. No timing numbers were generated to avoid presenting hardware-mismatched measurements as compliant.",
    }
    audio_files = sorted(
        path.name for path in ROOT.joinpath("data").rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
    )
    whisper = {
        "status": "blocked",
        "requested_recordings": 32,
        "audio_files_found": len(audio_files),
        "audio_file_names": audio_files,
        "cached_transcripts_found": len(list(TRANSCRIPT_DIR.glob("*.json"))),
        "reason": "The tagged worktree contains expected-text files and cached transcripts but no source audio files, so hotword/initial_prompt re-transcription cannot run. Existing cached transcripts were not modified.",
        "planned_variants": ["base.en with the 319 dictionary terms as hotwords", "base.en with the 319 dictionary terms as initial_prompt"],
    }
    (OUT / "e4_latency_status.json").write_text(json.dumps(hardware, indent=2) + "\n", encoding="utf-8")
    (OUT / "e5_whisper_bias_status.json").write_text(json.dumps(whisper, indent=2) + "\n", encoding="utf-8")
    return hardware, whisper


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    e0 = load_e0()
    (OUT / "e0_setup.json").write_text(json.dumps(e0, indent=2) + "\n", encoding="utf-8")
    e4_status, e5_status = write_blockers()
    records = load_records()
    per_record, scored = score_correctors(records)
    write_csv(OUT / "e1_e2_per_recording.csv", per_record)
    (OUT / "e1_confidence_intervals.json").write_text(
        json.dumps(confidence_intervals(per_record), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    edit_rows = collect_edits(scored)
    domain_rows, domain_totals = domain_accuracy(records, scored)
    write_csv(OUT / "e2_domain_term_accuracy.csv", domain_rows)
    write_csv(OUT / "e2_net_gain_metrics.csv", net_gain(edit_rows, per_record, domain_totals))
    write_csv(OUT / "e2_catches_regressions.csv", spans_csv(scored))
    write_csv(OUT / "e6_mozhi_score_dump.csv", [row for row in edit_rows if row["corrector"] == "mozhi"])

    e3_rows = run_e3(records, scored)
    write_csv(OUT / "e3_ablation_sensitivity.csv", e3_rows)
    input_manifest = {
        "target_commit": e0["target_commit"],
        "recordings": len(records),
        "cached_transcripts_only_for_E0_E1_E2_E3_E6": True,
        "cached_llm_outputs": "reports/comparison_real_audio.csv (ollama_naive_corrected and ollama_dict_corrected)",
        "seed": SEED,
        "domain_dictionary_terms": len(get_term_strings()),
        "e4_status": e4_status["status"],
        "e5_status": e5_status["status"],
        "confidence_interval_resamples": BOOTSTRAPS,
    }
    (OUT / "input_manifest.json").write_text(json.dumps(input_manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(input_manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
