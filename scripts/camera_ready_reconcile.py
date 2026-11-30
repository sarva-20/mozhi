"""Extend camera-ready reports with reconciliation and spoken-only metrics.

Run from the repository root with:
    PYTHONPATH=. python3 scripts/camera_ready_reconcile.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from app import pipeline
from scripts import comparison_real_audio as comparison
from scripts import evaluate_accuracy as evaluation
from scripts.camera_ready_analysis import (
    BOOTSTRAPS,
    CORRECTORS,
    OUT,
    ROOT,
    SEED,
    aligned_reference_hits,
    classify_edit,
    confidence_intervals,
    load_records,
    make_result,
    spoken_expected,
    term_occurrences,
    write_csv,
)

ORIGINAL_AUDIO_DIR = Path("/Users/sarvatarshansankar20/Downloads/mozhi/data/volunteer_audio")


def corrector_results(record: dict, expected: str) -> dict:
    stt_text = record["stt_text"]
    mozhi = pipeline.correct_text(stt_text)
    stt_words = evaluation.to_words(stt_text)
    results = {
        "mozhi": make_result(
            record["file"], stt_text, expected,
            corrector=lambda _text, value=mozhi: value,
        )
    }
    values = {"mozhi": mozhi}
    for corrector, column in (
        ("ollama_naive", "ollama_naive_corrected"),
        ("ollama_dict", "ollama_dict_corrected"),
    ):
        output = record[column]
        matches = comparison.synthetic_matches(stt_words, output, corrector)
        value = SimpleNamespace(corrected_text=output, matches=matches)
        values[corrector] = value
        results[corrector] = make_result(
            record["file"], stt_text, expected,
            corrector=lambda _text, value=value: value,
        )
    return {"results": results, "values": values}


def spoken_only_metrics(records: list[dict]) -> tuple[list[dict], dict, list[dict]]:
    rows = []
    annotation_rows = []
    for record in records:
        expected = record["expected_text"]
        spoken = spoken_expected(record["file"], expected)
        if spoken != expected:
            removed = expected[len(spoken):].strip()
            annotation_rows.append({
                "file": record["file"],
                "unspoken_line": removed,
                "annotation_words": len(evaluation.to_words(removed)),
            })
        else:
            removed = ""
        bundle = corrector_results(record, spoken)
        row = {"file": record["file"]}
        for corrector in CORRECTORS:
            result = bundle["results"][corrector]
            stt_errors = [r for r in result.rows if r.row_type == "stt_error"]
            phonetic = [r for r in stt_errors if r.category == evaluation.PHONETIC]
            metrics = {
                "ref_words": result.raw.ref_words,
                "raw_errors": result.raw.errors,
                "corrected_errors": result.corrected.errors,
                "phonetic_errors": len(phonetic),
                "catches": sum(r.fixed for r in phonetic),
                "regressions": sum(r.row_type == "regression" for r in result.rows),
            }
            for key, value in metrics.items():
                row[f"{corrector}_{key}"] = value
        row["unspoken_annotation_line"] = removed
        rows.append(row)
    write_csv(OUT / "e1_spoken_only_per_recording.csv", rows)
    intervals = confidence_intervals(rows)
    intervals["reference_word_count"] = sum(row["mozhi_ref_words"] for row in rows)
    intervals["excluded_annotation_line_count"] = len(annotation_rows)
    intervals["excluded_annotation_word_count"] = sum(row["annotation_words"] for row in annotation_rows)
    (OUT / "e1_spoken_only_confidence_intervals.json").write_text(
        json.dumps(intervals, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_csv(
        OUT / "e1_unspoken_expected_lines.csv",
        annotation_rows,
        fields=["file", "unspoken_line", "annotation_words"],
    )
    return rows, intervals, annotation_rows


def reference_hypothesis_span(hypothesis: str, expected: str, ref_start: int, ref_end: int) -> str:
    hyp_words = evaluation.to_words(hypothesis)
    ref_words = evaluation.to_words(expected)
    hyp_indices = set()
    for block in evaluation.align(
        [word.norm for word in hyp_words],
        [word.norm for word in ref_words],
    ):
        start = max(ref_start, block.ref_start)
        end = min(ref_end, block.ref_end)
        if start >= end:
            continue
        if block.tag == "equal":
            hyp_indices.update(block.hyp_start + offset for offset in range(start - block.ref_start, end - block.ref_start))
        else:
            hyp_indices.update(range(block.hyp_start, block.hyp_end))
    if not hyp_indices:
        return ""
    lo, hi = min(hyp_indices), max(hyp_indices) + 1
    return " ".join(word.text for word in hyp_words[lo:hi])


def domain_term_transitions(records: list[dict]) -> tuple[list[dict], list[dict]]:
    detail_rows = []
    counts = defaultdict(Counter)
    for record in records:
        name, stt_text = record["file"], record["stt_text"]
        expected = spoken_expected(name, record["expected_text"])
        occurrences = term_occurrences(expected)
        raw_hits = aligned_reference_hits(stt_text, expected, occurrences)
        bundle = corrector_results(record, expected)
        corrected_hits = {
            corrector: aligned_reference_hits(bundle["values"][corrector].corrected_text, expected, occurrences)
            for corrector in CORRECTORS
        }
        expected_words = evaluation.to_words(expected)
        for occurrence_index, (term, start, end) in enumerate(occurrences):
            reference = " ".join(word.text for word in expected_words[start:end])
            raw_right = occurrence_index in raw_hits
            raw_span = reference_hypothesis_span(stt_text, expected, start, end)
            for corrector in CORRECTORS:
                corrected_right = occurrence_index in corrected_hits[corrector]
                if raw_right == corrected_right:
                    continue
                transition = "raw_wrong_to_corrected_right" if corrected_right else "raw_right_to_corrected_wrong"
                output_text = bundle["values"][corrector].corrected_text
                detail_rows.append({
                    "corrector": corrector,
                    "transition": transition,
                    "file": name,
                    "term": term,
                    "occurrence_index_in_file": occurrence_index + 1,
                    "reference_span": reference,
                    "raw_span": raw_span,
                    "corrected_span": reference_hypothesis_span(output_text, expected, start, end),
                    "reference_token_start": start,
                    "reference_token_end": end,
                })
                counts[(corrector, term)][transition] += 1
    summary_rows = []
    for (corrector, term), value in sorted(counts.items()):
        summary_rows.append({
            "corrector": corrector,
            "term": term,
            "raw_wrong_to_corrected_right": value["raw_wrong_to_corrected_right"],
            "raw_right_to_corrected_wrong": value["raw_right_to_corrected_wrong"],
            "net_occurrence_change": value["raw_wrong_to_corrected_right"] - value["raw_right_to_corrected_wrong"],
        })
    write_csv(OUT / "e2_domain_term_transitions.csv", detail_rows)
    write_csv(
        OUT / "e2_domain_term_transition_summary.csv",
        summary_rows,
        fields=[
            "corrector", "term", "raw_wrong_to_corrected_right",
            "raw_right_to_corrected_wrong", "net_occurrence_change",
        ],
    )
    return detail_rows, summary_rows


def e6_regression_reconciliation(records: list[dict]) -> tuple[list[dict], list[dict]]:
    rows = []
    for record in records:
        stt_text = record["stt_text"]
        expected = record["expected_text"]
        result = pipeline.correct_text(stt_text)
        frozen = evaluation.evaluate_pair(
            record["file"], stt_text, expected,
            corrector=lambda _text, value=result: value,
            stt_source="cached",
        )
        stt_words = evaluation.to_words(stt_text)
        groups = evaluation.build_groups(stt_words, result.matches)
        regions, _ = evaluation.find_regions(stt_words, evaluation.to_words(expected), groups)
        for match_index, match in enumerate(result.matches, start=1):
            if match.original == match.replacement:
                continue
            local = classify_edit(match, stt_text, expected)
            if local["outcome"] != "regression":
                continue
            frozen_row = None
            for row, region in zip(frozen.rows, regions):
                if region.stt_start >= region.stt_end:
                    continue
                region_start = stt_words[region.stt_start].start
                region_end = stt_words[region.stt_end - 1].end
                if match.start < region_end and match.end > region_start:
                    frozen_row = row
                    break
            if frozen_row is None:
                raise AssertionError(f"No frozen evaluator region for {record['file']} {match.original!r}")
            rows.append({
                "file": record["file"],
                "match_index": match_index,
                "raw_span": local["raw_span"],
                "corrected_span": local["corrected_span"],
                "reference_span": local["reference_span"],
                "score": match.score,
                "method": match.method,
                "e6_edit_level_outcome": local["outcome"],
                "frozen_region_type": frozen_row.row_type,
                "frozen_region_outcome": frozen_row.outcome,
                "frozen_region_raw_span": frozen_row.stt,
                "frozen_region_corrected_span": frozen_row.corrected,
                "frozen_region_reference_span": frozen_row.expected,
                "differs_from_frozen_regression_count": frozen_row.row_type != "regression",
            })
    disagreements = [row for row in rows if row["differs_from_frozen_regression_count"]]
    if len(rows) != 13 or len(disagreements) != 8:
        raise AssertionError(f"Expected 13 local regressions and 8 differing classifications, found {len(rows)} and {len(disagreements)}")
    write_csv(OUT / "e6_regression_reconciliation.csv", rows)
    write_csv(OUT / "e6_regression_disagreements.csv", disagreements)
    return rows, disagreements


def exact_acronym_audit(records: list[dict]) -> list[dict]:
    rows = []
    methods = {"acronym_map", "letter_composed"}
    for record in records:
        result = pipeline.correct_text(record["stt_text"])
        for index, match in enumerate(result.matches, start=1):
            if match.method not in methods:
                continue
            rows.append({
                "file": record["file"],
                "match_index": index,
                "method": match.method,
                "original": match.original,
                "replacement": match.replacement,
                "score": match.score,
                "changed": match.original != match.replacement,
            })
    write_csv(
        OUT / "e6_exact_acronym_match_audit.csv",
        rows,
        fields=["file", "match_index", "method", "original", "replacement", "score", "changed"],
    )
    return rows


def original_audio_inventory(records: list[dict]) -> dict:
    expected_names = {record["file"] for record in records}
    audio = sorted(
        path for path in ORIGINAL_AUDIO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in evaluation.AUDIO_EXTENSIONS
    )
    found_by_stem = {path.stem: path for path in audio}
    missing = sorted(expected_names - set(found_by_stem))
    extra = sorted(set(found_by_stem) - expected_names)
    inventory = {
        "original_checkout": "/Users/sarvatarshansankar20/Downloads/mozhi",
        "audio_directory": str(ORIGINAL_AUDIO_DIR),
        "recording_count_found": len(audio),
        "unique_requested_stems_found": len(expected_names & set(found_by_stem)),
        "missing_stems": missing,
        "extra_audio_stems": extra,
        "audio_paths": [str(path) for path in audio],
        "tagged_worktree_audio_directory": str(ROOT / "data" / "volunteer_audio"),
        "note": "Search was against the original checkout, not the detached camera-ready worktree.",
    }
    (OUT / "original_audio_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    status_path = OUT / "e5_whisper_bias_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["original_checkout_audio_directory"] = str(ORIGINAL_AUDIO_DIR)
    status["original_checkout_audio_count"] = len(audio)
    status["original_checkout_missing_requested_stems"] = missing
    status["e5_rerun_performed"] = False
    status["e5_rerun_note"] = "Source recordings were found in the original checkout; this reconciliation request only asked to locate them, so the prior E5 transcription outputs remain unrun."
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return inventory


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    records = load_records()
    spoken_rows, intervals, annotations = spoken_only_metrics(records)
    _, transition_summary = domain_term_transitions(records)
    e6_rows, e6_differences = e6_regression_reconciliation(records)
    exact_matches = exact_acronym_audit(records)
    audio = original_audio_inventory(records)
    result = {
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
        "spoken_only_reference_words": intervals["reference_word_count"],
        "unspoken_annotation_lines": len(annotations),
        "e6_local_regressions": len(e6_rows),
        "frozen_evaluator_regressions": len(e6_rows) - len(e6_differences),
        "classification_disagreements": len(e6_differences),
        "acronym_map_or_letter_composed_matches": len(exact_matches),
        "original_checkout_audio_files": audio["recording_count_found"],
        "requested_audio_stems_missing": audio["missing_stems"],
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
