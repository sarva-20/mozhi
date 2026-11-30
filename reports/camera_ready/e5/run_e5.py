"""Run E5 Whisper biasing experiments without touching cached transcripts."""

import csv
import hashlib
import inspect
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import faster_whisper
from faster_whisper import WhisperModel

from app import pipeline
from app.dictionary import get_term_strings
from scripts import evaluate_accuracy as evaluation
from scripts.camera_ready_analysis import (
    BOOTSTRAPS,
    SEED,
    aligned_reference_hits,
    load_records,
    spoken_expected,
    term_occurrences,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
AUDIO_DIR = Path("/Users/sarvatarshansankar20/Downloads/mozhi/data/volunteer_audio")
TRANSCRIPT_CACHE = ROOT / "data" / "stt_transcripts"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}
VARIANT_DIRS = {
    "control": OUT / "control",
    "hotwords": OUT / "hotwords",
    "initial_prompt": OUT / "initial_prompt",
}
REFERENCE_SCHEMES = ("spoken_only", "frozen")
CORRECTORS = ("raw", "mozhi")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cache_snapshot() -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(TRANSCRIPT_CACHE.glob("*.json"))
    }


def bootstrap_metrics(rows: list[dict], variants: list[str]) -> dict:
    rng = random.Random(SEED)
    samples = [[rng.randrange(len(rows)) for _ in rows] for _ in range(BOOTSTRAPS)]
    output = {}
    for scheme in REFERENCE_SCHEMES:
        for corrector in CORRECTORS:
            error_key = f"{scheme}_{corrector}_errors"
            for variant in variants:
                values = []
                for indices in samples:
                    ref_words = sum(rows[i][f"control_{scheme}_raw_ref_words"] for i in indices)
                    errors = sum(rows[i][f"{variant}_{error_key}"] for i in indices)
                    values.append(errors / ref_words)
                output[f"{scheme}_{corrector}_{variant}_wer"] = {
                    "estimate": sum(row[f"{variant}_{error_key}"] for row in rows)
                    / sum(row[f"control_{scheme}_raw_ref_words"] for row in rows),
                    "ci95_percentile": [
                        percentile(values, 0.025),
                        percentile(values, 0.975),
                    ],
                }
        for corrector in CORRECTORS:
            error_key = f"{scheme}_{corrector}_errors"
            control_deltas = []
            for variant in variants:
                if variant == "control":
                    continue
                changes = []
                for indices in samples:
                    ref_words = sum(rows[i][f"control_{scheme}_raw_ref_words"] for i in indices)
                    variant_errors = sum(rows[i][f"{variant}_{error_key}"] for i in indices)
                    control_errors = sum(rows[i][f"control_{error_key}"] for i in indices)
                    changes.append((variant_errors - control_errors) / ref_words)
                point = (
                    sum(row[f"{variant}_{error_key}"] - row[f"control_{error_key}"] for row in rows)
                    / sum(row[f"control_{scheme}_raw_ref_words"] for row in rows)
                )
                output[f"{scheme}_{corrector}_{variant}_minus_control_wer"] = {
                    "estimate": point,
                    "ci95_percentile": [
                        percentile(changes, 0.025),
                        percentile(changes, 0.975),
                    ],
                    "paired_by_recording": True,
                }
    return {
        "seed": SEED,
        "resamples": BOOTSTRAPS,
        "resampling_unit": "recording",
        "percentile_method": "nearest order statistic at floor((n-1)*p)",
        "change_definition": "candidate WER minus control WER; negative favors candidate",
        "intervals": output,
    }


def transcribe_set(model, variant: str, files: list[Path], prompt: str, hotwords: str) -> None:
    target_dir = VARIANT_DIRS[variant]
    target_dir.mkdir(parents=True, exist_ok=True)
    for audio_path in files:
        out_path = target_dir / f"{audio_path.stem}.json"
        if out_path.exists():
            saved = load_json(out_path)
            if saved.get("file") != audio_path.stem or saved.get("variant") != variant:
                raise ValueError(f"Unexpected existing E5 output: {out_path}")
            continue
        kwargs = {"beam_size": 5}
        if variant == "hotwords":
            kwargs["hotwords"] = hotwords
        elif variant == "initial_prompt":
            kwargs["initial_prompt"] = prompt
        segments, info = model.transcribe(str(audio_path), **kwargs)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        payload = {
            "file": audio_path.stem,
            "variant": variant,
            "transcript": transcript,
            "detected_language": info.language,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"saved {variant}/{out_path.name}")


def score_variant(variant: str, records: list[dict], transcripts: dict[str, str]) -> tuple[list[dict], list[dict]]:
    per_record = []
    region_rows = []
    for record in records:
        name = record["file"]
        hypothesis = transcripts[name]
        corrected = pipeline.correct_text(hypothesis)
        values = {"raw": SimpleNamespace(corrected_text=hypothesis, matches=[]), "mozhi": corrected}
        row = {"file": name, "variant": variant}
        for scheme in REFERENCE_SCHEMES:
            expected = record["expected_text"] if scheme == "frozen" else spoken_expected(name, record["expected_text"])
            occurrences = term_occurrences(expected)
            for corrector in CORRECTORS:
                result = evaluation.evaluate_pair(
                    name,
                    hypothesis,
                    expected,
                    corrector=lambda _text, value=values[corrector]: value,
                    stt_source="fresh",
                )
                phonetic_errors = [
                    item for item in result.rows
                    if item.row_type == "stt_error" and item.category == evaluation.PHONETIC
                ]
                catches = sum(item.fixed for item in phonetic_errors)
                regressions = sum(item.row_type == "regression" for item in result.rows)
                text = values[corrector].corrected_text
                term_hits = aligned_reference_hits(text, expected, occurrences)
                prefix = f"{scheme}_{corrector}"
                row[f"{prefix}_ref_words"] = result.raw.ref_words
                row[f"{prefix}_raw_errors"] = result.raw.errors
                row[f"{prefix}_errors"] = result.raw.errors if corrector == "raw" else result.corrected.errors
                row[f"{prefix}_corrected_errors"] = result.corrected.errors
                row[f"{prefix}_phonetic_errors"] = len(phonetic_errors)
                row[f"{prefix}_catches"] = catches if corrector == "mozhi" else None
                row[f"{prefix}_regressions"] = regressions if corrector == "mozhi" else None
                row[f"{prefix}_domain_term_occurrences"] = len(occurrences)
                row[f"{prefix}_domain_terms_correct"] = len(term_hits)
                row[f"{prefix}_domain_term_accuracy"] = len(term_hits) / len(occurrences) if occurrences else None
                for item in result.rows:
                    region_rows.append({
                        "variant": variant,
                        "reference_scheme": scheme,
                        "corrector": corrector,
                        "file": name,
                        "region": item.region,
                        "row_type": item.row_type,
                        "expected": item.expected,
                        "raw_span": item.stt,
                        "corrected_span": item.corrected,
                        "outcome": item.outcome,
                        "category": item.category,
                        "phonetic_score": item.phonetic_score,
                        "mozhi_edits": item.mozhi_edits,
                    })
        per_record.append(row)
    return per_record, region_rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10+ is required")
    signature = inspect.signature(WhisperModel.transcribe)
    supports_hotwords = "hotwords" in signature.parameters
    supports_initial_prompt = "initial_prompt" in signature.parameters
    if not supports_initial_prompt:
        raise RuntimeError("Installed faster-whisper lacks initial_prompt support; refusing to run that variant")

    terms = get_term_strings()
    if len(terms) != 319:
        raise ValueError(f"Expected 319 dictionary terms, found {len(terms)}")
    hotwords = " ".join(terms)
    prompt = ", ".join(terms)
    (OUT / "dictionary_terms.json").write_text(json.dumps(terms, indent=2) + "\n", encoding="utf-8")
    records = load_records()
    files = sorted(
        path for path in AUDIO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    by_stem = {path.stem: path for path in files}
    expected_stems = {record["file"] for record in records}
    if set(by_stem) != expected_stems:
        raise ValueError(
            f"Audio inventory mismatch: missing={sorted(expected_stems - set(by_stem))}; "
            f"extra={sorted(set(by_stem) - expected_stems)}"
        )
    ordered_files = [by_stem[record["file"]] for record in records]

    cache = {
        path.stem: load_json(path)["transcript"]
        for path in TRANSCRIPT_CACHE.glob("*.json")
    }
    if not expected_stems.issubset(cache):
        raise ValueError(f"Cached transcript missing for: {sorted(expected_stems - set(cache))}")
    cached_before = cache_snapshot()

    variants = ["control"] + (["hotwords"] if supports_hotwords else []) + ["initial_prompt"]
    status = {
        "machine": "Apple M4",
        "latency_reporting": "omitted by request",
        "faster_whisper_version": getattr(faster_whisper, "__version__", "unknown"),
        "hotwords_supported": supports_hotwords,
        "hotwords_signature": str(signature),
        "model": "base.en",
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 5,
        "language_argument": "omitted (faster-whisper default language=None)",
        "audio_directory_read_only": str(AUDIO_DIR),
        "audio_count": len(ordered_files),
        "dictionary_term_count": len(terms),
        "dictionary_terms_sha256": hashlib.sha256("\n".join(terms).encode("utf-8")).hexdigest(),
        "hotwords_argument": "319 dictionary terms joined by single spaces" if supports_hotwords else "unsupported; run skipped",
        "initial_prompt_argument": "319 dictionary terms joined by comma and space",
        "variants": variants,
        "seed": SEED,
        "bootstrap_resamples": BOOTSTRAPS,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    for variant in variants:
        transcribe_set(model, variant, ordered_files, prompt, hotwords)

    transcript_sets = {
        variant: {
            path.stem: load_json(path)["transcript"]
            for path in VARIANT_DIRS[variant].glob("*.json")
        }
        for variant in variants
    }
    if any(set(values) != expected_stems for values in transcript_sets.values()):
        raise ValueError("A transcription variant did not produce exactly one output per audio file")

    control_vs_cache = []
    cached_as_ref_errors = 0
    cached_as_ref_words = 0
    exact_identical = 0
    normalized_identical = 0
    for name in sorted(expected_stems):
        control = transcript_sets["control"][name]
        cached = cache[name]
        counts = evaluation.error_counts(
            [word.norm for word in evaluation.to_words(control)],
            [word.norm for word in evaluation.to_words(cached)],
        )
        cached_as_ref_errors += counts.errors
        cached_as_ref_words += counts.ref_words
        exact_identical += control == cached
        normalized_identical += (
            [word.norm for word in evaluation.to_words(control)]
            == [word.norm for word in evaluation.to_words(cached)]
        )
        control_vs_cache.append({
            "file": name,
            "exact_string_identical": control == cached,
            "normalized_token_identical": (
                [word.norm for word in evaluation.to_words(control)]
                == [word.norm for word in evaluation.to_words(cached)]
            ),
            "control_vs_cached_errors": counts.errors,
            "cached_reference_words": counts.ref_words,
            "control_vs_cached_wer": counts.wer,
        })
    write_csv(OUT / "control_vs_cached_per_recording.csv", control_vs_cache)
    (OUT / "control_vs_cached.json").write_text(json.dumps({
        "recordings": len(expected_stems),
        "exact_string_identical_count": exact_identical,
        "normalized_token_identical_count": normalized_identical,
        "wer_control_hypothesis_vs_cached_reference": cached_as_ref_errors / cached_as_ref_words,
        "errors": cached_as_ref_errors,
        "cached_reference_words": cached_as_ref_words,
        "normalization": "existing evaluator tokenizer; case- and punctuation-insensitive",
    }, indent=2) + "\n", encoding="utf-8")

    per_variant = {}
    regions = []
    for variant in variants:
        per_variant[variant], region_rows = score_variant(variant, records, transcript_sets[variant])
        regions.extend(region_rows)
    reference_rows = []
    for index, record in enumerate(records):
        merged = {"file": record["file"]}
        for variant in variants:
            merged.update({
                f"{variant}_{key}": value
                for key, value in per_variant[variant][index].items()
                if key not in {"file", "variant"}
            })
        reference_rows.append(merged)
    write_csv(OUT / "metrics_per_recording.csv", reference_rows)
    write_csv(OUT / "evaluator_regions.csv", regions)

    totals = {}
    for scheme in REFERENCE_SCHEMES:
        for variant in variants:
            source = per_variant[variant]
            row = {}
            for corrector in CORRECTORS:
                key = f"{scheme}_{corrector}"
                ref_words = sum(item[f"{key}_ref_words"] for item in source)
                errors = sum(item[f"{key}_errors"] for item in source)
                raw_errors = sum(item[f"{key}_raw_errors"] for item in source)
                phonetic = sum(item[f"{key}_phonetic_errors"] for item in source)
                catches = sum(item[f"{key}_catches"] or 0 for item in source)
                regressions = sum(item[f"{key}_regressions"] or 0 for item in source)
                terms_total = sum(item[f"{key}_domain_term_occurrences"] for item in source)
                terms_correct = sum(item[f"{key}_domain_terms_correct"] for item in source)
                row[corrector] = {
                    "reference_words": ref_words,
                    "raw_errors": raw_errors,
                    "errors": errors,
                    "wer": errors / ref_words,
                    "phonetic_errors": phonetic,
                    "catches": catches,
                    "phonetic_catch_rate": catches / phonetic if phonetic and corrector == "mozhi" else None,
                    "regressions": regressions if corrector == "mozhi" else None,
                    "domain_term_occurrences": terms_total,
                    "domain_terms_correct": terms_correct,
                    "domain_term_accuracy": terms_correct / terms_total if terms_total else None,
                }
            totals[f"{scheme}_{variant}"] = row
    (OUT / "aggregate_metrics.json").write_text(json.dumps(totals, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (OUT / "paired_bootstrap.json").write_text(
        json.dumps(bootstrap_metrics(reference_rows, variants), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    cached_after = cache_snapshot()
    if cached_after != cached_before:
        raise RuntimeError("Cached transcript files changed during the E5 run")
    (OUT / "cached_transcript_integrity.json").write_text(json.dumps({
        "cached_transcripts": len(cached_before),
        "sha256_before": cached_before,
        "sha256_after": cached_after,
        "unchanged": True,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "variants": variants,
        "recordings": len(ordered_files),
        "exact_control_cached_matches": exact_identical,
        "control_vs_cached_wer": cached_as_ref_errors / cached_as_ref_words,
        "outputs": str(OUT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
