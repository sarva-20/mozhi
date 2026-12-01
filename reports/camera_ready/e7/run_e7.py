"""Reproduce E7 measurements and model comparisons without changing app/."""

import argparse
import csv
import cProfile
import hashlib
import json
import pstats
import random
import re
import statistics
import sys
import time
from pathlib import Path

import faster_whisper
import jellyfish
from faster_whisper import WhisperModel

from app import pipeline, scorer
from app.dictionary import get_term_strings
from scripts import evaluate_accuracy as evaluation
from scripts.camera_ready_analysis import (
    aligned_reference_hits,
    load_records,
    term_occurrences,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
AUDIO_DIR = Path("/Users/sarvatarshansankar20/Downloads/mozhi/data/volunteer_audio")
TRANSCRIPT_CACHE = ROOT / "data" / "stt_transcripts"
WORD_LIST = OUT / "google-10000-english.txt"
SEED = 20261130
BOOTSTRAPS = 10_000
DICT_SEEDS = (20261130, 20261131, 20261132)
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac"}


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256_files(paths: list[Path]) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    point = (len(ordered) - 1) * probability
    low = int(point)
    high = min(low + 1, len(ordered) - 1)
    remainder = point - low
    return ordered[low] * (1 - remainder) + ordered[high] * remainder


def profile_text(records: list[dict], n_words: int = 122) -> tuple[str, str]:
    for record in records:
        words = evaluation.to_words(record["stt_text"])
        if len(words) >= n_words:
            return " ".join(word.text for word in words[:n_words]), record["file"]
    words = [
        word.text
        for record in records
        for word in evaluation.to_words(record["stt_text"])
    ]
    if len(words) < n_words:
        raise ValueError(f"Cached transcripts contain fewer than {n_words} words")
    return " ".join(words[:n_words]), "concatenated_cached_transcripts"


def cached_length_texts(records: list[dict], lengths: tuple[int, ...]) -> dict[int, str]:
    words = [
        word.text
        for record in records
        for word in evaluation.to_words(record["stt_text"])
    ]
    if len(words) < max(lengths):
        raise ValueError("Cached transcripts do not contain enough words for requested lengths")
    return {length: " ".join(words[:length]) for length in lengths}


def median_runtime(function) -> float:
    for _ in range(3):
        function()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def run_latency() -> None:
    records = load_records()
    terms = get_term_strings()
    if len(terms) != 319:
        raise ValueError(f"Expected 319 dictionary terms, found {len(terms)}")
    workload, workload_source = profile_text(records)
    length_workloads = cached_length_texts(records, (25, 50, 100, 200, 400))
    medians: dict[tuple[int, int], float] = {}
    for seed in DICT_SEEDS:
        rng = random.Random(seed)
        for size in (50, 100, 200, 319):
            chosen = set(rng.sample(terms, size))
            subset = [term for term in terms if term in chosen]
            medians[(seed, size)] = median_runtime(
                lambda subset=subset: pipeline.correct_text(workload, domain_terms=subset)
            )
    base_by_seed = {seed: medians[(seed, 50)] for seed in DICT_SEEDS}
    dictionary_rows = [
        {
            "machine": "Apple M4",
            "terms": size,
            "seed": seed,
            "median_relative_to_50_terms_same_seed": medians[(seed, size)] / base_by_seed[seed],
            "warmups": 3,
            "timed_runs": 7,
        }
        for seed in DICT_SEEDS
        for size in (50, 100, 200, 319)
    ]
    write_csv(OUT / "latency_dictionary_relative.csv", dictionary_rows)

    length_medians = {
        length: median_runtime(
            lambda text=text: pipeline.correct_text(text)
        )
        for length, text in length_workloads.items()
    }
    length_base = length_medians[25]
    length_rows = [
        {
            "machine": "Apple M4",
            "transcript_words": length,
            "median_relative_to_25_words": length_medians[length] / length_base,
            "warmups": 3,
            "timed_runs": 7,
            "source": "prefix of concatenated cached transcript tokens",
        }
        for length in (25, 50, 100, 200, 400)
    ]
    write_csv(OUT / "latency_transcript_relative.csv", length_rows)

    if not WORD_LIST.is_file():
        raise FileNotFoundError(f"Google-10000 list is missing: {WORD_LIST}")
    base_folded = {term.casefold() for term in terms}
    padding = []
    for line in WORD_LIST.read_text(encoding="utf-8").splitlines():
        word = line.strip()
        if word.isalpha() and word.casefold() not in base_folded:
            padding.append(word)
            base_folded.add(word.casefold())
    if len(padding) < 2000 - len(terms):
        raise ValueError("Google-10000 list did not provide enough unique alphabetic padding words")
    full_medians = [medians[(seed, 319)] for seed in DICT_SEEDS]
    synthetic_base = statistics.median(full_medians)
    synthetic_rows = []
    for size in (1000, 2000):
        synthetic = terms + padding[: size - len(terms)]
        median = median_runtime(
            lambda synthetic=synthetic: pipeline.correct_text(workload, domain_terms=synthetic)
        )
        synthetic_rows.append({
            "machine": "Apple M4",
            "label": "SYNTHETIC",
            "terms": size,
            "median_relative_to_319_term_dictionary": median / synthetic_base,
            "warmups": 3,
            "timed_runs": 7,
            "padding_source": "google-10000-english.txt",
        })
    write_csv(OUT / "latency_synthetic_relative.csv", synthetic_rows)

    profiler = cProfile.Profile()
    profiler.enable()
    pipeline.correct_text(workload)
    profiler.disable()
    stats = pstats.Stats(profiler)
    profile_total = stats.total_tt
    top = sorted(stats.stats.items(), key=lambda entry: entry[1][3], reverse=True)[:10]
    profile_rows = []
    for rank, (key, values) in enumerate(top, start=1):
        _primitive_calls, calls, _self_time, cumulative_time, _callers = values
        filename, line_number, function = key
        profile_rows.append({
            "machine": "Apple M4",
            "rank": rank,
            "function": f"{Path(filename).name}:{line_number}({function})",
            "calls": calls,
            "cumulative_time_percent_of_profile": 100 * cumulative_time / profile_total if profile_total else 0,
            "profile_words": 122,
        })
    write_csv(OUT / "cprofile_top10_relative.csv", profile_rows)
    write_json(OUT / "latency_manifest.json", {
        "machine": "Apple M4",
        "reporting": "relative ratios only; no absolute latency values are saved",
        "dictionary_sizes": [50, 100, 200, 319],
        "dictionary_seeds": list(DICT_SEEDS),
        "synthetic_sizes": [1000, 2000],
        "synthetic_padding": "Google-10000 list, alphabetic unique words only; labelled SYNTHETIC",
        "transcript_lengths": [25, 50, 100, 200, 400],
        "transcript_length_source": "prefixes of concatenated cached transcript tokens",
        "warmups": 3,
        "timed_runs": 7,
        "reported_statistic": "median",
        "dictionary_subset_baseline": "50-term median for the same seed",
        "transcript_length_baseline": "25-word median",
        "synthetic_baseline": "median of the three 319-term full-dictionary measurements",
        "cprofile_input_words": 122,
        "cprofile_input_source": workload_source,
        "cprofile_output": "top 10 by cumulative time, expressed as percent of total profile time",
        "google_10000_url": "https://github.com/first20hours/google-10000-english",
        "google_10000_sha256": hashlib.sha256(WORD_LIST.read_bytes()).hexdigest(),
    })
    print("latency measurements complete; relative outputs written")


def phonetic_code_score(candidate: str, term: str, encoder) -> float:
    def codes(text: str) -> str:
        parts = re.findall(r"[A-Za-z]+", text)
        return " ".join(sorted(code for code in (encoder(part) for part in parts) if code))
    left = codes(candidate)
    right = codes(term)
    if not left or not right:
        return 0.0
    return jellyfish.jaro_winkler_similarity(left, right)


def score_phonetic_baseline(records: list[dict], name: str, encoder) -> dict:
    scorer.metaphone_score = lambda candidate, term: phonetic_code_score(candidate, term, encoder)
    totals = {
        "raw_errors": 0,
        "corrected_errors": 0,
        "reference_words": 0,
        "phonetic_errors": 0,
        "catches": 0,
        "regressions": 0,
    }
    for record in records:
        result = pipeline.correct_text(record["stt_text"])
        evaluated = evaluation.evaluate_pair(
            record["file"],
            record["stt_text"],
            record["expected_text"],
            corrector=lambda _text, value=result: value,
            stt_source="cached",
        )
        phonetic = [
            row for row in evaluated.rows
            if row.row_type == "stt_error" and row.category == evaluation.PHONETIC
        ]
        totals["raw_errors"] += evaluated.raw.errors
        totals["corrected_errors"] += evaluated.corrected.errors
        totals["reference_words"] += evaluated.raw.ref_words
        totals["phonetic_errors"] += len(phonetic)
        totals["catches"] += sum(row.fixed for row in phonetic)
        totals["regressions"] += sum(row.row_type == "regression" for row in evaluated.rows)
    return {
        "machine": "Apple M4",
        "baseline": name,
        **totals,
        "raw_wer": totals["raw_errors"] / totals["reference_words"],
        "corrected_wer": totals["corrected_errors"] / totals["reference_words"],
        "catch_rate": totals["catches"] / totals["phonetic_errors"] if totals["phonetic_errors"] else None,
        "scoring_feature": f"sorted per-word {name} codes compared by Jaro-Winkler",
        "metaphone_weight": scorer.WEIGHT_METAPHONE,
        "jaro_winkler_weight": scorer.WEIGHT_JARO_WINKLER,
        "token_sort_weight": scorer.WEIGHT_TOKEN_SORT,
        "threshold": pipeline.DEFAULT_THRESHOLD,
    }


def run_phonetic() -> None:
    records = load_records()
    original = scorer.metaphone_score
    methods = (
        ("Soundex", jellyfish.soundex),
        ("NYSIIS", jellyfish.nysiis),
        ("Match-rating codex", jellyfish.match_rating_codex),
    )
    rows = []
    try:
        for name, encoder in methods:
            rows.append(score_phonetic_baseline(records, name, encoder))
    finally:
        scorer.metaphone_score = original
    write_csv(OUT / "phonetic_baselines.csv", rows)
    write_json(OUT / "phonetic_baselines.json", {
        "machine": "Apple M4",
        "reference": "frozen expected text; 4,170 words",
        "input": "32 checked-in cached transcripts",
        "monkeypatch": "replaced only scorer.metaphone_score; no app/ files changed",
        "methods": rows,
    })
    print("phonetic baselines complete")


def load_transcript_json(directory: Path) -> dict[str, str]:
    transcripts = {}
    for path in directory.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model") == directory.name and "transcript" in payload:
            transcripts[path.stem] = payload["transcript"]
    return transcripts


def evaluate_transcripts(records: list[dict], transcripts: dict[str, str]) -> tuple[list[dict], list[dict]]:
    per_record = []
    regions = []
    for record in records:
        name = record["file"]
        expected = record["expected_text"]
        raw_text = transcripts[name]
        corrected = pipeline.correct_text(raw_text)
        result = evaluation.evaluate_pair(
            name,
            raw_text,
            expected,
            corrector=lambda _text, value=corrected: value,
            stt_source="fresh",
        )
        phonetic = [
            row for row in result.rows
            if row.row_type == "stt_error" and row.category == evaluation.PHONETIC
        ]
        occurrences = term_occurrences(expected)
        raw_terms = aligned_reference_hits(raw_text, expected, occurrences)
        corrected_terms = aligned_reference_hits(corrected.corrected_text, expected, occurrences)
        per_record.append({
            "machine": "Apple M4",
            "file": name,
            "ref_words": result.raw.ref_words,
            "raw_errors": result.raw.errors,
            "corrected_errors": result.corrected.errors,
            "phonetic_errors": len(phonetic),
            "catches": sum(row.fixed for row in phonetic),
            "regressions": sum(row.row_type == "regression" for row in result.rows),
            "domain_term_occurrences": len(occurrences),
            "raw_domain_terms_correct": len(raw_terms),
            "corrected_domain_terms_correct": len(corrected_terms),
        })
        for row in result.rows:
            regions.append({
                "machine": "Apple M4",
                "file": name,
                "region": row.region,
                "row_type": row.row_type,
                "expected": row.expected,
                "raw_span": row.stt,
                "corrected_span": row.corrected,
                "outcome": row.outcome,
                "category": row.category,
                "phonetic_score": row.phonetic_score,
                "mozhi_edits": row.mozhi_edits,
            })
    return per_record, regions


def aggregate_recordings(rows: list[dict]) -> dict:
    totals = {
        field: sum(row[field] for row in rows)
        for field in (
            "ref_words", "raw_errors", "corrected_errors", "phonetic_errors",
            "catches", "regressions", "domain_term_occurrences",
            "raw_domain_terms_correct", "corrected_domain_terms_correct",
        )
    }
    return {
        **totals,
        "raw_wer": totals["raw_errors"] / totals["ref_words"],
        "corrected_wer": totals["corrected_errors"] / totals["ref_words"],
        "phonetic_catch_rate": totals["catches"] / totals["phonetic_errors"] if totals["phonetic_errors"] else None,
        "raw_domain_term_accuracy": (
            totals["raw_domain_terms_correct"] / totals["domain_term_occurrences"]
            if totals["domain_term_occurrences"] else None
        ),
        "corrected_domain_term_accuracy": (
            totals["corrected_domain_terms_correct"] / totals["domain_term_occurrences"]
            if totals["domain_term_occurrences"] else None
        ),
    }


def paired_bootstrap(
    candidate: list[dict],
    variants: dict[str, tuple[str, list[dict], str]],
) -> dict:
    rng = random.Random(SEED)
    draws = [[rng.randrange(len(candidate)) for _ in candidate] for _ in range(BOOTSTRAPS)]
    ref_words = [row["ref_words"] for row in candidate]
    def series(
        errors_key_candidate: str,
        baseline_rows: list[dict],
        errors_key_baseline: str,
    ) -> dict:
        changes = []
        for sample in draws:
            denominator = sum(ref_words[i] for i in sample)
            delta = sum(
                candidate[i][errors_key_candidate] - baseline_rows[i][errors_key_baseline]
                for i in sample
            ) / denominator
            changes.append(delta)
        point = (
            sum(row[errors_key_candidate] - baseline_rows[i][errors_key_baseline] for i, row in enumerate(candidate))
            / sum(ref_words)
        )
        return {
            "estimate": point,
            "ci95_percentile": [percentile(changes, 0.025), percentile(changes, 0.975)],
            "paired_by_recording": True,
        }
    output = {}
    for key, (candidate_key, baseline_rows, baseline_key) in variants.items():
        output[key] = series(candidate_key, baseline_rows, baseline_key)
    return {
        "machine": "Apple M4",
        "seed": SEED,
        "resamples": BOOTSTRAPS,
        "resampling_unit": "recording",
        "percentile_method": "linear interpolation at (n-1)*p",
        "change_definition": "candidate errors minus baseline errors, divided by resampled reference words; negative favors candidate",
        "comparisons": output,
    }


def run_whisper(model_name: str) -> None:
    records = load_records()
    stems = {record["file"] for record in records}
    audio = sorted(
        path for path in AUDIO_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    by_stem = {path.stem: path for path in audio}
    if set(by_stem) != stems:
        raise ValueError(
            f"Audio inventory mismatch: missing={sorted(stems - set(by_stem))}; "
            f"extra={sorted(set(by_stem) - stems)}"
        )
    model_dir = OUT / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    before = sha256_files(list(TRANSCRIPT_CACHE.glob("*.json")))
    for audio_path in audio:
        target = model_dir / f"{audio_path.stem}.json"
        if target.exists():
            saved = json.loads(target.read_text(encoding="utf-8"))
            if saved.get("model") != model_name or saved.get("file") != audio_path.stem:
                raise ValueError(f"Unexpected existing E7 transcription: {target}")
    missing_audio = [
        audio_path for audio_path in audio
        if not (model_dir / f"{audio_path.stem}.json").exists()
    ]
    if missing_audio:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        for audio_path in missing_audio:
            target = model_dir / f"{audio_path.stem}.json"
            segments, info = model.transcribe(str(audio_path), beam_size=5)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            target.write_text(json.dumps({
                "file": audio_path.stem,
                "model": model_name,
                "transcript": text,
                "detected_language": info.language,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"saved {model_name}/{target.name}")

    transcripts = load_transcript_json(model_dir)
    if set(transcripts) != stems:
        raise ValueError(f"{model_name} produced {len(transcripts)} transcripts for {len(stems)} recordings")
    metrics, regions = evaluate_transcripts(records, transcripts)
    cached_metrics, _ = evaluate_transcripts(records, {record["file"]: record["stt_text"] for record in records})
    aggregate = {
        "machine": "Apple M4",
        "model": model_name,
        "device": "CPU",
        "compute_type": "int8",
        "beam_size": 5,
        "reference": "frozen expected text; 4,170 words",
        "metrics": aggregate_recordings(metrics),
        "cached_control": aggregate_recordings(cached_metrics),
    }
    write_csv(model_dir / "metrics_per_recording.csv", metrics)
    write_csv(model_dir / "evaluator_regions.csv", regions)
    write_json(model_dir / "aggregate_metrics.json", aggregate)
    bootstrap = paired_bootstrap(
        metrics,
        {
            "raw_model_vs_cached_raw": ("raw_errors", cached_metrics, "raw_errors"),
            "mozhi_model_vs_mozhi_cached": ("corrected_errors", cached_metrics, "corrected_errors"),
            "mozhi_model_output_vs_raw_model": ("corrected_errors", metrics, "raw_errors"),
        },
    )
    write_json(model_dir / "paired_bootstrap.json", bootstrap)
    after = sha256_files(list(TRANSCRIPT_CACHE.glob("*.json")))
    if before != after:
        raise RuntimeError("Cached transcript files changed during the E7 transcription run")
    write_json(model_dir / "cache_integrity.json", {
        "machine": "Apple M4",
        "cached_transcript_count": len(before),
        "sha256_before": before,
        "sha256_after": after,
        "unchanged": True,
    })
    write_json(model_dir / "run_manifest.json", {
        "machine": "Apple M4",
        "faster_whisper_version": faster_whisper.__version__,
        "model": model_name,
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 5,
        "language_argument": "omitted",
        "audio_directory_read_only": str(AUDIO_DIR),
        "recordings": len(audio),
        "cached_transcripts_modified": False,
    })
    print(f"{model_name} transcriptions and metrics complete")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("latency", "phonetic", "whisper"))
    parser.add_argument("--model", default="small.en", choices=("small.en", "medium.en"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    if args.phase == "latency":
        run_latency()
    elif args.phase == "phonetic":
        run_phonetic()
    else:
        run_whisper(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
