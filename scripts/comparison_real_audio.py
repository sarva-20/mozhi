"""Fair, real-audio comparison: Mozhi vs Ollama (llama3.1:8b), two prompt
variants, scored with evaluate_accuracy.py's own WER / domain-aware
catch-rate / regression machinery on the same 32 independently-collected
volunteer recordings (data/volunteer_audio).

Why this script exists: comparison_benchmark.py's 34-sentence batch
(tests/batch_cases.py) is Mozhi's OWN regression fixture set, authored
against its dictionary - scoring Mozhi's accuracy on it and calling that
"vs Ollama" is circular. This script instead reuses the real-audio
evaluation used to produce reports/accuracy_evaluation_summary.txt, so
every corrector is scored against text nobody involved in building Mozhi
wrote to make Mozhi look good.

Method
------
- 32 pairs of (cached STT transcript, human-written expected text), same
  set evaluate_accuracy.py uses. Only cached transcripts are read - this
  script never runs Whisper.
- Three correctors per file: Mozhi's app.pipeline.correct_text (unchanged),
  and two Ollama prompts (frozen below, never edited after the run starts):
    naive           - the same instruction used in comparison_benchmark.py
    dictionary-aware - the same instruction plus the full 319-term list
                       from data/domain_terms.json
- Ollama is called with temperature 0 and a fixed seed (deterministic
  decoding as far as Ollama's backend supports - see the Caveats section
  of the generated report for what that does and doesn't guarantee), after
  one untimed warm-up call to move the model into memory before any timed
  call.
- Scoring reuses scripts/evaluate_accuracy.py's evaluate_pair() unchanged.
  Mozhi's corrector already returns real per-span matches. An Ollama
  corrector only returns a corrected string, so this script synthesizes
  match spans from a word-level diff between the STT input and the LLM's
  output (see synthetic_matches() below) and feeds evaluate_pair() the
  same Match-shaped objects Mozhi's pipeline would produce - this is what
  "same machinery" means here: identical region-finding, identical
  phonetic/domain-relevance categorization, identical WER math, applied to
  all three correctors alike.
- Latency: one wall-clock call per file per corrector (perf_counter around
  an in-process call for Mozhi, around the HTTP round trip for Ollama),
  over the same 32 full transcripts - not the short batch-case sentences.

Run:
    PYTHONPATH=. python3 scripts/comparison_real_audio.py [--fresh] [--allow-cpu]

Robustness (added after the first attempt, on a thermally throttled laptop, never finished):
- the 32 files are found from the tracked *.expected.txt + data/stt_transcripts/*.json, so no
  audio is needed on the machine that runs this;
- num_ctx / num_predict are explicit, and prompt_eval_count + num_predict <= num_ctx is asserted
  on every call (plus a preflight on the longest dictionary-aware prompt);
- every file is appended to a checkpoint (reports/comparison_real_audio.checkpoint.jsonl) as soon
  as it completes, and a re-run resumes; the checkpoint is refused if prompts/options/model changed;
- calls are retried, failures are reported (never silently skipped) and excluded from ALL three
  correctors so the comparison stays paired; the run exits 2 if any file still failed;
- Mozhi is timed on correct_text() alone, not on evaluate_pair();
- the run aborts if the model is not fully in VRAM (unless --allow-cpu) or if Mozhi does not
  reproduce reports/accuracy_evaluation_summary.txt on this checkout.

Needs Ollama reachable at OLLAMA_HOST with OLLAMA_MODEL pulled (see
comparison_benchmark.py); stops immediately, before touching anything, if
not. Writes reports/comparison_real_audio.txt and .csv.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import requests

from app.dictionary import get_term_strings
from app.pipeline import correct_text
from scripts.comparison_benchmark import (
    OLLAMA_HOST,
    OLLAMA_MODEL,
    ollama_models_available,
)
from scripts.evaluate_accuracy import (
    AUDIO_DIR,
    CATEGORIES,
    EXPECTED_SUFFIX,
    PHONETIC,
    STT_DIR,
    Block,
    FileResult,
    Row,
    align,
    catch_rate,
    catch_stats,
    discover_pairs,
    evaluate_pair,
    to_words,
)

REPO_ROOT = Path(__file__).parent.parent
REPORT_TXT_PATH = REPO_ROOT / "reports" / "comparison_real_audio.txt"
REPORT_CSV_PATH = REPO_ROOT / "reports" / "comparison_real_audio.csv"

SEED = 42
# num_ctx is set EXPLICITLY. Ollama's default context is small (2048/4096 depending on
# version) and an over-long prompt is truncated from the FRONT, i.e. the instruction and
# the start of the dictionary would be dropped without any error. num_predict caps the
# generated tokens so a runaway generation cannot hit the timeout or push the prompt out
# of the context window (prompt + generation must both fit in num_ctx).
NUM_CTX = 8192
NUM_PREDICT = 768
KEEP_ALIVE = "30m"  # keep the model resident; a reload mid-run would contaminate latency
OLLAMA_OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
WARMUP_PROMPT = "Reply with exactly one word: OK."
REQUEST_TIMEOUT_S = 600
MAX_ATTEMPTS = 3
RETRY_BACKOFF_S = 2
MOZHI_TIMING_REPS = 10
GPU_RESIDENT_MIN = 0.99  # fraction of the loaded model that must sit in VRAM
CHECKPOINT_PATH = REPO_ROOT / "reports" / "comparison_real_audio.checkpoint.jsonl"

# What reports/accuracy_evaluation_summary.txt says about Mozhi on these 32 recordings.
# Mozhi is deterministic and hardware-independent, so a fresh checkout must reproduce
# these exactly; if it does not, the repo state (transcripts / dictionary / pipeline)
# differs from the one the headline numbers came from and the comparison is not valid.
REPRO_EXPECTED = {
    "files": 32, "ref_words": 4170, "raw_wer_pct": 24.5, "corrected_wer_pct": 24.7,
    "phon": (5, 35), "regressions": 5, "dictionary_terms": 319,
}

# --- Frozen prompts. Set once at import time; nothing below this point may edit
# these strings after the run starts (per the task: freeze both prompts before
# running). NAIVE_PROMPT_TEMPLATE is imported, not copied, so it is byte-for-byte
# the same template comparison_benchmark.py uses on the 34-sentence batch.
from scripts.comparison_benchmark import OLLAMA_PROMPT_TEMPLATE as NAIVE_PROMPT_TEMPLATE  # noqa: E402

_DOMAIN_TERMS = ", ".join(get_term_strings())
DICT_PROMPT_TEMPLATE = (
    "Correct any technical/domain-specific terminology transcription errors in the "
    "following text using ONLY this list of valid technical terms: " + _DOMAIN_TERMS + ". "
    "If a word or phrase in the text is a mis-transcription of one of these terms, "
    "replace it with the correct term. Do not introduce any other changes. Return "
    "only the corrected text, no explanation: {text}"
)

CORRECTOR_NAMES = ("mozhi", "ollama_naive", "ollama_dict")
CORRECTOR_LABELS = {
    "mozhi": "Mozhi",
    "ollama_naive": f"Ollama {OLLAMA_MODEL} (naive prompt)",
    "ollama_dict": f"Ollama {OLLAMA_MODEL} (dictionary-aware prompt)",
}


# --- synthetic match construction, so an LLM's plain corrected string can be
# scored through evaluate_accuracy.py's own region/regression machinery ------

def synthetic_matches(stt_words: list, corrected_text: str, method: str) -> list:
    """Match-shaped objects (start, end, original, replacement, method; char
    offsets into the STT text) derived from a word-level diff between the STT
    input and an LLM's corrected output, so build_groups()/find_regions() in
    evaluate_accuracy.py can treat an Ollama correction exactly like one of
    Mozhi's real per-span matches. Adjacent non-equal diff blocks are merged
    into one span (rapidfuzz commonly emits a delete+insert pair for a single
    substitution of different word count). A block with no STT-side span (the
    LLM inserted words with no counterpart anywhere in the input) has nothing
    to anchor a Match's char offsets to and is dropped - a documented
    approximation, noted in the report; it only affects the reconstructed
    "corrected" preview for a region, never the whole-file WER, which compares
    full token lists directly."""
    cor_words = to_words(corrected_text)
    blocks = align([w.norm for w in stt_words], [w.norm for w in cor_words])
    merged: list[Block] = []
    for b in blocks:
        if b.tag == "equal":
            continue
        if merged and merged[-1].hyp_end == b.hyp_start and merged[-1].ref_end == b.ref_start:
            prev = merged.pop()
            merged.append(Block("replace", prev.hyp_start, b.hyp_end, prev.ref_start, b.ref_end))
        else:
            merged.append(Block("replace", b.hyp_start, b.hyp_end, b.ref_start, b.ref_end))
    matches = []
    for b in merged:
        if b.hyp_start >= b.hyp_end:
            continue
        original = " ".join(w.text for w in stt_words[b.hyp_start : b.hyp_end])
        replacement = " ".join(w.text for w in cor_words[b.ref_start : b.ref_end])
        matches.append(SimpleNamespace(
            start=stt_words[b.hyp_start].start,
            end=stt_words[b.hyp_end - 1].end,
            original=original,
            replacement=replacement,
            method=method,
        ))
    return matches


def fixed_output_corrector(output_text: str, stt_words: list, method: str):
    """A corrector callable (evaluate_pair's expected shape) that always
    returns a pre-computed LLM output, so the (slow, already-timed) Ollama
    call happens once per file, not once inside evaluate_pair too."""
    matches = synthetic_matches(stt_words, output_text, method)
    return lambda _stt_text: SimpleNamespace(corrected_text=output_text, matches=matches)


# --- per-file record ---------------------------------------------------------

@dataclass
class FileRun:
    name: str
    stt_text: str
    expected_text: str
    stt_word_count: int
    results: dict  # corrector name -> FileResult
    latencies_ms: dict  # corrector name -> float
    mozhi_rep_ms: list = field(default_factory=list)  # all timed repetitions for Mozhi


class ContextOverflow(RuntimeError):
    """A prompt (plus the generation budget) does not fit in num_ctx. Fatal for the whole
    run: the result would be a silently truncated prompt, so nothing is scored."""


class OllamaCallFailed(RuntimeError):
    """A call failed after every retry."""


class CheckpointMismatch(RuntimeError):
    """The checkpoint was produced with different prompts / options / model."""


def ollama_generate(prompt: str, *, options: dict | None = None, timeout: int = REQUEST_TIMEOUT_S,
                    attempts: int = MAX_ATTEMPTS) -> dict:
    """POST /api/generate (non-streaming). Returns the output plus everything needed to
    audit the call: wall-clock ms of the SUCCESSFUL attempt only (failed attempts and their
    timeouts are never counted as latency), Ollama's own token counts and durations, and
    done_reason. Retries timeouts / connection errors / HTTP errors."""
    body = {
        "model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
        "keep_alive": KEEP_ALIVE, "options": dict(options or OLLAMA_OPTIONS),
    }
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            t0 = time.perf_counter()
            response = requests.post(f"{OLLAMA_HOST}/api/generate", json=body, timeout=timeout)
            wall_ms = (time.perf_counter() - t0) * 1000
            response.raise_for_status()
            data = response.json()
            text = data["response"]
        except (requests.RequestException, ValueError, KeyError) as error:
            last_error = error
            print(f"    attempt {attempt}/{attempts} failed: {error}", flush=True)
            if attempt < attempts:
                time.sleep(RETRY_BACKOFF_S * attempt)
            continue

        def ms(key: str) -> float:
            return (data.get(key) or 0) / 1e6

        return {
            "output": text.strip(), "wall_ms": wall_ms, "attempts": attempt,
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "done_reason": data.get("done_reason"),
            "load_ms": ms("load_duration"), "prompt_eval_ms": ms("prompt_eval_duration"),
            "eval_ms": ms("eval_duration"), "total_ms": ms("total_duration"),
        }
    raise OllamaCallFailed(f"no response after {attempts} attempts: {last_error}")


def check_context(record: dict, where: str) -> None:
    """Assert prompt_eval_count + generation budget fits in num_ctx. This is stricter than
    prompt_eval_count < num_ctx on purpose: generated tokens share the window, and a
    truncated prompt is reported as roughly num_ctx tokens, which this also catches.
    Ollama omits prompt_eval_count when the whole prompt is served from its prefix cache;
    that case is bounded by the preflight measurement on the longest prompt."""
    count = record.get("prompt_eval_count")
    if count is None:
        return
    if count + NUM_PREDICT > NUM_CTX:
        raise ContextOverflow(
            f"{where}: prompt_eval_count={count} + num_predict={NUM_PREDICT} exceeds num_ctx={NUM_CTX}"
        )


def preflight_context(file_texts: list) -> dict:
    """Measure the dictionary-aware prompt on the LONGEST transcript before any timed call.
    It runs right after the warm-up, so this prompt is not yet in Ollama's prefix cache and
    prompt_eval_count reflects the full prompt. Later prompts share the same prefix and are
    shorter, so this is the worst case."""
    name, text, _ = max(file_texts, key=lambda t: len(t[1]))
    record = ollama_generate(
        DICT_PROMPT_TEMPLATE.format(text=text), options={**OLLAMA_OPTIONS, "num_predict": 1}
    )
    if record["prompt_eval_count"] is None:
        raise ContextOverflow("preflight: Ollama returned no prompt_eval_count, cannot verify the prompt fits")
    check_context(record, f"preflight ({name})")
    return {"file": name, "prompt_tokens": record["prompt_eval_count"]}


def generate_file(name: str, stt_text: str) -> dict:
    naive = ollama_generate(NAIVE_PROMPT_TEMPLATE.format(text=stt_text))
    check_context(naive, f"{name}/naive")
    dict_aware = ollama_generate(DICT_PROMPT_TEMPLATE.format(text=stt_text))
    check_context(dict_aware, f"{name}/dict")
    return {"name": name, "status": "ok", "naive": naive, "dict": dict_aware}


def time_mozhi(stt_text: str, reps: int | None = None):
    """Mozhi's correction alone (NOT evaluate_pair, which adds alignment/scoring time).
    One untimed warm-up, then `reps` timed calls; samples[0] is the single-call figure
    comparable to the one-call-per-file Ollama protocol."""
    reps = MOZHI_TIMING_REPS if reps is None else reps
    correct_text(stt_text)
    samples, result = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        result = correct_text(stt_text)
        samples.append((time.perf_counter() - t0) * 1000)
    return result, samples


def score_file(name: str, stt_text: str, expected_text: str, record: dict) -> FileRun:
    stt_words = to_words(stt_text)
    mozhi_result, samples = time_mozhi(stt_text)
    mozhi_scored = evaluate_pair(name, stt_text, expected_text, corrector=lambda _t: mozhi_result)
    naive_scored = evaluate_pair(
        name, stt_text, expected_text,
        corrector=fixed_output_corrector(record["naive"]["output"], stt_words, "ollama_naive"),
    )
    dict_scored = evaluate_pair(
        name, stt_text, expected_text,
        corrector=fixed_output_corrector(record["dict"]["output"], stt_words, "ollama_dict"),
    )
    return FileRun(
        name=name, stt_text=stt_text, expected_text=expected_text,
        stt_word_count=len(stt_words),
        results={"mozhi": mozhi_scored, "ollama_naive": naive_scored, "ollama_dict": dict_scored},
        latencies_ms={
            "mozhi": samples[0],
            "ollama_naive": record["naive"]["wall_ms"],
            "ollama_dict": record["dict"]["wall_ms"],
        },
        mozhi_rep_ms=samples,
    )


# --- checkpointing ------------------------------------------------------------

def run_fingerprint(model_digest: str | None) -> str:
    payload = json.dumps(
        [NAIVE_PROMPT_TEMPLATE, DICT_PROMPT_TEMPLATE, OLLAMA_OPTIONS, OLLAMA_MODEL, model_digest],
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path, fingerprint: str) -> dict:
    """name -> latest record. Later lines win, so a successful retry supersedes an earlier
    failure. Refuses a checkpoint written under different prompts/options/model."""
    if not path.exists():
        return {}
    records: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            print(f"WARNING: ignoring unreadable checkpoint line (likely a crash mid-write): {line[:60]!r}")
            continue
        if "fingerprint" in item:
            if item["fingerprint"] != fingerprint:
                raise CheckpointMismatch(
                    f"{path} was written with different prompts/options/model; re-run with --fresh"
                )
            continue
        records[item["name"]] = item
    return records


def append_checkpoint(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8") as f:
        if fresh:
            f.write(json.dumps({"fingerprint": item.pop("_fingerprint")}) + "\n")
        else:
            item.pop("_fingerprint", None)
        f.write(json.dumps(item) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --- aggregation --------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile, same convention as comparison_benchmark.py."""
    s = sorted(values)
    idx = min(len(s) - 1, math.ceil(p * len(s)) - 1)
    return s[idx]


def latency_stats(latencies: list[float]) -> dict:
    return {
        "mean": statistics.mean(latencies),
        "median": statistics.median(latencies),
        "p95": percentile(latencies, 0.95),
        "n": len(latencies),
    }


def aggregate(results: list[FileResult]) -> dict:
    rows: list[Row] = [r for res in results for r in res.rows]
    ref_words = sum(res.raw.ref_words for res in results)
    raw_err = sum(res.raw.errors for res in results)
    cor_err = sum(res.corrected.errors for res in results)
    stats = catch_stats(rows)
    stt_errors = [r for r in rows if r.row_type == "stt_error"]
    regressions = [r for r in rows if r.row_type == "regression"]
    over_editing_words = sum(r.n_expected for r in regressions)
    phon_fixed, phon_total = stats[PHONETIC]
    all_fixed = sum(f for f, _ in stats.values())
    return {
        "ref_words": ref_words,
        "raw_wer": raw_err / ref_words,
        "corrected_wer": cor_err / ref_words,
        "stt_error_count": len(stt_errors),
        "all_fixed": all_fixed,
        "regression_count": len(regressions),
        "over_editing_words": over_editing_words,
        "phon_fixed": phon_fixed,
        "phon_total": phon_total,
        "phon_catch_rate": catch_rate(phon_fixed, phon_total),
        "stats": stats,
    }


# --- report rendering ----------------------------------------------------------

def _pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def render_txt(runs: list[FileRun], aggregates: dict, machine: str) -> str:
    lines = [
        "Mozhi vs Ollama: real-audio comparison",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Machine: {machine} - ALL latency figures below (Mozhi in-process, both Ollama",
        "  variants over local HTTP) were measured on this machine, in this run.",
        f"Ollama: {OLLAMA_HOST}, model={OLLAMA_MODEL}, options={OLLAMA_OPTIONS}",
        "One untimed warm-up call was made before any timed call.",
        f"Files: {len(runs)} (data/volunteer_audio, cached STT transcripts only - no fresh transcription)",
        "",
        "Frozen prompts (verbatim, not edited after the run started):",
        f"  naive:            {NAIVE_PROMPT_TEMPLATE!r}",
        f"  dictionary-aware: instruction + the full 319-term list from data/domain_terms.json,",
        "                    then the same 'return only the corrected text' closing instruction",
        "                    and {text} - see DICT_PROMPT_TEMPLATE in this script for the exact string.",
        "",
        "=" * 78,
        "Per-file",
        "=" * 78,
    ]
    for run in runs:
        lines.append(f"\n=== {run.name} ===")
        lines.append(f"STT words: {run.stt_word_count}")
        lines.append("--- raw STT ---")
        lines.append(run.stt_text)
        lines.append("--- expected (human-written; includes a trailing acronym-tag line for")
        lines.append("    vol* files per data/volunteer_audio's convention - see Caveats) ---")
        lines.append(run.expected_text)
        for corrector in CORRECTOR_NAMES:
            res = run.results[corrector]
            ms = run.latencies_ms[corrector]
            lines.append(f"--- {CORRECTOR_LABELS[corrector]} corrected ({ms:.0f} ms) ---")
            lines.append(res.corrected_text)
        lines.append("scoring (this file only):")
        lines.append(f"  {'corrector':<47} {'corrected WER':>14} {'stt-err regions':>16} {'regressions':>12} {'over-edit words':>16} {'phon catch':>12}")
        for corrector in CORRECTOR_NAMES:
            res = run.results[corrector]
            rows = res.rows
            stt_errors = [r for r in rows if r.row_type == "stt_error"]
            regressions = [r for r in rows if r.row_type == "regression"]
            over_editing = sum(r.n_expected for r in regressions)
            stats = catch_stats(rows)
            pf, pt = stats[PHONETIC]
            lines.append(
                f"  {CORRECTOR_LABELS[corrector]:<47} {_pct(res.corrected.wer):>14} {len(stt_errors):>16} "
                f"{len(regressions):>12} {over_editing:>16} {f'{pf}/{pt}':>12}"
            )

    lines += ["", "=" * 78, f"AGGREGATE ({len(runs)} files, {aggregates['mozhi']['ref_words']} reference words)", "=" * 78]

    avg_stt_words = statistics.mean(r.stt_word_count for r in runs)
    lines += [
        "",
        "Latency - wall-clock, one call per file, same 32 full transcripts for all three",
        f"(avg transcript: {avg_stt_words:.1f} STT words; not the 34-sentence batch used elsewhere)",
        f"  {'corrector':<47} {'mean':>10} {'median':>10} {'p95':>10}",
    ]
    for corrector in CORRECTOR_NAMES:
        lat = [r.latencies_ms[corrector] for r in runs]
        st = latency_stats(lat)
        lines.append(f"  {CORRECTOR_LABELS[corrector]:<47} {st['mean']:>7.1f} ms {st['median']:>7.1f} ms {st['p95']:>7.1f} ms")

    lines += [
        "",
        "Word Error Rate (word-level, case/punctuation-insensitive, same alignment as evaluate_accuracy.py)",
        f"  raw STT WER: {_pct(aggregates['mozhi']['raw_wer'])}  (identical for all three - same STT input, same reference)",
    ]
    for corrector in CORRECTOR_NAMES:
        a = aggregates[corrector]
        lines.append(f"  {CORRECTOR_LABELS[corrector]:<47} corrected WER: {_pct(a['corrected_wer'])}")

    lines += [
        "",
        "Domain-aware catch rate (phonetic_substitution category: Metaphone-close AND the",
        "expected word(s) are/contain one of the 319 dictionary terms - same categorization,",
        "same threshold, same is_domain_relevant() as evaluate_accuracy.py, applied identically",
        "to every corrector's own STT-error regions)",
    ]
    for corrector in CORRECTOR_NAMES:
        a = aggregates[corrector]
        lines.append(
            f"  {CORRECTOR_LABELS[corrector]:<47} {a['phon_fixed']}/{a['phon_total']} = {_pct(a['phon_catch_rate'])}"
            f"   (all-category catch rate: {a['all_fixed']}/{a['stt_error_count']} = {_pct(catch_rate(a['all_fixed'], a['stt_error_count']))})"
        )

    lines += [
        "",
        "Regressions (STT already matched expected; corrector changed it anyway) and",
        "over-editing (total words touched by those regressions)",
        f"  {'corrector':<47} {'regressions':>12} {'over-edit words':>16}",
    ]
    for corrector in CORRECTOR_NAMES:
        a = aggregates[corrector]
        lines.append(f"  {CORRECTOR_LABELS[corrector]:<47} {a['regression_count']:>12} {a['over_editing_words']:>16}")

    lines += [
        "",
        "Caveats",
        "  - Expected text includes a trailing acronym-tag line for every 'vol*' file",
        "    (e.g. 'CRUD DNS SLA HSTS RAID VPN ORM'), a pre-existing convention in",
        "    data/volunteer_audio/*.expected.txt reused as-is from evaluate_accuracy.py's",
        "    own handling (expected.read_text().strip(), unmodified). Nobody spoke that",
        "    line, so it is an unrecoverable OMISSION region for every corrector alike -",
        "    it does not favor or penalize any one of the three.",
        "  - Ollama's per-region scoring (regions, regressions, catch rate) uses match",
        "    spans SYNTHESIZED from a word-level diff between its input and output, not",
        "    real per-span corrections like Mozhi's pipeline produces. Whole-file WER is",
        "    exact either way (direct token-list comparison); only the region/regression",
        "    breakdown is an approximation, and an LLM insertion with no counterpart",
        "    anywhere in the STT input is dropped from that breakdown (see",
        "    synthetic_matches() in this script).",
        "  - temperature=0 and a fixed seed make Ollama's decoding far more repeatable",
        "    than the default sampling used in comparison_benchmark.py, but llama.cpp-style",
        "    backends do not guarantee bit-exact reproducibility across runs, hosts, or",
        "    context-batching conditions - treat this run as highly-repeatable, not proven",
        "    identical on a re-run.",
        "  - This is 32 files, not a large sample. It answers whether Mozhi's non-generative",
        "    approach beats a same-hardware local LLM on real recordings, not a general claim",
        "    about llama3.1:8b or generative correction as a category.",
    ]
    return "\n".join(lines) + "\n"


def write_csv(path: Path, runs: list[FileRun]) -> None:
    fields = [
        "file", "stt_word_count",
        "stt_text", "expected_text",
        "mozhi_corrected", "ollama_naive_corrected", "ollama_dict_corrected",
        "mozhi_latency_ms", "ollama_naive_latency_ms", "ollama_dict_latency_ms",
        "mozhi_corrected_wer", "ollama_naive_corrected_wer", "ollama_dict_corrected_wer",
        "mozhi_stt_error_regions", "ollama_naive_stt_error_regions", "ollama_dict_stt_error_regions",
        "mozhi_regressions", "ollama_naive_regressions", "ollama_dict_regressions",
        "mozhi_over_editing_words", "ollama_naive_over_editing_words", "ollama_dict_over_editing_words",
        "mozhi_phon_fixed", "mozhi_phon_total",
        "ollama_naive_phon_fixed", "ollama_naive_phon_total",
        "ollama_dict_phon_fixed", "ollama_dict_phon_total",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            row = {
                "file": run.name, "stt_word_count": run.stt_word_count,
                "stt_text": run.stt_text, "expected_text": run.expected_text,
            }
            for corrector in CORRECTOR_NAMES:
                res = run.results[corrector]
                rows = res.rows
                stt_errors = [r for r in rows if r.row_type == "stt_error"]
                regressions = [r for r in rows if r.row_type == "regression"]
                over_editing = sum(r.n_expected for r in regressions)
                stats = catch_stats(rows)
                pf, pt = stats[PHONETIC]
                row[f"{corrector}_corrected"] = res.corrected_text
                row[f"{corrector}_latency_ms"] = f"{run.latencies_ms[corrector]:.1f}"
                row[f"{corrector}_corrected_wer"] = f"{res.corrected.wer:.4f}"
                row[f"{corrector}_stt_error_regions"] = len(stt_errors)
                row[f"{corrector}_regressions"] = len(regressions)
                row[f"{corrector}_over_editing_words"] = over_editing
                row[f"{corrector}_phon_fixed"] = pf
                row[f"{corrector}_phon_total"] = pt
            writer.writerow(row)


def _run(cmd: list, timeout: int = 10) -> str:
    try:
        return subprocess.check_output(cmd, text=True, timeout=timeout, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def cpu_name() -> str:
    system, name = platform.system(), ""
    if system == "Darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    name = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    elif system == "Windows":
        name = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"])
    return name or platform.processor() or platform.machine()


def gpu_info() -> str:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    return out.replace("\n", " | ") if out else "none detected (nvidia-smi unavailable)"


def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        return None


def machine_label() -> str:
    ram = ram_gb()
    return (
        f"{platform.system()} {platform.machine()} ({cpu_name()}; GPU: {gpu_info()}"
        + (f"; RAM: {ram} GB" if ram else "") + ")"
    )


def ollama_info() -> dict:
    info = {"version": None, "digest": None}
    try:
        info["version"] = requests.get(f"{OLLAMA_HOST}/api/version", timeout=10).json().get("version")
        for m in requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10).json().get("models", []):
            if OLLAMA_MODEL in (m.get("name"), m.get("model")):
                info["digest"] = m.get("digest")
    except (requests.RequestException, ValueError):
        pass
    return info


def gpu_residency() -> dict | None:
    """From /api/ps (what `ollama ps` shows): how much of the loaded model is in VRAM."""
    try:
        models = requests.get(f"{OLLAMA_HOST}/api/ps", timeout=10).json().get("models", [])
    except (requests.RequestException, ValueError):
        return None
    for m in models:
        if OLLAMA_MODEL in (m.get("name"), m.get("model")):
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            return {"size": size, "size_vram": vram, "fraction": (vram / size) if size else 0.0,
                    "context_length": m.get("context_length")}
    return None


def discover_text_pairs() -> tuple[list, list]:
    """(name, cached STT text, expected text) for every tracked *.expected.txt that has a
    cached transcript. Deliberately does NOT need the audio (it is gitignored and absent on
    a fresh checkout); the audio was only ever an index into the same 32 names."""
    out, warnings = [], []
    for expected in sorted(AUDIO_DIR.glob(f"*{EXPECTED_SUFFIX}")):
        stem = expected.name[: -len(EXPECTED_SUFFIX)]
        cached = STT_DIR / f"{stem}.json"
        if not cached.exists():
            warnings.append(f"no cached STT transcript for {stem}: skipped (this script never transcribes)")
            continue
        out.append((stem, json.loads(cached.read_text(encoding="utf-8"))["transcript"],
                    expected.read_text(encoding="utf-8").strip()))
    return out, warnings


def reproduction_check(file_texts: list) -> list:
    """Mozhi-only scoring pass (seconds, no Ollama). Returns (label, ok, detail) tuples."""
    results = [evaluate_pair(n, stt, exp) for n, stt, exp in file_texts]
    agg = aggregate(results)
    e = REPRO_EXPECTED
    got = {
        "files": len(results), "ref_words": agg["ref_words"],
        "raw_wer_pct": round(agg["raw_wer"] * 100, 1),
        "corrected_wer_pct": round(agg["corrected_wer"] * 100, 1),
        "phon": (agg["phon_fixed"], agg["phon_total"]),
        "regressions": agg["regression_count"], "dictionary_terms": len(get_term_strings()),
    }
    return [(k, got[k] == e[k], f"expected {e[k]}, got {got[k]}") for k in e]


def render_integrity(*, machine, env, residency, preflight, records, runs, failed, resumed, repro) -> str:
    calls = [r[k] for r in records for k in ("naive", "dict")]
    counts = [c["prompt_eval_count"] for c in calls if c.get("prompt_eval_count") is not None]
    capped = [r["name"] for r in records for k in ("naive", "dict") if r[k].get("done_reason") != "stop"]
    reloads = sum(1 for c in calls if c.get("load_ms", 0) > 1000)
    lines = ["", "=" * 78, "RUN INTEGRITY (read this before quoting any number above)", "=" * 78]
    if failed:
        lines.append(f"INCOMPLETE RUN: {len(failed)} file(s) failed after every retry and are EXCLUDED FROM ALL")
        lines.append(f"  THREE correctors' aggregates (so the comparison stays paired): {', '.join(failed)}")
    else:
        lines.append(f"All {len(runs)} files completed for all three correctors; nothing was skipped.")
    lines += [
        f"Machine: {machine}",
        f"OS: {platform.platform()}; Python {platform.python_version()}",
        f"Ollama {env['version']}, model {OLLAMA_MODEL}, digest {env['digest']}",
    ]
    if residency:
        lines.append(
            f"GPU residency (/api/ps): {residency['fraction'] * 100:.0f}% of the model in VRAM "
            f"({residency['size_vram']} of {residency['size']} bytes); context_length reported: {residency['context_length']}"
        )
    else:
        lines.append("GPU residency: /api/ps did not list the model")
    lines += [
        f"Context: num_ctx={NUM_CTX}, num_predict={NUM_PREDICT}. Longest dictionary-aware prompt (preflight, "
        f"{preflight['file']}): {preflight['prompt_tokens']} tokens.",
        f"  Asserted prompt_eval_count + num_predict <= num_ctx on every call. Counts seen on {len(counts)} of "
        f"{len(calls)} calls (min {min(counts) if counts else 'n/a'}, max {max(counts) if counts else 'n/a'}); "
        f"{len(calls) - len(counts)} call(s) reported no count (prefix-cached, bounded by the preflight).",
        f"Output completeness: done_reason=stop on {len(calls) - len(capped)}/{len(calls)} calls"
        + (f"; length-capped (output cut at num_predict): {', '.join(sorted(set(capped)))}" if capped else "."),
        f"Model reloads during the run (load_duration > 1 s): {reloads}"
        + (" - those latencies include a model load" if reloads else ""),
        f"Files restored from a checkpoint (generated in an earlier session on this machine): {resumed}",
        "Mozhi reproduction check (Mozhi is deterministic; must match reports/accuracy_evaluation_summary.txt):",
    ]
    lines += [f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}" for label, ok, detail in repro]
    st1 = latency_stats([r.latencies_ms["mozhi"] for r in runs])
    stm = latency_stats([statistics.median(r.mozhi_rep_ms) for r in runs])
    lines += [
        f"Mozhi timing is correct_text() ALONE (not evaluate_pair), after an untimed warm-up, on CPU in-process, "
        f"measured after all Ollama calls finished so nothing else was loading the machine.",
        f"  single call per file   : mean {st1['mean']:.1f} ms  median {st1['median']:.1f} ms  p95 {st1['p95']:.1f} ms  (the row in the table above)",
        f"  median of {MOZHI_TIMING_REPS} calls/file : mean {stm['mean']:.1f} ms  median {stm['median']:.1f} ms  p95 {stm['p95']:.1f} ms",
        "Hardware asymmetry, stated plainly: Mozhi ran on the CPU; the LLM ran on the GPU, same machine.",
        "",
        "Latency normalised by transcript length (median over files of ms per STT word). Mozhi's cost grows with",
        "transcript length (every window is scored against every dictionary term), so the ~25 ms figure from the",
        "34 short batch sentences does NOT extrapolate to whole 100+ word recordings; quote per-word or per-length",
        "numbers, never that figure next to full-transcript LLM latency.",
    ]
    for corrector in CORRECTOR_NAMES:
        per_word = statistics.median(r.latencies_ms[corrector] / r.stt_word_count for r in runs if r.stt_word_count)
        lines.append(f"  {CORRECTOR_LABELS[corrector]:<47} {per_word:>8.1f} ms/word")
    return "\n".join(lines) + "\n"


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mozhi vs Ollama on the real recordings (cached transcripts).")
    parser.add_argument("--fresh", action="store_true", help="discard the checkpoint and start over")
    parser.add_argument("--allow-cpu", action="store_true", help="do not abort if the model is not fully in VRAM")
    parser.add_argument("--skip-repro-check", action="store_true", help="continue even if Mozhi does not reproduce the reference numbers")
    parser.add_argument("--allow-file-count", action="store_true", help="do not require exactly 32 files")
    args = parser.parse_args(argv)

    try:
        available = ollama_models_available(OLLAMA_HOST)
    except requests.RequestException as error:
        print(f"ERROR: Ollama not reachable at {OLLAMA_HOST}: {error}")
        return 1
    if OLLAMA_MODEL not in available:
        print(f"ERROR: model {OLLAMA_MODEL!r} not found in Ollama. Available: {available}")
        return 1

    file_texts, warnings = discover_text_pairs()
    for w in warnings:
        print(f"WARNING: {w}")
    if not file_texts:
        print("No files with expected text and a cached STT transcript found.")
        return 1
    if len(file_texts) != REPRO_EXPECTED["files"] and not args.allow_file_count:
        print(f"ERROR: found {len(file_texts)} files, expected {REPRO_EXPECTED['files']} (--allow-file-count to override)")
        return 1

    print("Mozhi reproduction check (no Ollama involved):")
    repro = reproduction_check(file_texts)
    for label, ok, detail in repro:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    if not all(ok for _, ok, _ in repro) and not args.skip_repro_check:
        print("ERROR: Mozhi does not reproduce the reference numbers on this checkout; stopping (--skip-repro-check to override).")
        return 1

    env = ollama_info()
    machine = machine_label()
    print(f"Machine: {machine}")
    print(f"Backend: Ollama {env['version']} ({OLLAMA_HOST}, model={OLLAMA_MODEL}, digest={env['digest']})")
    print(f"Options: {OLLAMA_OPTIONS}   Files: {len(file_texts)}")

    fingerprint = run_fingerprint(env["digest"])
    if args.fresh and CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    try:
        checkpoint = load_checkpoint(CHECKPOINT_PATH, fingerprint)
    except CheckpointMismatch as error:
        print(f"ERROR: {error}")
        return 1
    done = {n: r for n, r in checkpoint.items() if r.get("status") == "ok"}
    if done:
        print(f"Resuming: {len(done)} file(s) already generated in {CHECKPOINT_PATH.name}")

    print("Warming up (untimed)...")
    try:
        ollama_generate(WARMUP_PROMPT)
    except OllamaCallFailed as error:
        print(f"ERROR: warm-up call failed: {error}")
        return 1
    residency = gpu_residency()
    if residency is None:
        print("WARNING: /api/ps does not list the model; cannot verify GPU residency")
    else:
        print(f"GPU residency: {residency['fraction'] * 100:.0f}% of the model in VRAM; context_length={residency['context_length']}")
        if residency["fraction"] < GPU_RESIDENT_MIN and not args.allow_cpu:
            print("ERROR: the model is not fully on the GPU, so the LLM latency would not be the GPU figure. "
                  "Check `nvidia-smi` and `ollama ps` (--allow-cpu to override).")
            return 1
        if residency["context_length"] not in (None, NUM_CTX):
            print(f"ERROR: Ollama reports context_length={residency['context_length']}, not num_ctx={NUM_CTX}; the option did not apply.")
            return 1

    try:
        preflight = preflight_context(file_texts)
    except (ContextOverflow, OllamaCallFailed) as error:
        print(f"ERROR: preflight failed: {error}")
        return 1
    print(f"Preflight: longest dictionary-aware prompt = {preflight['prompt_tokens']} tokens (num_ctx {NUM_CTX}, num_predict {NUM_PREDICT})")

    def attempt(name: str, stt_text: str, label: str) -> None:
        print(f"  {label} {name} ...", flush=True)
        try:
            record = generate_file(name, stt_text)
        except OllamaCallFailed as error:
            print(f"    FAILED: {error}")
            record = {"name": name, "status": "failed", "error": str(error)}
        record["_fingerprint"] = fingerprint
        append_checkpoint(CHECKPOINT_PATH, dict(record))
        record.pop("_fingerprint", None)
        checkpoint[name] = record

    try:
        for i, (name, stt_text, _exp) in enumerate(file_texts, start=1):
            if name in done:
                continue
            attempt(name, stt_text, f"[{i}/{len(file_texts)}]")
        for name, stt_text, _exp in file_texts:  # one more pass over anything that failed
            if checkpoint.get(name, {}).get("status") != "ok":
                attempt(name, stt_text, "[retry]")
    except ContextOverflow as error:
        print(f"ERROR: {error}\nStopping: a truncated prompt would invalidate the comparison.")
        return 1

    ok_names = [n for n, _, _ in file_texts if checkpoint.get(n, {}).get("status") == "ok"]
    failed = [n for n, _, _ in file_texts if n not in ok_names]
    if not ok_names:
        print("No files evaluated successfully.")
        return 1

    print("Scoring (and timing Mozhi with nothing else running)...")
    runs = [score_file(n, stt, exp, checkpoint[n]) for n, stt, exp in file_texts if n in ok_names]
    records = [checkpoint[n] for n in ok_names]
    aggregates = {c: aggregate([r.results[c] for r in runs]) for c in CORRECTOR_NAMES}

    report = render_txt(runs, aggregates, machine) + render_integrity(
        machine=machine, env=env, residency=residency, preflight=preflight, records=records,
        runs=runs, failed=failed, resumed=len(done), repro=repro,
    )
    REPORT_TXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_TXT_PATH.write_text(report, encoding="utf-8")
    write_csv(REPORT_CSV_PATH, runs)

    print()
    print(report[report.index("AGGREGATE") - 4:])
    print(f"Wrote {REPORT_TXT_PATH} and {REPORT_CSV_PATH}")
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
