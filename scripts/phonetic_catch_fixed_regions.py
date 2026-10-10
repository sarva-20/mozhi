"""
Supplementary analysis: phonetic_substitution catch rate for Mozhi and both
Ollama prompt variants over ONE FIXED set of regions, so all three correctors
share the same denominator.

Why this exists: reports/comparison_real_audio.txt reports 5/35 (Mozhi),
8/34 (naive), 7/34 (dict-aware). Those denominators differ because each
corrector's regions are carved out using ITS OWN edits (find_regions() in
scripts/evaluate_accuracy.py expands a region's boundary around whatever a
corrector actually touched, so a different corrector touching a different
span yields a different partition of the same recording). That's correct for
"what did this corrector individually get right or wrong", but it isn't
apples-to-apples across correctors.

This script builds one reference region set by diffing raw STT against the
expected text ALONE - a corrector-independent partition - and asks, for every
phonetic_substitution region in that fixed set, whether each corrector's own
edits, re-sliced onto that same fixed span, equal the expected words. It does
NOT replace the locked numbers above; it writes its own report only.

Read-only: does not modify app/, scripts/comparison_real_audio.py, or any
locked report. Replays the existing checkpoint (reports/comparison_real_audio
.checkpoint.jsonl) rather than calling Ollama again.

Run: PYTHONPATH=. python scripts/phonetic_catch_fixed_regions.py
"""
import json
import time
from pathlib import Path

from app.pipeline import correct_text
from scripts.comparison_real_audio import CHECKPOINT_PATH, discover_text_pairs, synthetic_matches
from scripts.evaluate_accuracy import Group, build_groups, find_regions, suggest_category, to_words, PHONETIC

REPORT_PATH = Path(__file__).parent.parent / "reports" / "phonetic_catch_fixed_regions.txt"
CORRECTORS = ("mozhi", "ollama_naive", "ollama_dict")


def load_checkpoint_raw(path: Path) -> dict:
    """Direct replay of the checkpoint JSONL, skipping the fingerprint/options
    check in comparison_real_audio.load_checkpoint() - this is read-only reuse
    of already-locked LLM outputs, not a new generation run, so there is no
    live Ollama server to fetch a model digest from."""
    records: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if "fingerprint" in item:
            continue
        records[item["name"]] = item
    return records


def fixed_regions(stt, exp):
    """Corrector-independent region partition: every STT token is its own
    untouched group, so find_regions()'s 'changed' flag is always False and
    the only thing driving region boundaries is the raw STT-vs-expected
    alignment itself."""
    raw_groups = [Group(i, i + 1, (stt[i],), "") for i in range(len(stt))]
    regions, dirty = find_regions(stt, exp, raw_groups)
    return regions


def sliced_words(groups, start, end):
    """Words a corrector's own groups produced for STT tokens [start, end),
    using the same containment test as evaluate_pair(). Returns (words, exact)
    where exact is False if no combination of this corrector's groups exactly
    tiles [start, end) - i.e. this corrector's own edit boundaries don't line
    up with the fixed region, so the slice is approximate."""
    covered = 0
    words = []
    for g in groups:
        if g.start >= start and g.end <= end:
            words.extend(g.out)
            covered += g.end - g.start
    return words, covered == (end - start)


def main() -> int:
    file_texts, _ = discover_text_pairs()
    checkpoint = load_checkpoint_raw(CHECKPOINT_PATH)

    fixed = {c: 0 for c in CORRECTORS}
    total = 0
    boundary_mismatches = {c: 0 for c in CORRECTORS}
    per_file_lines = []

    for name, stt_text, expected_text in file_texts:
        if name not in checkpoint or checkpoint[name].get("status") != "ok":
            continue
        stt = to_words(stt_text)
        exp = to_words(expected_text)

        mozhi_matches = correct_text(stt_text).matches
        naive_matches = synthetic_matches(stt, checkpoint[name]["naive"]["output"], "ollama_naive")
        dict_matches = synthetic_matches(stt, checkpoint[name]["dict"]["output"], "ollama_dict")
        groups_by_corrector = {
            "mozhi": build_groups(stt, mozhi_matches),
            "ollama_naive": build_groups(stt, naive_matches),
            "ollama_dict": build_groups(stt, dict_matches),
        }

        for n, r in enumerate(fixed_regions(stt, exp), start=1):
            stt_w = stt[r.stt_start : r.stt_end]
            exp_w = exp[r.exp_start : r.exp_end]
            stt_n = [w.norm for w in stt_w]
            exp_n = [w.norm for w in exp_w]
            if stt_n == exp_n:
                continue  # not an STT error region at all
            category, _score = suggest_category(stt_n, exp_n)
            if category != PHONETIC:
                continue

            total += 1
            per_region = [name, n, " ".join(w.text for w in exp_w), " ".join(w.text for w in stt_w)]
            for c in CORRECTORS:
                cor_w, exact = sliced_words(groups_by_corrector[c], r.stt_start, r.stt_end)
                cor_n = [w.norm for w in cor_w]
                is_fixed = cor_n == exp_n
                if is_fixed:
                    fixed[c] += 1
                if not exact:
                    boundary_mismatches[c] += 1
                per_region.append(f"{c}:{'fixed' if is_fixed else 'missed'}{'' if exact else '(boundary-mismatch)'}")
            per_file_lines.append("  " + "  |  ".join(str(x) for x in per_region))

    lines = [
        "Phonetic catch rate over a FIXED, corrector-independent region set",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Method: regions are carved from the raw STT-vs-expected alignment ALONE (no",
        "corrector's edits influence the boundaries), then filtered to phonetic_substitution",
        "by the same suggest_category() used everywhere else. Each corrector's own edits are",
        "re-sliced onto that fixed span and compared to the expected words for that span.",
        "This does NOT replace reports/comparison_real_audio.txt's per-corrector-own-regions",
        "numbers (5/35 Mozhi, 8/34 naive, 7/34 dict-aware) - those regions are defined",
        "differently (each corrector's own edit boundaries) and remain as reported.",
        "",
        f"Fixed phonetic_substitution regions found: {total}",
        "",
        "Catch rate (same denominator for all three):",
    ]
    for c in CORRECTORS:
        pct = f"{fixed[c] / total * 100:.1f}%" if total else "n/a"
        note = f"  [{boundary_mismatches[c]} region(s) where this corrector's own edit boundaries didn't exactly tile the fixed span - counted as missed if the sliced words didn't match, not excluded]" if boundary_mismatches[c] else ""
        lines.append(f"  {c:<14} {fixed[c]}/{total} = {pct}{note}")
    lines += ["", "Per-region detail (file | region | expected | stt | mozhi | naive | dict-aware):"]
    lines += per_file_lines
    lines.append("")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
