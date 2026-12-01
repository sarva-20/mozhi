# E7 measurements

All measurements and tables below are from the Apple M4. No files under
`app/` were changed. Latency results are relative only: this report contains
no absolute timing values and makes no absolute-time comparison with the
desktop measurements.

## A. Latency scaling

`correct_text()` was measured with 3 warm-ups and 7 timed runs per case; the
reported statistic is the median. Dictionary subsets use three seeds
(`20261130`, `20261131`, `20261132`); each ratio is the median across those
seeds, relative to the 50-term subset from the same seed. Transcript sizes
are prefixes of concatenated cached transcript tokens, relative to 25 words.
Padded dictionaries are labelled **SYNTHETIC** and are relative to the
319-term dictionary.

| Machine | Measurement | Size | Relative median |
|---|---|---:|---:|
| Apple M4 | Dictionary subset | 50 terms | 1.00× |
| Apple M4 | Dictionary subset | 100 terms | 2.01× |
| Apple M4 | Dictionary subset | 200 terms | 4.01× |
| Apple M4 | Dictionary subset | 319 terms | 6.42× |
| Apple M4 | Transcript length | 25 words | 1.00× |
| Apple M4 | Transcript length | 50 words | 2.23× |
| Apple M4 | Transcript length | 100 words | 4.64× |
| Apple M4 | Transcript length | 200 words | 9.73× |
| Apple M4 | Transcript length | 400 words | 19.66× |
| Apple M4 | SYNTHETIC dictionary | 1,000 terms | 3.11× |
| Apple M4 | SYNTHETIC dictionary | 2,000 terms | 6.32× |

Per-seed dictionary ratios and the full transcript and synthetic rows are in
[`latency_dictionary_relative.csv`](latency_dictionary_relative.csv),
[`latency_transcript_relative.csv`](latency_transcript_relative.csv), and
[`latency_synthetic_relative.csv`](latency_synthetic_relative.csv). The
synthetic padding words came from [`google-10000-english.txt`](google-10000-english.txt).

The cProfile run used the 122-word `vol01_crud` transcript. The percentages
are each function's cumulative time as a percentage of the total profiled
time; they are not latency values.

| Machine | Rank | Function | Calls | Cumulative profile share |
|---|---:|---|---:|---:|
| Apple M4 | 1 | `pipeline.py:206(correct_text)` | 1 | 99.9995% |
| Apple M4 | 2 | `pipeline.py:183(_best_fuzzy_match)` | 554 | 99.8083% |
| Apple M4 | 3 | `scorer.py:72(combined_score)` | 176,656 | 61.4641% |
| Apple M4 | 4 | `scorer.py:64(_score_once)` | 248,552 | 59.4419% |
| Apple M4 | 5 | `scorer.py:43(metaphone_score)` | 248,552 | 36.2878% |
| Apple M4 | 6 | `scorer.py:32(_sorted_metaphone_code)` | 497,104 | 28.6366% |
| Apple M4 | 7 | `builtins.any` | 177,104 | 17.5971% |
| Apple M4 | 8 | `morphology.py:118(is_ordinary_inflection)` | 176,657 | 15.3050% |
| Apple M4 | 9 | `pipeline.py:187(<genexpr>)` | 2,120,415 | 13.6019% |
| Apple M4 | 10 | `jellyfish.jaro_winkler_similarity` | 497,104 | 12.9728% |

See [`cprofile_top10_relative.csv`](cprofile_top10_relative.csv) for the
machine-labelled profile output.

## B. Larger Whisper model

All 32 recordings were transcribed with `small.en`, CPU, int8, and beam size 5;
the language argument was omitted. The evaluation uses the frozen 4,170-word
reference. Raw WER improved over the cached control, but applying Mozhi to the
`small.en` output slightly worsened its WER. The correction nevertheless
increased domain-term accuracy.

| Machine | Transcript set | Raw WER | Mozhi WER | Phonetic catches / errors | Catch rate | Evaluator regressions | Domain-term accuracy, raw → corrected |
|---|---|---:|---:|---:|---:|---:|---:|
| Apple M4 | Cached control | 24.53% | 24.68% | 5 / 35 | 14.29% | 5 | 54.01% → 58.03% |
| Apple M4 | `small.en` | 20.34% | 20.70% | 3 / 17 | 17.65% | 11 | 58.39% → 60.95% |

Counts behind the table: cached control had 1,023 raw and 1,029 corrected
errors; `small.en` had 848 raw and 863 corrected errors. Domain accuracy is
over 274 dictionary-term occurrences. The 32 cached transcript files were
left untouched; the new `small.en` transcripts and metrics are in
[`small.en/`](small.en/).

Paired bootstrap results use 10,000 recording-level resamples, seed `20261130`,
and percentile 95% confidence intervals. Changes are candidate WER minus
baseline WER; negative values favor the candidate.

| Machine | Paired comparison | WER change | 95% CI |
|---|---|---:|---:|
| Apple M4 | `small.en` raw vs cached raw | -4.20 pp | [-5.46, -3.00] pp |
| Apple M4 | `small.en` + Mozhi vs cached + Mozhi | -3.98 pp | [-5.21, -2.82] pp |
| Apple M4 | `small.en` + Mozhi vs `small.en` raw | +0.36 pp | [+0.09, +0.62] pp |

The last interval is wholly above zero: on this set, Mozhi's application to
the `small.en` output increased WER, despite its domain-term accuracy gain.
Detailed values are in
[`small.en/aggregate_metrics.json`](small.en/aggregate_metrics.json) and
[`small.en/paired_bootstrap.json`](small.en/paired_bootstrap.json).

`medium.en` was not run. Its weights were not present in the local model
cache, so a download and 32-recording run could not be assured to finish
within the requested 15-minute condition. No medium-model result is implied.

## C. Phonetic feature baselines

The Metaphone feature was replaced by monkeypatching, without editing `app/`.
All other score weights and the threshold were unchanged: phonetic feature
channel 0.40, Jaro-Winkler 0.35, token-sort 0.25, threshold 0.88. The
alternative encoders operate on alphabetic runs; per-word codes are sorted
and compared by Jaro-Winkler. Error, catch, and regression counts use the
frozen evaluator and 4,170-word reference.

| Machine | Phonetic feature | Raw WER | Corrected WER | Catches / phonetic errors | Regressions |
|---|---|---:|---:|---:|---:|
| Apple M4 | Soundex | 24.53% | 24.77% | 7 / 34 | 14 |
| Apple M4 | NYSIIS | 24.53% | 24.96% | 7 / 40 | 15 |
| Apple M4 | Match-rating codex | 24.53% | 24.56% | 7 / 34 | 6 |

Soundex and NYSIIS worsened WER compared with the cached-control corrected WER
(24.68%). Match-rating codex slightly improved on that corrected-control WER
(24.56%), while still increasing WER slightly relative to its own raw input.
Full counts, catch rates, and scoring descriptions are in
[`phonetic_baselines.csv`](phonetic_baselines.csv).

## Completion

Completed: relative latency scaling and cProfile (A), `small.en` transcription
and scoring (B), and all three monkeypatched phonetic baselines (C). The
optional `medium.en` run was skipped for the time-limit reason above.
