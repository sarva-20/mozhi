# E5 — Whisper vocabulary-biasing baseline

## Setup and reproducibility

- **Machine:** Apple M4. No latency measurements or latency numbers are reported.
- **Model/settings:** `base.en`, CPU, `int8`, `beam_size=5`; `language` omitted
  (faster-whisper default). The same settings were used for all 32 recordings
  in each variant.
- **faster-whisper:** version **1.0.3**. Before transcribing, the installed
  `WhisperModel.transcribe` signature was checked and explicitly includes
  `hotwords`; that variant was run.
- **Hotwords:** all 319 dictionary terms joined by single spaces.
- **Initial prompt:** all 319 dictionary terms joined by comma and space.
- **Scoring:** existing tagged-commit evaluator and Mozhi pipeline at
  `4f2ebb8bbf5454ab9261c5955582cecc63c51a62`. The spoken-only reference has
  4,016 words; the frozen expected text has 4,170 words, including 154
  unspoken annotation words.

The control re-transcriptions were exact string matches to the cached
transcripts for **32/32 recordings**. Control-as-hypothesis versus
cached-as-reference WER was **0.00%** (0 errors). Hotwords and initial prompt
changed the control transcript in all 32 recordings by exact string; after the
evaluator's case- and punctuation-insensitive tokenization, all 32 hotwords
outputs and 31/32 initial-prompt outputs differed from control.

Cached transcript files were checksummed before and after the analysis:
all **32/32** SHA-256 values were unchanged. Audio was read from
`/Users/sarvatarshansankar20/Downloads/mozhi/data/volunteer_audio`; no cached
transcripts were overwritten. All transcription files and analysis outputs
are in this `e5/` directory.

## Results: spoken-only reference (4,016 words)

WER values are corpus errors divided by reference words. Domain-term accuracy
counts aligned correct occurrences of dictionary terms, including overlapping
terms. Catch rate is the evaluator's phonetic-region catch rate after running
Mozhi on that transcript set; regressions are frozen-evaluator region-level
regressions. Raw ASR has no correction step, so its catch rate and regression
count are not applicable.

| Transcript set | Raw WER | Raw domain accuracy | WER after Mozhi | Mozhi phonetic catches / errors | Mozhi regressions | Domain accuracy after Mozhi |
|---|---:|---:|---:|---:|---:|---:|
| Control | 22.06% (886/4,016) | 66.82% (141/211) | 22.24% (893/4,016) | 5/35 (14.29%) | 5 | 71.56% (151/211) |
| Hotwords | 24.73% (993/4,016) | 72.04% (152/211) | 25.07% (1,007/4,016) | 0/27 (0.00%) | 6 | 72.99% (154/211) |
| Initial prompt | 23.26% (934/4,016) | 69.19% (146/211) | 23.48% (943/4,016) | 3/26 (11.54%) | 5 | 72.04% (152/211) |

## Results: frozen reference (4,170 words)

This reproduces the historical expected text, including the unspoken
annotation lines; it is shown separately rather than conflated with the
spoken-only result.

| Transcript set | Raw WER | Raw domain accuracy | WER after Mozhi | Mozhi phonetic catches / errors | Mozhi regressions | Domain accuracy after Mozhi |
|---|---:|---:|---:|---:|---:|---:|
| Control | 24.53% (1,023/4,170) | 54.01% (148/274) | 24.68% (1,029/4,170) | 5/35 (14.29%) | 5 | 58.03% (159/274) |
| Hotwords | 27.00% (1,126/4,170) | 57.30% (157/274) | 27.34% (1,140/4,170) | 0/27 (0.00%) | 6 | 58.03% (159/274) |
| Initial prompt | 25.76% (1,074/4,170) | 56.20% (154/274) | 25.97% (1,083/4,170) | 3/25 (12.00%) | 5 | 58.39% (160/274) |

## Paired bootstrap: candidate WER change versus control

10,000 resamples of recordings, paired within each resample, seed
`20261130`; percentile CIs use linear interpolation at `(n-1)*p`. Changes are
**candidate minus control** in percentage points, so positive means the
candidate has higher (worse) WER. “Mozhi output” compares the corrected
candidate transcript to corrected control.

| Reference | Scored output | Hotwords change (95% CI) | Initial-prompt change (95% CI) |
|---|---|---:|---:|
| Spoken-only | Raw ASR | +2.66 pp (+0.11, +6.72) | +1.20 pp (-0.08, +2.54) |
| Spoken-only | Mozhi output | +2.84 pp (+0.39, +6.81) | +1.25 pp (-0.02, +2.59) |
| Frozen | Raw ASR | +2.47 pp (+0.14, +6.03) | +1.22 pp (+0.00, +2.51) |
| Frozen | Mozhi output | +2.66 pp (+0.42, +6.15) | +1.29 pp (+0.07, +2.59) |

The paired bootstrap also includes 95% WER intervals for each individual set in
[`paired_bootstrap.json`](./paired_bootstrap.json).

## Interpretation

Neither biasing method improved overall WER over the control, either before or
after Mozhi. Hotwords increased spoken-only raw domain-term accuracy from
66.82% to 72.04%, but raw WER worsened by 2.66 percentage points; applying
Mozhi afterward yielded 25.07% WER, versus 22.24% for Mozhi on control.
Initial-prompt biasing also worsened WER and produced fewer phonetic catches
than control. These are results on these 32 recordings, not a generalization
claim.

## Artifacts

- `control/`, `hotwords/`, `initial_prompt/`: one transcript JSON per recording
  and variant; output JSONs contain no timing fields.
- [`run_manifest.json`](./run_manifest.json): machine, package version, API
  support, parameters, and dictionary-term hash.
- [`dictionary_terms.json`](./dictionary_terms.json): exact 319 terms supplied
  to the biasing variants.
- [`control_vs_cached.json`](./control_vs_cached.json) and
  [`control_vs_cached_per_recording.csv`](./control_vs_cached_per_recording.csv):
  control identity and WER comparison.
- [`aggregate_metrics.json`](./aggregate_metrics.json): aggregate raw and
  post-Mozhi metrics for both reference schemes.
- [`metrics_per_recording.csv`](./metrics_per_recording.csv): per-recording
  scores.
- [`evaluator_regions.csv`](./evaluator_regions.csv): evaluator regions for
  each variant, reference scheme, and raw/Mozhi output.
- [`paired_bootstrap.json`](./paired_bootstrap.json): WER estimates and paired
  bootstrap intervals.
- [`cached_transcript_integrity.json`](./cached_transcript_integrity.json):
  before/after hashes; `unchanged` is true.
- [`run_e5.py`](./run_e5.py): reproducible runner. It reads the requested
  audio directory and writes results only under `reports/camera_ready/e5/`.

## Commands

```bash
cd /Users/sarvatarshansankar20/Downloads/mozhi-camera-ready
PYTHONPATH=.:/Users/sarvatarshansankar20/Downloads/mozhi/.venv/lib/python3.12/site-packages python3.12 -m py_compile reports/camera_ready/e5/run_e5.py
PYTHONPATH=.:/Users/sarvatarshansankar20/Downloads/mozhi/.venv/lib/python3.12/site-packages python3.12 reports/camera_ready/e5/run_e5.py
```

The runner resumes from already-written E5 variant transcripts if rerun; it
does not write to the tagged worktree's cached-transcript directory.
