# Camera-ready analyses

## Scope and reproducibility

All completed analyses use the detached `paper-final-benchmark` worktree at commit
`4f2ebb8bbf5454ab9261c5955582cecc63c51a62`. No files under `app/` were changed.
E1–E3 and E6 use the 32 checked-in cached transcripts, expected texts, and the
cached per-recording LLM outputs in `reports/comparison_real_audio.csv`. No
Whisper or LLM inference was run. The bootstrap seed is **20261130**.

The WER/region metrics retain the tagged evaluator's 4,170-word reference,
including the trailing acronym annotation lines in the expected-text files.
Domain-term accuracy excludes those unspoken annotation lines. It counts every
dictionary-term occurrence in the spoken reference, including overlapping
dictionary phrases. This distinction matters when comparing domain accuracy
with the historical WER.

## E0 — Setup and input audit

| Item | Finding |
|---|---|
| Revision | `paper-final-benchmark` → `4f2ebb8bbf5454ab9261c5955582cecc63c51a62` |
| Selector history | Earliest reachable `app/pipeline.py` history (`7b091a8`) already uses DP. No pre-DP implementation was available; E3 uses a standalone greedy selector: at each leftmost token, take the first qualifying span in ascending width and advance past it. |
| Whisper model/load call | `WhisperModel(args.model, device="cpu", compute_type="int8")`; CLI default `args.model` is `"base.en"`. |
| Whisper transcription call | `model.transcribe(str(audio_path), beam_size=5)`; no `language` argument is passed (default `None`). All 32 cache JSONs record `detected_language: "en"`, but do not record model name or call arguments. The source defaults are verified; exact prior runtime provenance is not encoded in the cache. |

Text handling (three lines):

1. `tokenize()` preserves source-case tokens and character offsets; `normalize()` lowercases only for matching and strips surrounding apostrophes.
2. Punctuation is excluded from token matching but is not globally deleted from the transcript.
3. Corrections splice canonical dictionary casing into matched spans; untouched source text, including punctuation, remains verbatim.

Details: [`e0_setup.json`](./e0_setup.json).

## E1 — Recording-level confidence intervals

Percentile CIs use 10,000 bootstrap resamples of recordings, with paired
resampling across correctors and linear interpolation at `(n-1)*p`. Delta WER
is raw WER minus corrected WER; positive values mean improvement. Catch-rate
resamples with no phonetic errors are undefined and excluded from its interval.

| Corrector | Raw WER (95% CI) | Corrected WER (95% CI) | Delta WER (95% CI) | Catch rate (95% CI) | Regressions / 1,000 ref words (95% CI) |
|---|---:|---:|---:|---:|---:|
| Mozhi | 24.53% (21.32–27.68) | 24.68% (21.46–27.82) | -0.14 pp (-0.42–0.15) | 14.29% (0.00–32.43) | 1.20 (0.25–2.23) |
| LLM naive | 24.53% (21.32–27.68) | 38.20% (27.63–56.31) | -13.67 pp (-32.02–-3.28) | 23.53% (9.99–39.39) | 2.88 (1.25–4.68) |
| LLM dictionary | 24.53% (21.32–27.68) | 67.84% (50.02–92.56) | -43.31 pp (-68.47–-25.34) | 20.59% (8.00–33.33) | 1.20 (0.25–2.18) |

Paired comparison uses `Mozhi delta WER − comparator delta WER`; positive favors
Mozhi. Tests are exact two-sided sign and signed-rank tests on per-recording
delta-WER differences.

| Pair | Difference (95% paired bootstrap CI) | Sign test (+ / -; p) | Wilcoxon signed-rank p |
|---|---:|---:|---:|
| Mozhi − LLM naive | 13.73 pp (3.12–31.92) | 27 / 5; 0.000113 | 0.0000180 |
| Mozhi − LLM dictionary | 41.77 pp (25.18–68.27) | 31 / 1; 1.54e-8 | 1.40e-9 |

Per-corrector tests against zero delta are also in
[`e1_confidence_intervals.json`](./e1_confidence_intervals.json).
Per-recording counts are in [`e1_e2_per_recording.csv`](./e1_e2_per_recording.csv).

## E2 — Net-gain metrics

“Correct edit” means an edit whose output exactly matches its aligned reference
span. “Wrong edit” includes regressions and neutral/non-exact edits.
Edit precision is correct edits divided by all returned edits; recall is
phonetic catches divided by phonetic errors. Raw-correct words are equal tokens
in the raw/reference alignment and are the denominator for regressions per
1,000 correct words.

| Corrector | Correct / wrong edits | Precision | Recall | F1 | Regressions / 1,000 raw-correct words | Catches / regressions | Domain-term accuracy, raw → corrected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mozhi | 5 / 33 | 13.16% | 14.29% | 13.70% | 1.52 | 5 / 5 | 66.82% → 71.56% |
| LLM naive | 67 / 105 | 38.95% | 23.53% | 29.34% | 3.66 | 8 / 12 | 66.82% → 70.14% |
| LLM dictionary | 41 / 75 | 35.34% | 20.59% | 26.02% | 1.52 | 7 / 5 | 66.82% → 71.56% |

The raw reference contains 211 spoken dictionary-term occurrences; 141 are
correct in the raw transcript. Full term-level results are in
[`e2_domain_term_accuracy.csv`](./e2_domain_term_accuracy.csv). Every catch and
regression is listed in [`e2_catches_regressions.csv`](./e2_catches_regressions.csv)
with raw, corrected, and reference spans. LLM scores are blank because cached
LLM outputs contain no confidence scores; their methods identify the source
corrector. LLM edit spans are synthesized from word diffs, and insert-only
changes without a source anchor are omitted, matching the existing comparison
script's limitation.

## E3 — Ablation and development-set sensitivity

These are **DEVELOPMENT-SET sensitivity results**, not generalization estimates.
All rows use the same 32 cached recordings and 4,170-word reference.

| Configuration | Corrected WER | Phonetic catches / errors | Regressions |
|---|---:|---:|---:|
| Full system | 24.68% | 5 / 35 | 5 |
| Greedy selector | 25.06% | 4 / 37 | 17 |
| Sum-score DP, no exact-first | 24.75% | 5 / 35 | 8 |
| No letter composer | 24.68% | 5 / 35 | 5 |
| No `NEVER_MATCH_PAIRS` | 24.99% | 6 / 37 | 16 |
| No morphology guard | 25.20% | 5 / 35 | 19 |
| No stopword list | 25.85% | 4 / 37 | 37 |
| Metaphone only | 42.28% | 2 / 62 | 318 |
| Jaro-Winkler only | 27.60% | 4 / 52 | 69 |
| Token-sort only | 24.48% | 2 / 34 | 0 |
| Threshold 0.80 | 29.57% | 9 / 52 | 114 |
| Threshold 0.88 (current) | 24.68% | 5 / 35 | 5 |
| Threshold 0.92 / 0.94 | 24.44% | 2 / 34 | 0 |
| Best coarse weight point, M/J/R = 0.0/0.3/0.7 | 24.39% | 3 / 34 | 0 |

The complete 84-row threshold and simplex grid is in
[`e3_ablation_sensitivity.csv`](./e3_ablation_sensitivity.csv). The best grid
point is descriptive only; it was selected and scored on this same
development set.

## E4 — Latency scaling

| Requested measurements | Status | Reason |
|---|---|---|
| Dictionary-size, synthetic-size, transcript-length, 32-recording, and cProfile timings | **Blocked; not run** | The execution host is an Apple M4 Mac, not the required Ryzen 5 5600X desktop. I did not substitute hardware or label Mac timings as compliant. |

Machine/protocol status: [`e4_latency_status.json`](./e4_latency_status.json).

## E5 — Whisper vocabulary-bias baseline

| Variant | Status | Reason |
|---|---|---|
| `base.en` with 319 terms as hotwords | **Blocked; not run** | No source audio files are present in the tagged worktree (0 found); only the 32 cached transcripts are available. |
| `base.en` with 319 terms as `initial_prompt` | **Blocked; not run** | Same missing audio inputs. |

No cached transcript was overwritten. Evaluation of the biased transcripts and
Mozhi-on-biased-transcript scores therefore remains unmeasured.
[`e5_whisper_bias_status.json`](./e5_whisper_bias_status.json) records the input
check.

## E6 — Mozhi edit score dump

| Changed edits | `fuzzy` | `acronym_map` | `phrase_alias` | `letter_composed` | Fix | Regression | Neutral |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 38 | 37 | 0 | 1 | 0 | 5 | 13 | 20 |

The full CSV, including spans, score, method, and outcome for each changed edit,
is [`e6_mozhi_score_dump.csv`](./e6_mozhi_score_dump.csv).

## Reconciliation and spoken-reference-only recalculation

### Why E6 has 13 regressions but the evaluator has 5

E6's edit-level label calls a changed span a regression when the raw span
matches its aligned reference span and Mozhi changes it to a nonmatching span.
The frozen evaluator instead counts a regression only when the maximal
evaluation region was correct in raw STT and becomes wrong after correction.
Thus, an individually harmful edit inside a region that already contained an
STT error is `stt_error` / `changed_wrong` to the evaluator, not a
region-level regression. All 13 edit-level regressions were checked against
their frozen regions; five coincide with evaluator regressions and these eight
do not:

| File | Edit-level raw → corrected (reference) | Frozen evaluator region |
|---|---|---|
| `vol03_mfa` | `back` → `backup` (`back`) | `roll back` → `roll backup` (`rolled back`); `stt_error / changed_wrong` |
| `vol17_cd` | `back` → `backup` (`back`) | `roll back` → `roll backup` (`rolled back`); `stt_error / changed_wrong` |
| `vol17_cd` | `read` → `RAID` (`read`) | `to read` → `to RAID` (`read`); `stt_error / changed_wrong` |
| `vol20_sftp` | `restored` → `restore` (`restored`) | `restored file` → `restore file` (`restored fine`); `stt_error / changed_wrong` |
| `vol21_ids` | `said` → `SSID` (`said`) | `said they would follow` → `SSID they would follow` (`said they'd follow up`); `stt_error / changed_wrong` |
| `vol23_api` | `read` → `RAID` (`read`) | `to read` → `to RAID` (`read`); `stt_error / changed_wrong` |
| `vol27_uefi` | `back` → `backup` (`back`) | `roll back` → `roll backup` (`rolled back`); `stt_error / changed_wrong` |
| `vol30_json` | `Service depends` → `service desk` (`service depends`) | `the server Service depends` → `the server service desk` (`headers our service depends`); `stt_error / changed_wrong` |

The five evaluator regression edits are `vol03_mfa` `read` → `RAID`,
`vol08_https` `catch` → `cache`, `vol19_ddos` `catch` → `cache`,
`vol25_soap` `read` → `RAID`, and `vol28_csv` `catch` → `cache`.
See [`e6_regression_reconciliation.csv`](./e6_regression_reconciliation.csv)
and [`e6_regression_disagreements.csv`](./e6_regression_disagreements.csv)
for the row-level evidence.

### Dictionary-term occurrence gains and losses

The unit here is a reference occurrence of a dictionary term, not an edit or
an evaluator region. A gain means raw wrong → corrected right; a loss means
raw right → corrected wrong. Overlapping terms are counted separately (for
example, `WAN` and `WAN link`, or `subnet` and `subnet mask`).

| Corrector | Gains: raw wrong → corrected right | Losses: raw right → corrected wrong | Net |
|---|---|---|---:|
| Mozhi | `LAN` +1, `RAID` +1, `WAN` +1, `WAN link` +1, `cache` +1, `endpoint` +1, `load balancer` +1, `subnet` +1, `subnet mask` +1, `ticket` +1 | None | +10 |
| LLM naive | `credential stuffing` +1, `credentials` +1, `endpoint` +1, `gateway` +1, `help desk` +1, `load balancer` +1, `phishing` +1, `proxy` +1 | `router` +1 occurrence lost | +7 |
| LLM dictionary | `API` +1, `OS` +1, `WAN` +2, `WAN link` +2, `cache` +1, `credentials` +1, `endpoint` +1, `gateway` +1, `help desk` +2, `load balancer` +1, `phishing` +1, `subnet` +1 | `SQL` +1, `SQL injection` +1, `backup` +1, `router` +2 occurrences lost | +10 |

Mozhi's +10 is not “five catches plus five domain-term regressions.” The
five phonetic catches account for seven gained term occurrences because
overlapping terms are counted: the `test_audio2` catches contribute `LAN`,
`RAID`, `WAN`, and `WAN link`; the `vol15_vm` `subnet mask` catch contributes
both `subnet` and `subnet mask`; and the `vol29_rest` `endpoint` catch
contributes `endpoint`. The other three Mozhi gains are `ticket`, `cache`, and
`load balancer`; they are not phonetic catches in the frozen evaluator. None
of Mozhi's five evaluator-regression spans changes a reference dictionary-term
occurrence, so they contribute no term-accuracy losses. Domain-term accuracy
therefore rises from 141/211 (66.82%) to 151/211 (71.56%) despite Mozhi's
five evaluator regressions. This is a different measurement unit from WER.

Occurrence-level raw/corrected spans and locations are in
[`e2_domain_term_transitions.csv`](./e2_domain_term_transitions.csv); the
per-term grouped counts are in
[`e2_domain_term_transition_summary.csv`](./e2_domain_term_transition_summary.csv).

### Unspoken expected-text annotation lines

The following final lines in volunteer expected-text files are acronym-tag
annotations, not spoken transcript words, and were excluded for this second
calculation. Each line contains seven tokenizer words. The new reference
contains **4,016 words**, down from 4,170 (154 annotation words).

| File | Excluded final line |
|---|---|
| `vol01_crud` | `CRUD DNS SLA HSTS RAID VPN ORM` |
| `vol04_dhcp` | `DHCP SNMP UAT SMTP CI BIOS SIEM` |
| `vol05_sql` | `SQL JWT UEFI SAML SOAP SFTP RAM` |
| `vol06_rbac` | `RBAC LDAP CDN REST ICMP NAS DMZ` |
| `vol07_stp` | `STP PAT XML CSV NAT ARP SOC` |
| `vol09_lan` | `LAN URL OS YAML IMAP SAN IPS` |
| `vol10_uri` | `URI CPU POP3 JSON CD SATA CVE` |
| `vol11_sql` | `SQL HTTP RAID JSON SNMP SLA CPU` |
| `vol12_dns` | `DNS SSH DMZ ORM CI BIOS VPN` |
| `vol13_dhcp` | `DHCP IPS RBAC REST SAML FTP ARP` |
| `vol15_vm` | `VM VLAN IMAP STP NAT POP3 RAM` |
| `vol16_san` | `SAN SOC IOPS XML GPU WAN OS` |
| `vol17_cd` | `CD SSL CDN MFA TLS SSO PAT` |
| `vol18_yaml` | `YAML URI URL HSTS CSV SATA JWT` |
| `vol20_sftp` | `SFTP QA NAS CVE SMTP SIEM SOAP` |
| `vol22_sql` | `SQL ICMP PAT WAN JWT IOPS LDAP` |
| `vol23_api` | `API URI FTP UAT CPU TLS HSTS` |
| `vol25_soap` | `SOAP ARP XML SFTP URL SSH SMTP` |
| `vol26_rbac` | `RBAC VPN SIEM SLA CD OS SAN` |
| `vol27_uefi` | `UEFI HTTP STP SAML RAID YAML NAS` |
| `vol28_csv` | `CSV MFA NAT IMAP CI LAN BIOS` |
| `vol30_json` | `JSON SNMP SDK CDN SSO POP3 VLAN` |

The spoken-only table below reports corpus WER and recording-bootstrap 95%
percentile CIs, plus catch rates and their CIs. Delta is raw minus corrected
WER; positive would indicate improvement. Catch rates are catches divided by
phonetic errors (5/35 for Mozhi, 8/34 for LLM naive, 7/34 for LLM dictionary).
The same paired-by-recording method, 10,000 resamples, and seed `20261130`
were used as in E1.

| Corrector | Errors raw → corrected | Raw WER (95% CI) | Corrected WER (95% CI) | Delta WER (95% CI) | Catch rate (95% CI) |
|---|---:|---:|---:|---:|---:|
| Mozhi | 886 → 893 | 22.06% (18.65–25.41) | 22.24% (18.78–25.55) | -0.17 pp (-0.47–0.13) | 14.29% (0.00–32.26) |
| LLM naive | 886 → 1,479 | 22.06% (18.65–25.41) | 36.83% (25.53–55.97) | -14.77 pp (-34.34–-3.48) | 23.53% (10.00–40.00) |
| LLM dictionary | 886 → 2,786 | 22.06% (18.65–25.41) | 69.37% (50.56–94.79) | -47.31 pp (-73.07–-28.52) | 20.59% (8.00–33.33) |

Per-record metrics are in
[`e1_spoken_only_per_recording.csv`](./e1_spoken_only_per_recording.csv);
the complete bootstrap output is
[`e1_spoken_only_confidence_intervals.json`](./e1_spoken_only_confidence_intervals.json);
the excluded text is also recorded in
[`e1_unspoken_expected_lines.csv`](./e1_unspoken_expected_lines.csv).

### Exact-method audit and original audio location

Across all 32 cached transcripts, there were **no** `acronym_map` or
`letter_composed` matches, changed or unchanged. The audit CSV contains only
its header: [`e6_exact_acronym_match_audit.csv`](./e6_exact_acronym_match_audit.csv).

The original checkout contains all 32 audio files (30 `vol*` recordings plus
`test_audio1` and `test_audio2`) at
`/Users/sarvatarshansankar20/Downloads/mozhi/data/volunteer_audio`.
All 32 expected stems were found, with no extras or missing stems. This is the
original checkout, not the detached camera-ready worktree. The complete file
list is in [`original_audio_inventory.json`](./original_audio_inventory.json).
E5 re-transcription was not part of this reconciliation run; the previously
cached transcripts remain untouched.

## Outputs

- [`e1_confidence_intervals.json`](./e1_confidence_intervals.json)
- [`e1_e2_per_recording.csv`](./e1_e2_per_recording.csv)
- [`e1_spoken_only_confidence_intervals.json`](./e1_spoken_only_confidence_intervals.json)
- [`e1_spoken_only_per_recording.csv`](./e1_spoken_only_per_recording.csv)
- [`e1_unspoken_expected_lines.csv`](./e1_unspoken_expected_lines.csv)
- [`e2_net_gain_metrics.csv`](./e2_net_gain_metrics.csv)
- [`e2_domain_term_accuracy.csv`](./e2_domain_term_accuracy.csv)
- [`e2_domain_term_transitions.csv`](./e2_domain_term_transitions.csv)
- [`e2_domain_term_transition_summary.csv`](./e2_domain_term_transition_summary.csv)
- [`e2_catches_regressions.csv`](./e2_catches_regressions.csv)
- [`e3_ablation_sensitivity.csv`](./e3_ablation_sensitivity.csv)
- [`e6_mozhi_score_dump.csv`](./e6_mozhi_score_dump.csv)
- [`e6_regression_reconciliation.csv`](./e6_regression_reconciliation.csv)
- [`e6_regression_disagreements.csv`](./e6_regression_disagreements.csv)
- [`e6_exact_acronym_match_audit.csv`](./e6_exact_acronym_match_audit.csv)
- [`original_audio_inventory.json`](./original_audio_inventory.json)

## Commands run

The following are the commands to reproduce/verify the analyses; each shell
command was echoed before execution.

```bash
git -C /Users/sarvatarshansankar20/projects/mozhi rev-parse 'paper-final-benchmark^{commit}'
git -C /Users/sarvatarshansankar20/projects/mozhi worktree add --detach /Users/sarvatarshansankar20/Downloads/mozhi-camera-ready paper-final-benchmark
cd /Users/sarvatarshansankar20/Downloads/mozhi-camera-ready
PYTHONPATH=. /Users/sarvatarshansankar20/Downloads/mozhi/.venv/bin/python -m py_compile scripts/camera_ready_analysis.py
PYTHONPATH=. /Users/sarvatarshansankar20/Downloads/mozhi/.venv/bin/python scripts/camera_ready_analysis.py
```

The script writes all result/status artifacts to `reports/camera_ready/` and
reads the cached LLM and STT outputs without network calls.

The reconciliation script was syntax-checked and run with:

```bash
cd /Users/sarvatarshansankar20/Downloads/mozhi-camera-ready
PYTHONPATH=.:/Users/sarvatarshansankar20/Downloads/mozhi/.venv/lib/python3.12/site-packages python3.12 -m py_compile scripts/camera_ready_reconcile.py
PYTHONPATH=.:/Users/sarvatarshansankar20/Downloads/mozhi/.venv/lib/python3.12/site-packages python3.12 scripts/camera_ready_reconcile.py
```

The former venv interpreter path recorded above is no longer executable on
this host; the analysis was run with the available Python 3.12 interpreter
and the existing venv's installed packages. The final validation checked all
34 relative report links, the expected generated CSV row counts, and that
`git diff --exit-code -- app/` is clean.
