"""Tests for scripts/comparison_real_audio.py's HARNESS (not for any model's accuracy).

A fake Ollama HTTP server stands in for the real one, so every guard the desktop run relies on
is exercised before any GPU time is spent: retries, the context-window assertion, the preflight,
checkpoint/resume, the GPU-residency abort, paired exclusion of failed files, and the fact that
the 32 files are found without any audio. The "LLM" here is an identity function (returns the
STT text unchanged), so these tests say nothing about llama3.1:8b - only that the plumbing is
sound.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import scripts.comparison_real_audio as cra

MODEL = cra.OLLAMA_MODEL


class FakeOllama:
    def __init__(self):
        self.generate_calls = []
        self.fail_next = 0
        self.fail_if = None  # callable(prompt) -> bool: answer that prompt with HTTP 500
        self.prompt_eval_count = 1500  # None omits the field, like a prefix-cache hit
        self.done_reason = "stop"
        self.vram_fraction = 1.0
        self.context_length = 8192
        self.load_duration_ns = 0

    def respond(self, prompt):
        # both prompt templates end "...no explanation: {text}" -> identity "LLM"
        return prompt.split("no explanation: ", 1)[1] if "no explanation: " in prompt else "OK"


@pytest.fixture
def subset(monkeypatch):
    """Three shortest transcripts + vol07_stp (the file that timed out on the laptop): Mozhi's cost
    grows with transcript length, so scoring all 32 in every end-to-end test would take minutes."""
    real = cra.discover_text_pairs
    pairs, _ = real()
    chosen = sorted(pairs, key=lambda t: len(t[1]))[:3]
    chosen += [t for t in pairs if t[0] == "vol07_stp" and t not in chosen]
    monkeypatch.setattr(cra, "discover_text_pairs", lambda: (chosen, []))
    return chosen


ARGS = ["--allow-file-count", "--skip-repro-check"]  # the subset cannot reproduce the 32-file numbers


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = FakeOllama()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/tags":
                self._send(200, {"models": [{"name": MODEL, "digest": "sha256:testdigest"}]})
            elif self.path == "/api/version":
                self._send(200, {"version": "0.0-test"})
            elif self.path == "/api/ps":
                size = 1000
                self._send(200, {"models": [{
                    "name": MODEL, "size": size, "size_vram": int(size * state.vram_fraction),
                    "context_length": state.context_length,
                }]})
            else:
                self._send(404, {})

        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            state.generate_calls.append(body)
            prompt = body["prompt"]
            if state.fail_next > 0:
                state.fail_next -= 1
                return self._send(500, {"error": "boom"})
            if state.fail_if and state.fail_if(prompt):
                return self._send(500, {"error": "boom"})
            payload = {"response": state.respond(prompt), "done_reason": state.done_reason,
                       "eval_count": 5, "load_duration": state.load_duration_ns,
                       "prompt_eval_duration": 1_000_000, "eval_duration": 2_000_000,
                       "total_duration": 3_000_000}
            if state.prompt_eval_count is not None:
                payload["prompt_eval_count"] = state.prompt_eval_count
            self._send(200, payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(cra, "OLLAMA_HOST", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setattr(cra, "RETRY_BACKOFF_S", 0)
    monkeypatch.setattr(cra, "MOZHI_TIMING_REPS", 1)
    monkeypatch.setattr(cra, "CHECKPOINT_PATH", tmp_path / "ck.jsonl")
    monkeypatch.setattr(cra, "REPORT_TXT_PATH", tmp_path / "r.txt")
    monkeypatch.setattr(cra, "REPORT_CSV_PATH", tmp_path / "r.csv")
    yield state
    server.shutdown()
    server.server_close()


# --- unit level -----------------------------------------------------------------

def test_generate_parses_fields_and_retries_transient_failures(fake):
    fake.fail_next = 2
    rec = cra.ollama_generate("hello no explanation: some text")
    assert rec["attempts"] == 3
    assert rec["output"] == "some text"
    assert rec["prompt_eval_count"] == 1500 and rec["done_reason"] == "stop"
    assert rec["wall_ms"] > 0 and rec["eval_ms"] == 2.0
    # the explicit options must actually reach the server
    sent = fake.generate_calls[-1]
    assert sent["options"]["num_ctx"] == cra.NUM_CTX and sent["options"]["num_predict"] == cra.NUM_PREDICT
    assert sent["options"]["temperature"] == 0 and sent["stream"] is False


def test_generate_raises_after_all_attempts(fake):
    fake.fail_next = 99
    with pytest.raises(cra.OllamaCallFailed):
        cra.ollama_generate("x", attempts=2)
    assert len(fake.generate_calls) == 2


@pytest.mark.parametrize("count, ok", [(1500, True), (cra.NUM_CTX - cra.NUM_PREDICT, True),
                                       (cra.NUM_CTX - cra.NUM_PREDICT + 1, False),
                                       (cra.NUM_CTX, False), (None, True)])
def test_context_assertion_is_prompt_plus_generation_budget(count, ok):
    rec = {"prompt_eval_count": count}
    if ok:
        cra.check_context(rec, "t")
    else:
        with pytest.raises(cra.ContextOverflow):
            cra.check_context(rec, "t")


def test_preflight_uses_the_longest_transcript_and_reports_tokens(fake):
    texts = [("short", "aa", "x"), ("longest", "bbbbbbbb", "x"), ("mid", "cccc", "x")]
    fake.prompt_eval_count = 1900
    out = cra.preflight_context(texts)
    assert out == {"file": "longest", "prompt_tokens": 1900}
    assert fake.generate_calls[-1]["prompt"].endswith("bbbbbbbb")
    assert fake.generate_calls[-1]["options"]["num_predict"] == 1


def test_preflight_fails_loudly_on_overflow_or_missing_count(fake):
    fake.prompt_eval_count = 8000
    with pytest.raises(cra.ContextOverflow):
        cra.preflight_context([("a", "text", "x")])
    fake.prompt_eval_count = None
    with pytest.raises(cra.ContextOverflow):
        cra.preflight_context([("a", "text", "x")])


def test_checkpoint_roundtrip_supersession_and_fingerprint(tmp_path):
    path, fp = tmp_path / "c.jsonl", "fp1"
    cra.append_checkpoint(path, {"name": "a", "status": "failed", "_fingerprint": fp})
    cra.append_checkpoint(path, {"name": "a", "status": "ok", "_fingerprint": fp})  # retry wins
    cra.append_checkpoint(path, {"name": "b", "status": "ok", "_fingerprint": fp})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"name": "c", "stat')  # crash mid-write
    loaded = cra.load_checkpoint(path, fp)
    assert {n: r["status"] for n, r in loaded.items()} == {"a": "ok", "b": "ok"}
    with pytest.raises(cra.CheckpointMismatch):
        cra.load_checkpoint(path, "different")


def test_fingerprint_changes_when_prompt_options_or_digest_change(monkeypatch):
    base = cra.run_fingerprint("d1")
    assert cra.run_fingerprint("d2") != base
    monkeypatch.setattr(cra, "NAIVE_PROMPT_TEMPLATE", cra.NAIVE_PROMPT_TEMPLATE + " ")
    assert cra.run_fingerprint("d1") != base


def test_mozhi_timing_is_correct_text_alone():
    result, samples = cra.time_mozhi("please check the sea pu usage", reps=3)
    assert "CPU" in result.corrected_text and len(samples) == 3 and all(s > 0 for s in samples)


def test_thirty_two_files_are_found_without_any_audio():
    pairs, warnings = cra.discover_text_pairs()
    assert len(pairs) == cra.REPRO_EXPECTED["files"] and not warnings


def test_reproduction_check_reports_pass_and_fail_per_quantity(subset):
    checks = {label: ok for label, ok, _ in cra.reproduction_check(subset)}
    assert set(checks) == set(cra.REPRO_EXPECTED)
    assert checks["dictionary_terms"] is True   # 319 terms in this checkout
    assert checks["files"] is False             # 4 files is not 32, and it says so
    assert checks["ref_words"] is False


# --- end to end through main() ------------------------------------------------------

def test_main_end_to_end_then_resume_from_checkpoint(fake, tmp_path, subset):
    assert cra.main(ARGS) == 0
    report = (tmp_path / "r.txt").read_text(encoding="utf-8")
    assert "RUN INTEGRITY" in report and "All 4 files completed" in report
    assert "digest sha256:testdigest" in report and "100% of the model in VRAM" in report
    assert "ALONE" in report and "Hardware asymmetry" in report and "ms/word" in report
    lines = (tmp_path / "ck.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 4 and "fingerprint" in json.loads(lines[0])
    # an identity LLM changes nothing, so its corrected WER equals the raw STT WER
    assert "Ollama llama3.1:8b (naive prompt)" in report

    first_run_calls = len(fake.generate_calls)
    assert first_run_calls == 2 + 4 * 2  # warm-up + preflight + two prompts per file
    assert cra.main(ARGS) == 0  # resume: only warm-up + preflight, no per-file calls
    assert len(fake.generate_calls) - first_run_calls == 2
    assert "restored from a checkpoint (generated in an earlier session on this machine): 4" in \
        (tmp_path / "r.txt").read_text(encoding="utf-8")


def test_main_aborts_before_timing_when_model_is_not_on_gpu(fake, tmp_path, subset):
    fake.vram_fraction = 0.4
    assert cra.main(ARGS) == 1
    assert len(fake.generate_calls) == 1  # the warm-up only
    assert not (tmp_path / "r.txt").exists()
    assert cra.main(ARGS + ["--allow-cpu", "--fresh"]) == 0  # explicit override


def test_main_aborts_when_ollama_did_not_apply_num_ctx(fake, subset):
    fake.context_length = 4096
    assert cra.main(ARGS) == 1


def test_main_stops_on_context_overflow_and_writes_no_report(fake, tmp_path, subset):
    fake.prompt_eval_count = 8000
    assert cra.main(ARGS) == 1
    assert not (tmp_path / "r.txt").exists()


def test_main_reports_failed_files_and_keeps_the_comparison_paired(fake, tmp_path, subset):
    victim_name, victim = subset[0][0], subset[0][1]  # a short file: the preflight uses the longest one
    fake.fail_if = lambda prompt: prompt.endswith(victim)
    assert cra.main(ARGS) == 2  # exit 2 = incomplete
    report = (tmp_path / "r.txt").read_text(encoding="utf-8")
    assert "INCOMPLETE RUN: 1 file(s)" in report and victim_name in report
    assert "EXCLUDED FROM ALL" in report
    assert "AGGREGATE (3 files" in report  # all three correctors are scored on the same 3
    # the failure was checkpointed, so fixing the cause and re-running only redoes that file
    fake.fail_if = None
    before = len(fake.generate_calls)
    assert cra.main(ARGS) == 0
    assert len(fake.generate_calls) - before == 2 + 2  # warm-up, preflight, the failed file's two prompts


def test_main_refuses_a_checkpoint_from_different_prompts(fake, tmp_path, monkeypatch, subset):
    assert cra.main(ARGS) == 0
    monkeypatch.setattr(cra, "DICT_PROMPT_TEMPLATE", cra.DICT_PROMPT_TEMPLATE + " Be brief.")
    assert cra.main(ARGS) == 1
    assert cra.main(ARGS + ["--fresh"]) == 0


def test_main_exits_cleanly_when_the_preflight_call_itself_fails(fake, subset):
    longest = max(subset, key=lambda t: len(t[1]))[1]
    fake.fail_if = lambda prompt: prompt.endswith(longest)
    assert cra.main(ARGS) == 1  # a clear error, not a traceback


def test_main_exits_cleanly_when_the_warmup_fails(fake, subset):
    fake.fail_next = 99
    assert cra.main(ARGS) == 1
