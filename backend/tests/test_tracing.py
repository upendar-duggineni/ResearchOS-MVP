import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import tracing

ON = {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "test-key"}


class Recorder:
    """Stands in for the LangSmith client: records runs in memory and sends nothing."""
    def __init__(self):
        self.runs = {}
        self.tracing_queue = None
        self.info = type("I", (), {"batch_ingest_config": {}, "version": "x", "instance_flags": {}})()
        self.api_url, self.api_key = "http://offline.invalid", "x"
        self.otel_exporter = None

    def create_run(self, **kw):
        self.runs[str(kw["id"])] = dict(kw)

    def update_run(self, run_id, **kw):
        self.runs.setdefault(str(run_id), {}).update(kw)

    def multipart_update_run(self, *a, **kw): pass
    def flush(self): pass


def _use(monkeypatch, cfg):
    monkeypatch.setattr(tracing, "_cfg", lambda: cfg)


def test_off_by_default_and_without_a_key(monkeypatch):
    for cfg in ({}, {"LANGSMITH_TRACING": "true"}, {"LANGSMITH_API_KEY": "k"}, {"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}):
        assert tracing.enabled(cfg) is False

    @tracing.span("x")
    def add(a, b):
        return a + b
    _use(monkeypatch, {})
    assert add(2, 3) == 5                                        # off: the function runs directly


def test_content_is_hidden_unless_explicitly_allowed():
    assert tracing.hide_content({}) is True and tracing.hide_content({"LANGSMITH_HIDE_CONTENT": "true"}) is True
    assert tracing.hide_content({"LANGSMITH_HIDE_CONTENT": "false"}) is False
    hidden = tracing._hidden_inputs({"question": "secret words about drug A", "data": {"claims": ["x" * 50]}})
    assert "secret" not in json.dumps(hidden) and hidden["question"]["chars"] > 0 and hidden["data"]["keys"] == ["claims"]
    out = tracing._hidden_outputs(lambda r: {"status": r["status"]})({"status": "supported", "answer": "private text"})
    assert out == {"status": "supported"}
    assert "private" not in json.dumps(tracing._hidden_outputs(None)({"answer": "private text"}))


def test_a_traced_call_returns_the_same_result_and_records_a_run(monkeypatch):
    from langsmith.run_helpers import tracing_context
    _use(monkeypatch, dict(ON))
    rec = Recorder()

    @tracing.span("add_numbers", safe_out=lambda r: {"sum": r})
    def add(a, b):
        return a + b
    with tracing_context(enabled=True, client=rec):
        assert add(2, 3) == 5
    names = [r.get("name") for r in rec.runs.values()]
    assert "add_numbers" in names
    assert "secret" not in json.dumps(rec.runs, default=str)


def test_a_tracing_failure_never_breaks_the_answer(monkeypatch):
    _use(monkeypatch, dict(ON))
    import langsmith
    monkeypatch.setattr(langsmith, "traceable", lambda **kw: (_ for _ in ()).throw(RuntimeError("langsmith down")))

    @tracing.span("x")
    def add(a, b):
        return a + b
    assert add(1, 1) == 2


def test_threads_stay_inside_the_parent_trace(monkeypatch):
    from langsmith.run_helpers import tracing_context
    _use(monkeypatch, dict(ON))
    rec = Recorder()

    @tracing.span("child")
    def child():
        return 7

    @tracing.span("parent")
    def parent():
        with ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(tracing.in_context(child)).result()
    with tracing_context(enabled=True, client=rec):
        assert parent() == 7
    by_name = {r.get("name"): r for r in rec.runs.values()}
    assert by_name["child"].get("parent_run_id") == by_name["parent"].get("id")


def test_usage_and_notes_never_fail_when_off_or_outside_a_run(monkeypatch):
    _use(monkeypatch, {})
    tracing.record_usage("m", "p", 10, 5)
    tracing.annotate(knowledge_base="kb")
    _use(monkeypatch, dict(ON))
    tracing.record_usage("m", "p", 10, 5)                       # on, but no open run: ignored
    tracing.annotate(knowledge_base="kb")


def test_token_counts_and_model_name_reach_the_run(monkeypatch):
    from langsmith.run_helpers import tracing_context
    _use(monkeypatch, dict(ON))
    rec = Recorder()

    @tracing.span("llm", run_type="llm", name_fn=lambda a, kw: "llm:" + kw["step"])
    def call(text, step=None):
        tracing.record_usage("model-x", "google_genai", 1000, 200, 50)
        return "ok"
    with tracing_context(enabled=True, client=rec):
        assert call("private prompt", step="claims") == "ok"
    run = next(r for r in rec.runs.values() if r.get("name") == "llm:claims")
    blob = json.dumps(run, default=str)
    assert '"total_tokens": 1250' in blob and "model-x" in blob and run.get("run_type") == "llm"
    assert "private prompt" not in blob                           # hidden by default
