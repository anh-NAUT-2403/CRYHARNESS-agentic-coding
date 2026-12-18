import pytest

from harness.tracing import Tracer, read_trace


def test_events_have_run_id_sequence_and_kind():
    t = Tracer(run_id="r1")
    t.event("a", x=1)
    t.event("b")
    assert [e["seq"] for e in t.events] == [1, 2]
    assert all(e["run_id"] == "r1" for e in t.events)
    assert t.events[0]["x"] == 1 and t.kinds() == ["a", "b"]


def test_jsonl_file_roundtrip(tmp_path):
    t = Tracer.to_dir(tmp_path / "traces", run_id="run-x")
    t.event("tool.call", name="read_file", arguments={"path": "a.py"}, ok=True, duration_ms=1.5)
    t.event("note", text="tiếng Việt có dấu")
    assert t.path == tmp_path / "traces" / "run-x.jsonl"
    rows = read_trace(t.path)
    assert rows[0]["arguments"] == {"path": "a.py"}
    assert rows[1]["text"] == "tiếng Việt có dấu"
    assert [r["seq"] for r in rows] == [1, 2]


def test_no_file_when_memory_only():
    assert Tracer().path is None


def test_long_values_are_clipped():
    t = Tracer()
    rec = t.event("tool.call", result="x" * 5000, nested={"k": ["y" * 3000]})
    assert len(rec["result"]) < 2100 and rec["result"].endswith("[+3000 chars]")
    assert rec["nested"]["k"][0].endswith("[+1000 chars]")


def test_span_emits_start_end_with_duration():
    t = Tracer()
    with t.span("node", name="sanitize"):
        pass
    assert t.kinds() == ["node.start", "node.end"]
    assert t.events[1]["name"] == "sanitize" and t.events[1]["duration_ms"] >= 0
    assert "error" not in t.events[1]


def test_span_records_error_and_reraises():
    t = Tracer()
    with pytest.raises(ValueError), t.span("node", name="x"):
        raise ValueError("boom")
    assert t.events[-1]["error"] == "ValueError: boom"


def test_totals():
    t = Tracer()
    t.event("llm.call", input_tokens=100, output_tokens=20, cost_usd=0.01)
    t.event("llm.call", input_tokens=50, output_tokens=5, cost_usd=0.02)
    t.event("tool.call", name="x")
    tot = t.totals()
    assert (tot.llm_calls, tot.tool_calls, tot.input_tokens, tot.output_tokens) == (2, 1, 150, 25)
    assert tot.cost_usd == pytest.approx(0.03)


def test_totals_cost_none_without_pricing():
    t = Tracer()
    t.event("llm.call", input_tokens=1, output_tokens=1, cost_usd=None)
    assert t.totals().cost_usd is None

