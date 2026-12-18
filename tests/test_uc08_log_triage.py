"""Unit & workflow tests for UC-08 (CI/pytest log triage: K2, K3, K4 + LangGraph)."""

from __future__ import annotations

from harness.llm.fake import FakeLLM, reply_tools, tool_call
from harness.safety import PathJail
from harness.schemas.log_triage import FailureCategory
from harness.state.incident_store import IncidentStore
from harness.state.log_compressor import compress_ci_log, looks_like_error_log
from harness.tracing import Tracer
from harness.workflows.log_triage import LogTriageDeps, run_log_triage


def _make_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "src" / "discount.py").write_text(
        "def apply_discount(total: float, rate: float) -> float:\n"
        "    return total - rate\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_discount.py").write_text(
        "from src.discount import apply_discount\n\n"
        "def test_discount():\n"
        "    assert apply_discount(100, 0.1) == 90\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pytest"]\n', encoding="utf-8"
    )
    return repo


def test_log_compressor_truncates_huge_log_but_keeps_root_error_and_traceback():
    noise = "\n".join(f"tests/test_ok_{i}.py::test_pass PASSED [ 50%]" for i in range(1500))
    failure = (
        "=================================== FAILURES ===================================\n"
        "________________________________ test_discount _________________________________\n"
        "    def test_discount():\n"
        ">       assert apply_discount(100, 0.1) == 90\n"
        "E       AssertionError: assert 99.9 == 90\n"
        "tests/test_discount.py:4: AssertionError\n"
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_discount.py::test_discount - AssertionError: assert 99.9 == 90\n"
    )
    raw = noise + "\n" + failure
    comp = compress_ci_log(raw, max_chars=2_500)

    assert comp.was_truncated is True
    assert comp.kept_chars <= 2_500
    assert comp.original_lines > 1500
    assert "AssertionError: assert 99.9 == 90" in comp.text
    assert "tests/test_discount.py::test_discount" in comp.text
    assert "AssertionError" in comp.error_signature
    assert "tests/test_discount.py" in comp.extracted_files


def test_uc08_workflow_rag_memory_and_langgraph_nodes(tmp_path):
    repo = _make_repo(tmp_path)
    jail = PathJail(repo)
    incident_db = tmp_path / "incidents.sqlite3"
    rag_db = tmp_path / "rag.sqlite3"
    log = (
        "FAILED tests/test_discount.py::test_discount - AssertionError: assert 99.9 == 90\n"
        "File \"src/discount.py\", line 2, in apply_discount\n"
        "E   AssertionError: assert 99.9 == 90\n"
    )

    # Run 1: agent uses rag_search + read_file, submits code_bug diagnosis, saves to IncidentStore
    script1 = [
        reply_tools(tool_call("rag_search", query="apply_discount calculation", top_k=3)),
        reply_tools(tool_call("read_file", path="src/discount.py", start_line=1, end_line=10)),
        reply_tools(
            tool_call(
                "submit_log_triage",
                category="code_bug",
                root_cause="Hàm apply_discount trừ trực tiếp rate thay vì total * rate.",
                error_signature="AssertionError: assert 99.9 == 90 @ tests/test_discount.py::test_discount",
                affected_files=["src/discount.py", "tests/test_discount.py"],
                evidence_lines=["E   AssertionError: assert 99.9 == 90"],
                past_matches=[],
                recommended_action="Sửa src/discount.py dòng 2 thành `return total * (1 - rate)`.",
            )
        ),
    ]
    tracer1 = Tracer("uc08-run-1")
    out1 = run_log_triage(
        log,
        LogTriageDeps(
            llm=FakeLLM(script1),
            jail=jail,
            tracer=tracer1,
            rag_db_path=rag_db,
            incident_db_path=incident_db,
            use_ripgrep=False,
        ),
    )

    assert out1.status == "success", out1.message
    assert out1.report is not None
    assert out1.report.category == FailureCategory.CODE_BUG
    assert out1.incident_id is not None and out1.incident_id > 0
    nodes = [e.get("name") for e in tracer1.events if e["kind"] == "node.start"]
    assert nodes == [
        "log_triage.sanitize",
        "log_triage.compress_log",
        "log_triage.lookup_memory",
        "log_triage.retrieve_rag",
        "log_triage.analyze",
        "log_triage.finalize",
    ]
    assert any(
        e["kind"] == "skill.load" and e.get("name") == "bug-triage" for e in tracer1.events
    )
    assert any(
        e["kind"] == "tool.call" and e.get("name") == "rag_search" and e.get("ok")
        for e in tracer1.events
    )

    # Run 2: repeat similar failure -> IncidentStore returns past match without vector/RAG on incidents
    script2 = [
        reply_tools(
            tool_call(
                "submit_log_triage",
                category="code_bug",
                root_cause="Trùng lỗi cũ: apply_discount trừ trực tiếp rate.",
                error_signature="AssertionError: assert 99.9 == 90 @ tests/test_discount.py::test_discount",
                affected_files=["src/discount.py"],
                evidence_lines=["E   AssertionError: assert 99.9 == 90"],
                past_matches=[],
                recommended_action="Áp dụng lại hướng sửa từ chẩn đoán cũ ở src/discount.py.",
            )
        )
    ]
    llm2 = FakeLLM(script2)
    tracer2 = Tracer("uc08-run-2")
    out2 = run_log_triage(
        log,
        LogTriageDeps(
            llm=llm2,
            jail=jail,
            tracer=tracer2,
            rag_db_path=rag_db,
            incident_db_path=incident_db,
            use_ripgrep=False,
        ),
    )

    assert out2.status == "success", out2.message
    assert len(out2.past_matches) == 1
    assert out2.past_matches[0].incident_id == out1.incident_id
    assert out2.report is not None and len(out2.report.past_matches) == 1
    # Verify past_matches was injected into the LLM prompt
    assert any(
        "Khớp chính xác chữ ký lỗi" in m.content
        for call in llm2.calls
        for m in call.messages
        if m.content
    )
    # Verify incident store is completely separate from UC-04 RepoMemory
    assert IncidentStore(repo, incident_db).list()


def test_uc08_validator_enforces_flaky_rerun_and_existing_files(tmp_path):
    repo = _make_repo(tmp_path)
    jail = PathJail(repo)
    log = "FAILED tests/test_discount.py::test_discount - TimeoutError: socket timed out\n"

    script = [
        # Attempt 1: invalid invented file -> rejected by validator
        reply_tools(
            tool_call(
                "submit_log_triage",
                category="flaky_test",
                root_cause="Timeout ngẫu nhiên khi gọi mạng.",
                error_signature="TimeoutError: socket timed out @ tests/test_discount.py::test_discount",
                affected_files=["nonexistent.py"],
                evidence_lines=["TimeoutError: socket timed out"],
                past_matches=[],
                recommended_action="Chạy lại có kiểm soát bằng pytest.",
            )
        ),
        # Attempt 2: flaky_test without rerun recommendation -> rejected by validator
        reply_tools(
            tool_call(
                "submit_log_triage",
                category="flaky_test",
                root_cause="Timeout ngẫu nhiên.",
                error_signature="TimeoutError: socket timed out @ tests/test_discount.py::test_discount",
                affected_files=["tests/test_discount.py"],
                evidence_lines=["TimeoutError: socket timed out"],
                past_matches=[],
                recommended_action="Sửa ngay logic hàm discount.",
            )
        ),
        # Attempt 3: valid flaky_test with controlled rerun
        reply_tools(
            tool_call(
                "submit_log_triage",
                category="flaky_test",
                root_cause="Test chập chờn do timeout ngẫu nhiên, không phải lỗi logic.",
                error_signature="TimeoutError: socket timed out @ tests/test_discount.py::test_discount",
                affected_files=["tests/test_discount.py"],
                evidence_lines=["TimeoutError: socket timed out"],
                past_matches=[],
                recommended_action="Chạy lại có kiểm soát nhiều lần để xác nhận flaky thay vì sửa code.",
                rerun_command="pytest tests/test_discount.py::test_discount --count=5 -v",
            )
        ),
    ]
    out = run_log_triage(
        log,
        LogTriageDeps(
            llm=FakeLLM(script),
            jail=jail,
            tracer=Tracer("uc08-flaky"),
            rag_db_path=tmp_path / "rag.sqlite3",
            incident_db_path=tmp_path / "incidents.sqlite3",
            use_ripgrep=False,
        ),
    )

    assert out.status == "success", out.message
    assert out.report is not None
    assert out.report.category == FailureCategory.FLAKY_TEST
    assert out.report.rerun_command is not None


def test_placeholder_or_ungrounded_report_is_rejected():
    import pytest as _pytest

    from harness.schemas.log_triage import LogTriageReport
    from harness.workflows.log_triage import _reject_placeholder_report

    log = (
        "FAILED tests/test_utils.py::test_make_default_short_help\n"
        "E       AssertionError: assert '123 567' == '123 567...'\n"
    )
    junk = LogTriageReport(
        category="environment_dependency", root_cause="placeholder", error_signature="x",
        evidence_lines=["x"], recommended_action="x",
    )
    with _pytest.raises(ValueError, match="giá trị giữ chỗ"):
        _reject_placeholder_report(junk, log)

    good = LogTriageReport(
        category="code_bug",
        root_cause="make_default_short_help không thêm dấu ... khi cắt help text vượt max_length.",
        error_signature="AssertionError @ tests/test_utils.py::test_make_default_short_help",
        evidence_lines=["AssertionError: assert '123 567' == '123 567...'"],
        recommended_action="Sửa nhánh cắt chuỗi trong src/click/utils.py để nối hậu tố ...",
        affected_files=["src/click/utils.py"],
    )
    _reject_placeholder_report(good, log)

    invented = good.model_copy(update={"evidence_lines": ["KeyError: 'foo'"]})
    with _pytest.raises(ValueError, match="evidence_lines"):
        _reject_placeholder_report(invented, log)


def test_category_must_match_log_and_junk_incidents_are_not_reused(tmp_path):
    import pytest as _pytest

    from harness.schemas.log_triage import LogTriageReport
    from harness.state.incident_store import usable_incident
    from harness.workflows.log_triage import _reject_placeholder_report

    log = (
        "FAILED tests/test_utils.py::test_make_default_short_help\n"
        "E       AssertionError: assert '123 567' == '123 567...'\n"
    )
    env = LogTriageReport(
        category="environment_dependency",
        root_cause="pytest đang dùng bản click khác với mã trong src/ nên output sai.",
        error_signature="AssertionError @ tests/test_utils.py::test_make_default_short_help",
        evidence_lines=["AssertionError: assert '123 567' == '123 567...'"],
        recommended_action="Cài lại click từ src bằng pip install -e . rồi chạy lại.",
    )
    with _pytest.raises(ValueError, match="dấu hiệu môi trường"):
        _reject_placeholder_report(env, log)
    with _pytest.raises(ValueError, match="affected_files"):
        _reject_placeholder_report(env.model_copy(update={"category": "code_bug"}), log)

    missing = "E   ModuleNotFoundError: No module named 'colorama'\n"
    _reject_placeholder_report(
        env.model_copy(update={"evidence_lines": ["ModuleNotFoundError: No module named 'colorama'"]}),
        missing,
    )

    assert not usable_incident("x", "placeholder", "x")
    assert usable_incident(
        "AssertionError @ tests/test_utils.py::test_x",
        "make_default_short_help không nối hậu tố khi cắt chuỗi.",
        "Sửa nhánh cắt chuỗi trong utils.py",
    )


def test_other_groups_are_validated_like_the_main_group():
    import pytest as _pytest

    from harness.schemas.log_triage import LogTriageReport
    from harness.workflows.log_triage import _reject_placeholder_report

    log = (
        "E       AssertionError: assert '123 567' == '123 567...'\n"
        "E       AssertionError: assert 'apple\\n' == 'Apple\\n'\n"
    )
    base = dict(
        category="code_bug",
        root_cause="make_default_short_help không nối hậu tố ... khi cắt help text.",
        error_signature="AssertionError @ tests/test_utils.py::test_make_default_short_help",
        evidence_lines=["AssertionError: assert '123 567' == '123 567...'"],
        recommended_action="Sửa nhánh cắt chuỗi trong src/click/utils.py",
        affected_files=["src/click/utils.py"],
    )
    group = {
        "category": "code_bug",
        "root_cause": "Choice trả về giá trị đã chuẩn hoá thay vì lựa chọn gốc khi không phân biệt hoa thường.",
        "affected_files": ["src/click/types.py"],
        "evidence_lines": ["AssertionError: assert 'apple\\n' == 'Apple\\n'"],
    }
    _reject_placeholder_report(LogTriageReport(**base, other_groups=[group]), log)
    with _pytest.raises(ValueError, match="other_groups"):
        _reject_placeholder_report(
            LogTriageReport(**base, other_groups=[{**group, "root_cause": "placeholder"}]), log
        )


def test_parallel_invalid_submissions_in_one_turn_cost_one_repair():
    from harness.agents.loop import AgentLoop, LoopLimits
    from harness.llm import FakeLLM, reply_tools, tool_call
    from harness.schemas.log_triage import LogTriageReport
    from harness.tools import ToolRegistry
    from harness.safety import ToolPolicy
    from harness.tracing import Tracer

    good = dict(
        category="code_bug", root_cause="r" * 40, error_signature="AssertionError @ t",
        evidence_lines=["E x"], recommended_action="a" * 30,
    )
    bad = tool_call("submit_log_triage", queue=[1])
    llm = FakeLLM([
        reply_tools(bad, tool_call("submit_log_triage", queue=[2])),
        reply_tools(bad, tool_call("submit_log_triage", queue=[3])),
        reply_tools(tool_call("submit_log_triage", **good)),
    ])
    registry = ToolRegistry([])
    loop = AgentLoop(
        llm=llm, tools=registry, policy=ToolPolicy(set()), output_model=LogTriageReport,
        output_tool_name="submit_log_triage", output_tool_description="submit", tracer=Tracer(),
        limits=LoopLimits(max_steps=6, max_repairs=2), one_repair_per_turn=True,
    )
    assert loop.run("s", "u").output.category == "code_bug"


def test_tool_budget_warning_then_forced_submission_nudge(tmp_path):
    from harness.agents.loop import AgentLoop, LoopLimits
    from harness.llm import FakeLLM as _FakeLLM
    from harness.safety import PathJail, ToolPolicy
    from harness.schemas.log_triage import LogTriageReport
    from harness.tools import read_only_registry
    from harness.tracing import Tracer

    (tmp_path / "a.py").write_text("x = 1\ny = 2\nz = 3\n")
    reads = [tool_call("read_file", path="a.py", start_line=i, end_line=i) for i in (1, 2, 3)]
    good = dict(
        category="code_bug", root_cause="r" * 40, error_signature="AssertionError @ t",
        evidence_lines=["E x"], recommended_action="a" * 30, affected_files=["a.py"],
    )
    seen = []

    def submit(messages):
        seen.extend(m.content for m in messages if m.role == "user")
        return reply_tools(tool_call("submit_log_triage", **good))

    tools = read_only_registry(PathJail(tmp_path))
    tracer = Tracer()
    loop = AgentLoop(
        llm=_FakeLLM([*(reply_tools(r) for r in reads), submit]),
        tools=tools, policy=ToolPolicy(set(tools.names), max_tool_calls=3),
        output_model=LogTriageReport, output_tool_name="submit_log_triage",
        output_tool_description="submit", tracer=tracer, limits=LoopLimits(max_steps=8),
        tool_budget_warning=2,
        prompt_overrides={"tool_budget_warning": "WARN {left}", "forced_submission": "FORCED {tool}"},
    )
    assert loop.run("s", "u").output.category == "code_bug"
    assert any(text == "WARN 2" for text in seen)
    assert any(text == "FORCED submit_log_triage" for text in seen)
    kinds = [e["kind"] for e in tracer.events]
    assert "agent.tool_budget_warning" in kinds and "agent.forced_submission" in kinds


def test_preload_maps_failing_test_to_source_function_and_skips_tests(tmp_path):
    from types import SimpleNamespace

    from harness.safety import PathJail
    from harness.workflows.log_triage import source_windows_for_failures

    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "utils.py").write_text(
        "import os\n\n\ndef make_default_short_help(text):\n    return text\n"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_utils.py").write_text("def test_x():\n    pass\n")
    log = "FAILED tests/test_utils.py::test_make_default_short_help[-truncate] - AssertionError\n"
    hit = lambda path: SimpleNamespace(chunk=SimpleNamespace(file_path=path, start_line=1, end_line=2))  # noqa: E731
    retrieval = SimpleNamespace(hits=[hit("tests/test_utils.py"), hit("src/pkg/utils.py")])
    windows = source_windows_for_failures(PathJail(tmp_path), log, retrieval)
    assert windows == [("src/pkg/utils.py", 4, 5), ("src/pkg/utils.py", 1, 2)]


def test_affected_files_must_have_been_read_or_appear_in_log():
    from types import SimpleNamespace

    from harness.schemas.log_triage import LogTriageReport
    from harness.workflows.log_triage import unread_affected_files

    report = LogTriageReport(
        category="code_bug", root_cause="r" * 40, error_signature="AssertionError @ t",
        evidence_lines=["E x"], recommended_action="a" * 30,
        affected_files=["src/click/utils.py", "src/click/_textwrap.py", "tests/test_utils.py"],
    )
    comp = SimpleNamespace(extracted_files=["tests/test_utils.py"], text="FAILED tests/test_utils.py")
    inspected = {
        "src/click/utils.py": "  56\tdef make_default_short_help",
        "src/click/_textwrap.py": "search_code: 12: class TextWrapper",
    }
    assert unread_affected_files(report, inspected, comp) == ["src/click/_textwrap.py"]


def test_source_definitions_work_for_any_repo_layout(tmp_path):
    """Package ở gốc (flask/), module một tệp (bottle.py); bỏ qua test/ và môi trường ảo."""
    from harness.safety import PathJail
    from harness.workflows.log_triage import _is_test_path, _source_definitions

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text("def route():\n    pass\n")
    (tmp_path / "single.py").write_text("class App:\n    pass\n")
    for folder in ("test", ".venv/lib", "docs"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "noise.py").write_text("def noise():\n    pass\n")
    defs = _source_definitions(PathJail(tmp_path))
    assert defs["route"] == [("pkg/core.py", 1, 2)]
    assert defs["app"] == [("single.py", 1, 2)]
    assert "noise" not in defs
    assert _is_test_path("test/test_app.py") and _is_test_path("pkg/core_test.py")
    assert not _is_test_path("pkg/core.py")


def test_harness_detects_pasted_error_logs_without_llm():
    pasted = (
        "Video bị giật. Chạy test thấy:\n"
        "E       AssertionError: Lists differ: [(5, 11)] != [(5, 10)]\n"
        "test/test_sendfile.py:158: AssertionError\n"
        "FAILED test/test_sendfile.py::TestSendFile::test_range_parser\n"
    )
    traceback = (
        'Traceback (most recent call last):\n  File "a.py", line 3, in <module>\n'
        "ZeroDivisionError: x"
    )
    assert looks_like_error_log(pasted)
    assert looks_like_error_log(traceback)
    assert not looks_like_error_log("Mình gặp lỗi ValueError khi chạy app, sửa giúp")
    assert not looks_like_error_log("ValueError: invalid literal for int()")
    assert not looks_like_error_log("Bottle xử lý header Range ở hàm nào?")
