"""Tests for UC-02 RAG integration into UC-03 (bugfix) and UC-04 (feature)."""

from __future__ import annotations

from harness.llm.fake import FakeLLM, reply_tools, tool_call
from harness.sandbox.runner import TestCaseResult, TestReport
from harness.schemas import IssueInput
from harness.tracing import Tracer
from harness.workflows.bugfix import BugfixDeps, run_bugfix


def _report(status: str = "failed") -> TestReport:
    return TestReport(
        exit_code=0 if status == "passed" else 1,
        passed=1 if status == "passed" else 0,
        failed=0 if status == "passed" else 1,
        error=0,
        skipped=0,
        total=1,
        tests=[
            TestCaseResult(
                node_id="tests/test_calc.py::test_add",
                status=status,
                message="" if status == "passed" else "AssertionError: assert -1 == 5",
            )
        ],
    )


def test_uc03_bugfix_uses_rag_hints_and_rag_search_tool(tmp_path):
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (repo / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    seen_tools: list[set[str]] = []
    seen_prompts: list[str] = []

    def inspect_and_reply(reply):
        def _handler(messages, tools=None):
            seen_prompts.append("\n".join(m.content for m in messages if m.content))
            if tools:
                seen_tools.append({t.name for t in tools})
            return reply

        return _handler

    # 1. review_baseline confirms existing failing test
    # 2. diagnose calls rag_search with a technical query, then read_file, then submit_diagnose
    # 3. patch applies fix
    script = [
        reply_tools(
            tool_call(
                "review_baseline",
                failing_tests=["tests/test_calc.py::test_add"],
                reason="Baseline test already reproduces add returning wrong sign.",
                uncovered_behaviors=[],
            )
        ),
        inspect_and_reply(
            reply_tools(tool_call("rag_search", query="add function arithmetic operator", top_k=3))
        ),
        reply_tools(tool_call("read_file", path="calc.py", start_line=1, end_line=10)),
        reply_tools(
            tool_call(
                "submit_diagnose",
                locations=[{"file": "calc.py", "line": 2, "reason": "Subtracts instead of adds"}],
                hypothesis="calc.add uses '-' instead of '+'",
                steps=["Change return a - b to return a + b"],
                summary="Fix operator in calc.add",
            )
        ),
        reply_tools(
            tool_call("apply_patch", path="calc.py", old="return a - b", new="return a + b")
        ),
        reply_tools(
            tool_call("submit_review", verdict="approve", findings=[], summary="Diff sạch.")
        ),
    ]
    reports = iter([_report("failed"), _report("passed")])
    tracer = Tracer("uc03-rag-test")
    llm = FakeLLM(script)
    outcome = run_bugfix(
        IssueInput(title="Sum returns negative value", body="Calling add(2, 3) returns -1."),
        BugfixDeps(
            llm=llm,
            repo_src=repo,
            tracer=tracer,
            workspace_dir=tmp_path / "workspaces",
            use_ripgrep=False,
            runner_fn=lambda **_: next(reports),
            rag_enabled=True,
        ),
    )

    assert outcome.status == "success", outcome.message
    assert any(
        any(t.name == "rag_search" for t in (call.tools or ()))
        for call in llm.calls
    )
    assert any("rag_hints" in prompt for prompt in seen_prompts)
    assert any(e["kind"] == "rag.hints" for e in tracer.events)
    assert any(
        e["kind"] == "tool.call" and e.get("name") == "rag_search" and e.get("ok")
        for e in tracer.events
    )


def test_uc04_feature_langgraph_uses_rag_and_syncs_between_steps(tmp_path):
    from harness.state import FeatureStore
    from harness.workflows.feature import FeatureDeps, run_feature

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    (repo / "tests" / "test_app.py").write_text(
        "from app import greet\n\ndef test_greet():\n    assert greet() == 'hi'\n",
        encoding="utf-8",
    )

    step0_patch = (
        "--- /dev/null\n"
        "+++ b/helper.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+def make_banner(name: str) -> str:\n"
        "+    return f'Hello {name}'\n"
    )
    step1_patch = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,4 @@\n"
        "+from helper import make_banner\n"
        " def greet():\n"
        "     return 'hi'\n"
        "+def greet_user(name: str) -> str:\n"
        "+    return make_banner(name)\n"
    )

    script = [
        reply_tools(
            tool_call(
                "submit_feature_plan",
                objective="Add banner helper and greet_user",
                constraints=[],
                acceptance_criteria=["greet_user uses make_banner"],
                steps=[
                    {"name": "Add helper", "description": "Create helper.make_banner", "status": "todo"},
                    {"name": "Wire greet_user", "description": "Call make_banner from app.py", "status": "todo"},
                ],
            )
        ),
        reply_tools(
            tool_call(
                "submit_feature_step",
                patch=step0_patch,
                test_targets=["tests/test_app.py"],
                summary="Created helper.py",
            )
        ),
        # Step 1 queries RAG for the function created in step 0 (proves incremental sync at checkpoint)
        reply_tools(tool_call("rag_search", query="make_banner helper", top_k=3)),
        reply_tools(
            tool_call(
                "submit_feature_step",
                patch=step1_patch,
                test_targets=["tests/test_app.py"],
                summary="Wired greet_user in app.py",
            )
        ),
        reply_tools(
            tool_call("submit_review", verdict="approve", findings=[], summary="Review đạt.")
        ),
    ]
    llm = FakeLLM(script)
    tracer = Tracer("uc04-lg-rag-test")
    store = FeatureStore(tmp_path / "feature.sqlite3")
    with store:
        outcome = run_feature(
            IssueInput(title="Add greet_user", body="Add helper make_banner and call it from app."),
            FeatureDeps(
                llm=llm,
                repo_src=repo,
                tracer=tracer,
                store=store,
                workspace_dir=tmp_path / "workspaces",
                memory_db_path=tmp_path / "memory.sqlite3",
                use_ripgrep=False,
                runner_fn=lambda **_: _report("passed"),
                rag_enabled=True,
            ),
            task_id="uc04-lg-rag",
        )

    assert outcome.status == "success", outcome.message
    node_spans = [e.get("name") for e in tracer.events if e["kind"] == "node.start"]
    assert "feature.prepare" in node_spans
    assert "feature.plan" in node_spans
    assert "feature.execute_step" in node_spans
    assert "feature.checkpoint" in node_spans
    assert "feature.compact" in node_spans
    assert "feature.verify" in node_spans
    assert "feature.review" in node_spans
    rag_calls = [
        e for e in tracer.events
        if e["kind"] == "tool.call" and e.get("name") == "rag_search" and e.get("ok")
    ]
    assert rag_calls and "helper.py" in rag_calls[0]["result"]


def test_rag_copy_seed_skips_unchanged_and_embeds_only_modified_file(tmp_path):
    from harness.rag.embedder import LocalHashEmbedder
    from harness.rag.retriever import CodebaseRetriever
    from harness.safety import PathJail

    class CountingEmbedder(LocalHashEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.embedded_texts: list[str] = []

        def embed(self, texts):
            self.embedded_texts.extend(texts)
            return super().embed(texts)

    # 1. Build shared seed DB on original repo (like runs/rag/<project_hash>.sqlite3)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    (repo / "beta.py").write_text("def beta_fn():\n    return 2\n", encoding="utf-8")
    seed_db = tmp_path / "runs" / "rag" / "seed.sqlite3"
    seed_retriever = CodebaseRetriever(PathJail(repo), db_path=seed_db)
    seed_stats = seed_retriever.sync()
    seed_retriever.close()
    assert seed_stats.added == 2
    seed_bytes_before = seed_db.read_bytes()

    # 2. Isolated workspace copy seeded from seed_db: sync() must NOT re-embed unchanged files
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "alpha.py").write_text("def alpha_fn():\n    return 1\n", encoding="utf-8")
    (ws / "beta.py").write_text("def beta_fn():\n    return 2\n", encoding="utf-8")
    ws_db = tmp_path / "workspaces" / ".rag-run1.sqlite3"
    embedder = CountingEmbedder()
    ws_retriever = CodebaseRetriever(
        PathJail(ws), embedder=embedder, db_path=ws_db, seed_db_path=seed_db
    )
    try:
        stats1 = ws_retriever.sync()
        assert stats1.added == 0 and stats1.updated == 0 and stats1.unchanged == 2
        assert embedder.embedded_texts == []

        # 3. Modify only beta.py -> sync() embeds only beta.py and leaves seed_db untouched
        (ws / "beta.py").write_text("def beta_fn():\n    return 999\n", encoding="utf-8")
        stats2 = ws_retriever.sync()
        assert stats2.updated == 1 and stats2.unchanged == 1
        assert len(embedder.embedded_texts) == 1
        assert "beta_fn" in embedder.embedded_texts[0]
        assert "alpha_fn" not in embedder.embedded_texts[0]
    finally:
        ws_retriever.close()

    assert seed_db.read_bytes() == seed_bytes_before


def test_uc04_review_revision_rolls_back_workspace_on_regression_failure(tmp_path):
    from harness.state import FeatureStore
    from harness.workflows.feature import FeatureDeps, run_feature

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "tests" / "test_app.py").write_text(
        "from app import VALUE\n\ndef test_val():\n    assert VALUE == 2\n",
        encoding="utf-8",
    )

    good_patch = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"
    bad_revision_patch = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 2\n+VALUE = 999\n"

    coder_llm = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_feature_plan",
                    objective="Update VALUE to 2",
                    constraints=[],
                    acceptance_criteria=["VALUE == 2"],
                    steps=[{"name": "Set VALUE=2", "description": "Update app.py", "status": "todo"}],
                )
            ),
            reply_tools(
                tool_call(
                    "submit_feature_step",
                    patch=good_patch,
                    test_targets=["tests/test_app.py"],
                    summary="Updated VALUE to 2",
                )
            ),
            reply_tools(
                tool_call(
                    "submit_review_revision",
                    patch=bad_revision_patch,
                    test_targets=[],
                    summary="Broken revision for review",
                )
            ),
        ]
    )
    reviewer_llm = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_review",
                    verdict="request_changes",
                    findings=[
                        {
                            "file": "app.py",
                            "line": 1,
                            "severity": "high",
                            "rule": "logic",
                            "message": "Check constant value.",
                            "suggestion": "Adjust constant.",
                        }
                    ],
                    summary="Need revision.",
                )
            )
        ]
    )

    def runner(**kwargs):
        text = (kwargs["root"] / "app.py").read_text(encoding="utf-8")
        return _report("passed" if "VALUE = 2" in text else "failed")

    tracer = Tracer("uc04-review-rollback")
    store = FeatureStore(tmp_path / "feature.sqlite3")
    with store:
        outcome = run_feature(
            IssueInput(title="Update VALUE", body="Set VALUE = 2."),
            FeatureDeps(
                llm=coder_llm,
                review_llm=reviewer_llm,
                repo_src=repo,
                tracer=tracer,
                store=store,
                workspace_dir=tmp_path / "workspaces",
                memory_db_path=tmp_path / "memory.sqlite3",
                use_ripgrep=False,
                runner_fn=runner,
            ),
            task_id="uc04-review-rollback",
        )

    assert outcome.status == "awaiting_review_decision", outcome.message
    assert (outcome.workspace_path / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert any(e["kind"] == "feature.review.rollback" for e in tracer.events)


def test_uc04_retry_allows_editing_newly_added_test_but_protects_baseline_tests(tmp_path):
    from harness.agents.feature_implementer import prepare_step
    from harness.safety import PathJail
    from harness.schemas.feature import FeatureStepResult
    from harness.state import FeatureStore
    from harness.workflows.feature import FeatureDeps, run_feature

    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    (repo / "app.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
    (repo / "tests" / "test_app.py").write_text(
        "from app import double\n\ndef test_existing():\n    assert double(2) == 4\n",
        encoding="utf-8",
    )

    add_broken_test = (
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -2,3 +2,7 @@\n"
        " \n"
        " def test_existing():\n"
        "     assert double(2) == 4\n"
        "+\n"
        "+def test_new_feature():\n"
        "+    assert double(3) == 999\n"
    )
    fix_new_test = (
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -6,2 +6,2 @@\n"
        " def test_new_feature():\n"
        "-    assert double(3) == 999\n"
        "+    assert double(3) == 6\n"
    )
    # Tampering with baseline test_existing must still be blocked against repo baseline.
    tamper_existing = (
        "--- a/tests/test_app.py\n"
        "+++ b/tests/test_app.py\n"
        "@@ -3,2 +3,2 @@\n"
        " def test_existing():\n"
        "-    assert double(2) == 4\n"
        "+    assert True\n"
    )

    def runner(**kwargs):
        content = (kwargs["root"] / "tests" / "test_app.py").read_text(encoding="utf-8")
        if "assert double(3) == 6" in content:
            return _report("passed")
        return TestReport(
            exit_code=1,
            passed=1,
            failed=1,
            error=0,
            skipped=0,
            total=2,
            tests=[
                TestCaseResult(node_id="tests/test_app.py::test_existing", status="passed", message=""),
                TestCaseResult(
                    node_id="tests/test_app.py::test_new_feature",
                    status="failed",
                    message="AssertionError: assert 6 == 999",
                ),
            ],
        )

    llm = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_feature_plan",
                    objective="Add unit test for double(3)",
                    constraints=[],
                    acceptance_criteria=["test_new_feature passes"],
                    steps=[{"name": "Add test", "description": "Add test_new_feature", "status": "todo"}],
                )
            ),
            reply_tools(
                tool_call(
                    "submit_feature_step",
                    patch=add_broken_test,
                    test_targets=["tests/test_app.py"],
                    summary="Added initial test_new_feature",
                )
            ),
            reply_tools(
                tool_call(
                    "submit_feature_step",
                    patch="",
                    test_targets=["tests/test_app.py"],
                    summary="Accidentally empty retry patch",
                    explanation="Tưởng không được sửa test nên để patch rỗng.",
                )
            ),
            reply_tools(
                tool_call(
                    "submit_feature_step",
                    patch=fix_new_test,
                    test_targets=["tests/test_app.py"],
                    summary="Fixed assertion in newly added test_new_feature",
                )
            ),
            reply_tools(
                tool_call("submit_review", verdict="approve", findings=[], summary="Looks good.")
            ),
        ]
    )

    tracer = Tracer("uc04-edit-new-test")
    store = FeatureStore(tmp_path / "feature.sqlite3")
    with store:
        out = run_feature(
            IssueInput(title="Add test", body="Add test_new_feature to tests/test_app.py."),
            FeatureDeps(
                llm=llm,
                repo_src=repo,
                tracer=tracer,
                store=store,
                workspace_dir=tmp_path / "workspaces",
                memory_db_path=tmp_path / "memory.sqlite3",
                use_ripgrep=False,
                runner_fn=runner,
                max_test_retries=1,
            ),
            task_id="uc04-edit-new-test",
        )

    assert out.status == "success", out.message
    assert "+    assert double(3) == 6" in out.diff
    invalid_events = [e for e in tracer.events if e["kind"] == "submit.invalid"]
    assert invalid_events
    assert "test_new_feature" in invalid_events[0]["errors"]
    assert "Tưởng không được sửa test" in invalid_events[0].get("explanation", "")
    # Baseline test_existing is still strictly protected
    import pytest

    with pytest.raises(ValueError, match="Chặn patch 'tests/test_app.py'"):
        prepare_step(
            FeatureStepResult(patch=tamper_existing, summary="tamper"),
            PathJail(out.workspace_path),
            baseline_root=repo,
        )




