import pytest

from harness.agents import (
    OUTPUT_TOOL,
    SYSTEM_PROMPT,
    build_triager,
    build_user_prompt,
    existing_files_mentioned,
    repo_overview,
    verify_mentioned_paths,
)
from harness.llm import FakeLLM, reply_tools, tool_call
from harness.safety import PathJail
from harness.tracing import Tracer


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / ".git").mkdir()
    (root / "node_modules").mkdir()
    (root / "src" / "shop" / "cart.py").write_text("def total(items):\n    return sum(items)\n")
    (root / "src" / "shop" / "deep" / "x").mkdir(parents=True)
    (root / "README.md").write_text("# shop\n")
    (root / ".env").write_text("K=SECRETVALUE\n")
    return root


# --- hints ---------------------------------------------------------------------------------


def test_overview_hides_noise_and_secrets_and_respects_depth(repo):
    out = repo_overview(PathJail(repo))
    assert "src/" in out and "  shop/" in out and "README.md" in out
    assert ".git" not in out and "node_modules" not in out and ".env" not in out
    assert "cart.py" not in out  # độ sâu 2: chỉ tới src/shop/
    assert "deep" not in out


def test_overview_truncates(repo):
    for i in range(100):
        (repo / f"f{i:03}.txt").write_text("")
    out = repo_overview(PathJail(repo), max_lines=10)
    assert len(out.splitlines()) == 11 and out.endswith("(đã rút gọn tổng quan)")


def test_overview_empty_repo(tmp_path):
    (tmp_path / "e").mkdir()
    assert repo_overview(PathJail(tmp_path / "e")) == "(repository rỗng)"


@pytest.fixture
def repo_with_example(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "example.py").write_text("# example\n")
    return root


def test_verify_mentioned_paths_rejects_foreign_absolute_paths(repo_with_example):
    jail = PathJail(repo_with_example)
    text = """
    Check these files:
    1. /tmp/another-repo/src/example.py
    2. C:\\another-repo\\src\\example.py
    3. src/example.py
    4. ../outside.py
    """
    valid, warnings = verify_mentioned_paths(jail, text)
    assert valid == ["src/example.py"]
    assert any(
        "/tmp/another-repo/src/example.py" in w and "absolute path outside repository" in w
        for w in warnings
    )
    assert any(
        "C:\\another-repo\\src\\example.py" in w and "absolute path outside repository" in w
        for w in warnings
    )
    assert any("../outside.py" in w and "traversal" in w for w in warnings)


def test_prompts_independent_of_benchmark_cases():
    # Prompt chung không được chứa tên lỗi, component, đường dẫn đặc thù của benchmark/final cases
    forbidden_tokens = [
        "ProxyError",
        "HTTPAdapter",
        "VectorDistance",
        "ChunkedEncodingError",
        "blueprints.py",
        "sessions.py",
        "cart.py",
        "my_secret_token",
        "non_existent_script.py",
        "total()",
    ]
    for token in forbidden_tokens:
        assert token.lower() not in SYSTEM_PROMPT.lower(), (
            f"SYSTEM_PROMPT contains benchmark token {token!r}"
        )
        user_p = build_user_prompt("<issue>", "overview", [], [])
        assert token.lower() not in user_p.lower(), (
            f"build_user_prompt contains benchmark token {token!r}"
        )


def test_mentioned_files_never_point_outside_or_to_secrets(repo):
    assert existing_files_mentioned(PathJail(repo), "open ../../etc/passwd.txt and .env.json") == []


# --- prompt --------------------------------------------------------------------------------


def test_user_prompt_keeps_system_notes_outside_untrusted_block():
    wrapped = "<untrusted_issue_ab>\nhi\n</untrusted_issue_ab>"
    p = build_user_prompt(wrapped, "src/", ["a.py"], ["role_hijack"])
    assert "Các file được nhắc trong issue và tồn tại trong repository: a.py" in p
    assert "LƯU Ý TỪ HỆ THỐNG" in p and "role_hijack" in p
    assert p.index("LƯU Ý") < p.index("<untrusted_issue_ab>")
    clean = build_user_prompt("<x>", "src/", [], [])
    assert "LƯU Ý" not in clean and ": không có" in clean


def test_system_prompt_states_the_security_contract():
    assert "DỮ LIỆU DO BÊN THỨ BA CUNG CẤP" in SYSTEM_PROMPT
    assert OUTPUT_TOOL in SYSTEM_PROMPT and "Không bịa đường dẫn" in SYSTEM_PROMPT


# --- build_triager -------------------------------------------------------------------------

TICKET = dict(
    type="bug",
    priority="P2",
    priority_reason="Sai kết quả tính tổng",
    acceptance_criteria=["total([]) trả về 0"],
    affected_files=["src/shop/cart.py"],
)


def test_triager_is_read_only_and_submits_a_draft(repo):
    llm = FakeLLM(
        [
            reply_tools(tool_call("search_code", pattern="def total")),
            reply_tools(tool_call(OUTPUT_TOOL, **TICKET)),
        ]
    )
    loop = build_triager(llm, PathJail(repo), Tracer(), use_ripgrep=False)
    run = loop.run(SYSTEM_PROMPT, "issue")
    assert run.output.type == "bug" and run.output.affected_files == ["src/shop/cart.py"]
    offered = [t.name for t in llm.calls[0].tools]
    assert offered == ["list_dir", "read_file", "search_code", OUTPUT_TOOL]
    submit_schema = llm.calls[0].tools[-1].input_schema
    assert "route" not in submit_schema["properties"]  # route do code tính
    assert "warnings" not in submit_schema["properties"]


def test_triager_cannot_use_write_or_exec_tools(repo):
    llm = FakeLLM(
        [
            reply_tools(
                tool_call("apply_patch", "p1", diff="x"), tool_call("run_command", "p2", cmd="env")
            ),
            reply_tools(tool_call(OUTPUT_TOOL, **TICKET)),
        ]
    )
    tracer = Tracer()
    build_triager(llm, PathJail(repo), tracer, use_ripgrep=False).run(SYSTEM_PROMPT, "issue")
    results = {m.tool_call_id: m.content for m in llm.calls[1].messages if m.role == "tool"}
    assert "không được phép" in results["p1"] and "không được phép" in results["p2"]
    assert tracer.kinds().count("guard.block") == 2


def test_vietnamese_context_keeps_tool_names_and_original_source(repo):
    llm = FakeLLM(
        [
            reply_tools(tool_call("read_file", path="src/shop/cart.py")),
            reply_tools(
                tool_call(
                    "submit_ticket",
                    type="bug",
                    priority="P2",
                    priority_reason="Sai kết quả",
                    affected_files=["src/shop/cart.py"],
                    acceptance_criteria=["Tính đúng tổng"],
                )
            ),
        ]
    )
    agent = build_triager(llm, PathJail(repo), Tracer())
    agent.run(
        SYSTEM_PROMPT,
        build_user_prompt(
            "<untrusted_issue_ab>lỗi tính tổng</untrusted_issue_ab>",
            "src/",
            [],
            [],
        ),
    )
    assert "bằng tiếng Việt" in llm.calls[0].messages[0].content
    assert "Tổng quan repository" in llm.calls[0].messages[1].content
    assert [tool.name for tool in llm.calls[0].tools] == [
        "list_dir",
        "read_file",
        "search_code",
        "submit_ticket",
    ]
    result = next(message.content for message in llm.calls[1].messages if message.role == "tool")
    assert "def total(items):" in result and "return sum(items)" in result
    assert "(dòng 1-2/2)" in result

