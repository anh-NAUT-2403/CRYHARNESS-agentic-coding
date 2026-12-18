from __future__ import annotations

import ast
from pathlib import Path

import pytest

from harness.agents import build_user_prompt, load_agents_md, repo_overview
from harness.agents.bugfixer import run_bugfix_agent
from harness.agents.feature_implementer import plan_feature
from harness.llm import FakeLLM, reply_tools, tool_call
from harness.safety import PathJail, wrap_untrusted
from harness.schemas import IssueInput
from harness.tracing import Tracer


def test_load_agents_md_reads_redacts_and_truncates(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    lines = [
        "# Quy ước dự án",
        'API_KEY="sk-1234567890abcdef1234567890"',
        *[f"Quy tắc số {i}: luôn viết test rõ ràng." for i in range(1, 30)],
    ]
    (repo / "AGENTS.md").write_text("\n".join(lines), encoding="utf-8")

    out = load_agents_md(PathJail(repo), max_chars=220)
    assert "# Quy ước dự án" in out
    assert "sk-1234567890abcdef1234567890" not in out
    assert "[REDACTED]" in out
    assert "... (còn " in out and out.endswith(" dòng)")
    assert len(out) <= 220


def test_load_agents_md_missing_returns_empty_and_no_empty_wrapper(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    jail = PathJail(repo)
    assert load_agents_md(jail) == ""

    wrapped_issue = wrap_untrusted("Tiêu đề: test\n\nNội dung", label="issue")
    prompt = build_user_prompt(wrapped_issue, "src/", [], [], agents_md=load_agents_md(jail))
    assert "untrusted_agents_md" not in prompt


def test_load_agents_md_skips_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET OUTSIDE", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    link = repo / "AGENTS.md"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("Không có quyền tạo symlink trên hệ thống này")

    assert load_agents_md(PathJail(repo)) == ""


def test_repo_overview_ast_symbols_and_no_secret_defaults(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / ".git").mkdir()
    (repo / "__pycache__").mkdir()
    (repo / ".env").write_text("TOKEN=supersecret\n", encoding="utf-8")
    (repo / "README.md").write_text("# demo\n", encoding="utf-8")
    (repo / "src" / "pkg" / "service.py").write_text(
        'def connect(api_key: str = "sk-secret-123", timeout: int = 30) -> bool:\n'
        "    return True\n\n"
        "async def fetch(url, retries=3):\n"
        "    return url\n\n"
        "class Client:\n"
        "    def __init__(self, host, token='tok-secret-999'):\n"
        "        pass\n"
        "    def send(self, payload):\n"
        "        pass\n"
        "    @classmethod\n"
        "    def from_env(cls, prefix='APP_'):\n"
        "        pass\n"
        "    def _private(self):\n"
        "        pass\n",
        encoding="utf-8",
    )

    jail = PathJail(repo)
    first = repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
    second = repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
    assert first == second
    assert "def connect(api_key, timeout)" in first
    assert "async def fetch(url, retries)" in first
    assert "class Client(__init__(host, token), send(payload), from_env(prefix))" in first
    assert "_private" not in first
    assert "self" not in first and "cls" not in first
    assert "sk-secret-123" not in first
    assert "tok-secret-999" not in first
    assert ".env" not in first and ".git" not in first and "__pycache__" not in first
    assert "README.md" in first


@pytest.mark.parametrize("exc_type", [SyntaxError, ValueError, RecursionError])
def test_repo_overview_ast_errors_fallback_safely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_type: type[Exception]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "broken.py").write_text("def broken(:\n", encoding="utf-8")

    if exc_type is not SyntaxError:
        def _boom(_source: str):
            raise exc_type("boom")

        monkeypatch.setattr(ast, "parse", _boom)

    out = repo_overview(PathJail(repo), include_symbols=True)
    assert "broken.py" in out


def test_repo_overview_respects_depth_max_lines_and_omitted_count(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "a" / "b" / "c" / "d").mkdir(parents=True)
    (repo / "a" / "b" / "c" / "d" / "deep.py").write_text("def x(): pass\n", encoding="utf-8")
    for i in range(15):
        (repo / f"f{i:02d}.py").write_text(f"def fn_{i}(): pass\n", encoding="utf-8")

    jail = PathJail(repo)
    out = repo_overview(jail, max_lines=6, depth=2, include_symbols=True)
    assert "deep.py" not in out
    assert "... (còn " in out and "mục)" in out


def test_prompt_order_agents_md_then_overview_then_history(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("Luôn chạy pytest sau khi sửa.", encoding="utf-8")
    (repo / "app.py").write_text("def main(arg):\n    return arg\n", encoding="utf-8")
    jail = PathJail(repo)

    agents_md = load_agents_md(jail)
    overview = repo_overview(jail, max_lines=120, depth=3, include_symbols=True)
    wrapped_issue = wrap_untrusted("Lịch sử hội thoại:\nNgười dùng: chào\n\nCâu mới", label="issue")
    prompt = build_user_prompt(wrapped_issue, overview, [], [], agents_md=agents_md)
    assert prompt.index("untrusted_agents_md") < prompt.index("def main(arg)") < prompt.index("Lịch sử hội thoại")

    # Kiểm tra thứ tự tương tự ở UC4 (plan_feature)
    llm_uc4 = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_feature_plan",
                    objective="Thêm lệnh mới",
                    constraints=[],
                    acceptance_criteria=["Chạy đúng"],
                    steps=[{"name": "Bước 1", "description": "Cập nhật app.py", "status": "todo"}],
                )
            )
        ]
    )
    plan_feature(
        IssueInput(title="Feature", body="Lịch sử: trước đó đã bàn"),
        llm=llm_uc4,
        jail=jail,
        tracer=Tracer(),
        use_ripgrep=False,
    )
    uc4_user = llm_uc4.calls[0].messages[1].content
    assert (
        uc4_user.index("untrusted_agents_md")
        < uc4_user.index("untrusted_repo_overview")
        < uc4_user.index("untrusted_feature_input")
    )

    # Kiểm tra thứ tự tương tự ở UC3 (run_bugfix_agent)
    llm_uc3 = FakeLLM(
        [
            reply_tools(
                tool_call(
                    "submit_plan",
                    hypothesis="Kiểm tra hàm main",
                    steps=["Sửa app.py"],
                )
            )
        ]
    )
    project_root = Path(__file__).resolve().parents[1]
    run_bugfix_agent(
        "plan",
        IssueInput(title="Bug", body="Lịch sử lỗi"),
        llm=llm_uc3,
        jail=jail,
        tracer=Tracer(),
        project_root=project_root,
        use_ripgrep=False,
    )
    uc3_user = llm_uc3.calls[0].messages[1].content
    assert (
        uc3_user.index("untrusted_agents_md")
        < uc3_user.index("untrusted_repo_overview")
        < uc3_user.index("untrusted_bugfix_input")
    )
