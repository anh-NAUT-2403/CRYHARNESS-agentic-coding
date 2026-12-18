import os

import pytest

from harness.safety.path_jail import PathJail
from harness.tools import (
    ListDir,
    ReadFile,
    Scope,
    SearchCode,
    Tool,
    ToolRegistry,
    ToolResult,
    read_only_registry,
)
from harness.tools.fs import MAX_LIST_ENTRIES


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "src" / "shop").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref\n")
    (root / "__pycache__").mkdir()
    (root / ".env").write_text("API_KEY=SUPERSECRET\n")
    (root / "README.md").write_text("# Shop\nrun with pytest\n")
    (root / "src" / "shop" / "cart.py").write_text(
        "def total(items):\n    return sum(i.price for i in items)\n\n\n"
        "def apply_discount(total, pct):\n    return total * (1 - pct)\n"
    )
    (root / "src" / "shop" / "__init__.py").write_text("")
    (root / "tests" / "test_cart.py").write_text("def test_x():\n    assert True\n")
    (root / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    return root


@pytest.fixture
def jail(repo):
    return PathJail(repo)


# --- list_dir ------------------------------------------------------------------------------


def test_list_dir_root_hides_noise_and_secrets(jail):
    res = ListDir(jail).run(ListDir.input_model())
    assert res.ok
    assert "src/" in res.content and "README.md" in res.content
    assert ".git" not in res.content and "__pycache__" not in res.content
    assert ".env" not in res.content


def test_list_dir_dirs_first_and_relative_header(jail):
    res = ListDir(jail).run(ListDir.input_model(path="src"))
    assert res.content.splitlines()[0] == "src/ (1 mục)"
    assert "shop/" in res.content


def test_list_dir_errors(jail):
    tool = ListDir(jail)
    assert "không tồn tại" in tool.run(tool.input_model(path="nope")).content
    assert "là file" in tool.run(tool.input_model(path="README.md")).content
    res = tool.run(tool.input_model(path="../"))
    assert not res.ok and "ERROR" in res.content


def test_list_dir_truncates(jail, repo):
    big = repo / "big"
    big.mkdir()
    for i in range(MAX_LIST_ENTRIES + 20):
        (big / f"f{i:04}.txt").write_text("")
    res = ListDir(jail).run(ListDir.input_model(path="big"))
    assert res.truncated and "cắt bớt" in res.content


# --- read_file -----------------------------------------------------------------------------


def test_read_file_with_line_numbers(jail):
    res = ReadFile(jail).run(ReadFile.input_model(path="src/shop/cart.py"))
    assert res.ok and not res.truncated
    assert res.content.splitlines()[0] == "src/shop/cart.py (dòng 1-6/6)"
    assert "    1\tdef total(items):" in res.content


def test_read_file_range(jail):
    tool = ReadFile(jail)
    res = tool.run(tool.input_model(path="src/shop/cart.py", start_line=5, end_line=6))
    assert "dòng 5-6/6" in res.content and "def apply_discount" in res.content
    assert "def total" not in res.content and not res.truncated


@pytest.mark.parametrize("end_line", [None, 500])
def test_read_file_pages_large_file(jail, repo, end_line):
    (repo / "long.py").write_text("\n".join(f"x{i} = {i}" for i in range(1, 501)) + "\n")
    tool = ReadFile(jail)
    res = tool.run(tool.input_model(path="long.py", end_line=end_line))
    assert res.truncated and "dòng 1-400/500" in res.content
    assert "start_line=401" in res.content
    nxt = tool.run(tool.input_model(path="long.py", start_line=401))
    assert not nxt.truncated and "dòng 401-500/500" in nxt.content
    assert "  401\tx401 = 401" in nxt.content


def test_read_file_extends_cut_function_and_hints_long_function(jail, repo):
    # Function spans lines 5..25; requesting end_line=15 extends to line 25
    short_fn = (
        "# header\n" * 4
        + "def compute(x):\n"
        + "".join(f"    x += {i}\n" for i in range(1, 20))
        + "    return x\n"
        + "AFTER = 1\n"
    )
    (repo / "short_fn.py").write_text(short_fn, encoding="utf-8")
    tool = ReadFile(jail)
    res = tool.run(tool.input_model(path="short_fn.py", start_line=1, end_line=15))
    assert res.ok and not res.truncated
    assert "dòng 1-25/26" in res.content and "return x" in res.content and "AFTER" not in res.content

    # Function longer than MAX_READ_LINES (400) emits continuation hint with function name and end line
    long_fn = "def main():\n" + "".join(f"    v = {i}\n" for i in range(1, 450)) + "    return v\n"
    (repo / "long_fn.py").write_text(long_fn, encoding="utf-8")
    long_res = tool.run(tool.input_model(path="long_fn.py"))
    assert long_res.ok and long_res.truncated
    assert "dòng 1-400/451" in long_res.content
    assert "hàm `main` còn tiếp tới L451; gọi lại với start_line=401" in long_res.content


def test_read_file_errors(jail, repo):
    tool = ReadFile(jail)
    assert "không tồn tại" in tool.run(tool.input_model(path="nope.py")).content
    assert "là thư mục" in tool.run(tool.input_model(path="src")).content
    assert "nhị phân" in tool.run(tool.input_model(path="blob.bin")).content
    assert "vượt cuối" in tool.run(tool.input_model(path="README.md", start_line=99)).content
    backwards = tool.run(tool.input_model(path="README.md", start_line=2, end_line=1))
    assert "end_line" in backwards.content
    (repo / "empty.txt").write_text("")
    assert "file rỗng" in tool.run(tool.input_model(path="empty.txt")).content


def test_read_file_refuses_secrets_and_escapes(jail, tmp_path):
    (tmp_path / "outside.txt").write_text("outside\n")
    tool = ReadFile(jail)
    for bad in (".env", "../outside.txt", "/etc/passwd", ".git/config"):
        res = tool.run(tool.input_model(path=bad))
        assert not res.ok and "SUPERSECRET" not in res.content


def test_read_file_truncates_long_lines(jail, repo):
    (repo / "wide.txt").write_text("a" * 5000 + "\n")
    res = ReadFile(jail).run(ReadFile.input_model(path="wide.txt"))
    assert "dòng đã cắt bớt" in res.content and len(res.content) < 1000


# --- search_code (chạy cả ripgrep lẫn fallback Python) ------------------------------------


@pytest.fixture(params=[True, False], ids=["rg", "python"])
def search(request, jail):
    tool = SearchCode(jail, use_ripgrep=request.param)
    if request.param and tool._rg is None:
        pytest.skip("ripgrep không có trên máy")
    return tool


def test_search_finds_matches_with_path_and_line(search):
    res = search.run(search.input_model(pattern="def apply_discount"))
    assert res.ok
    assert res.content == "src/shop/cart.py:5: def apply_discount(total, pct):"


def test_search_regex_and_glob_and_ignore_case(search):
    res = search.run(search.input_model(pattern="DEF \\w+", ignore_case=True, glob="*.py"))
    lines = res.content.splitlines()
    assert "src/shop/cart.py:1: def total(items):" in lines
    assert "tests/test_cart.py:1: def test_x():" in lines
    assert not any("README" in line for line in lines)


def test_search_literal_mode(search):
    res = search.run(search.input_model(pattern="sum(i.price", literal=True))
    assert "cart.py:2" in res.content


def test_search_scoped_path(search):
    res = search.run(search.input_model(pattern="def ", path="tests"))
    assert res.content.splitlines() == ["tests/test_cart.py:1: def test_x():"]
    one = search.run(search.input_model(pattern="Shop", path="README.md"))
    assert one.content == "README.md:1: # Shop"


def test_search_never_returns_secrets_or_noise(search, repo):
    (repo / "src" / "shop" / "settings.py").write_text("x = 1\n")
    res = search.run(search.input_model(pattern="SUPERSECRET|API_KEY|ref"))
    assert res.content.startswith("Không tìm thấy kết quả")  # .env và .git không bị lộ


def test_search_no_match_and_bad_regex(search):
    assert "Không tìm thấy kết quả" in search.run(search.input_model(pattern="zzzzqqq")).content
    res = search.run(search.input_model(pattern="(unclosed"))
    assert not res.ok and "ERROR" in res.content


def test_search_truncates(search, repo):
    (repo / "many.py").write_text("\n".join("hit = 1" for _ in range(200)) + "\n")
    res = search.run(search.input_model(pattern="hit", max_results=10))
    assert res.truncated
    assert len([ln for ln in res.content.splitlines() if ln.startswith("many.py")]) == 10


def test_search_blocks_escape_and_symlink_leak(search, jail, tmp_path):
    (tmp_path / "outside.txt").write_text("LEAKME\n")
    os.symlink(tmp_path / "outside.txt", jail.root / "link.txt")
    assert not search.run(search.input_model(pattern="LEAKME", path="../")).ok
    assert search.run(search.input_model(pattern="LEAKME")).content.startswith(
        "Không tìm thấy kết quả"
    )


# --- registry ------------------------------------------------------------------------------


def test_read_only_registry_has_only_read_tools(jail):
    reg = read_only_registry(jail)
    assert reg.names == ["list_dir", "read_file", "search_code"]
    assert {s.name for s in reg.specs()} == set(reg.names)
    spec = next(s for s in reg.specs() if s.name == "read_file")
    assert "path" in spec.input_schema["properties"] and "title" not in spec.input_schema


class _Writer(Tool):
    name = "write_file"
    description = "write"
    scope = Scope.WRITE
    input_model = ReadFile.input_model

    def run(self, args):
        raise AssertionError("must never run")


class _Boom(Tool):
    name = "boom"
    description = "explodes"
    scope = Scope.READ
    input_model = ReadFile.input_model

    def run(self, args):
        raise RuntimeError("kaboom")


def test_registry_filters_out_of_scope_tools(jail):
    reg = ToolRegistry([ReadFile(jail), _Writer()], allowed_scopes=[Scope.READ])
    assert reg.names == ["read_file"]
    res = reg.execute("write_file", {"path": "x"})
    assert not res.ok and "tool không tồn tại" in res.content  # y như tool không tồn tại
    full = ToolRegistry([ReadFile(jail), _Writer()], allowed_scopes=[Scope.READ, Scope.WRITE])
    assert full.names == ["read_file", "write_file"]


def test_registry_validates_arguments_and_survives_tool_crash(jail):
    reg = ToolRegistry([ReadFile(jail), _Boom()])
    assert "tham số không hợp lệ" in reg.execute("read_file", {"pth": "x"}).content
    assert (
        "tham số không hợp lệ" in reg.execute("read_file", {"path": "a", "start_line": 0}).content
    )
    assert "JSON object" in reg.execute("read_file", "README.md").content
    res = reg.execute("boom", {"path": "x"})
    assert not res.ok and "kaboom" in res.content


def test_registry_rejects_duplicate_names(jail):
    with pytest.raises(ValueError):
        ToolRegistry([ReadFile(jail), ReadFile(jail)])


def test_tool_result_helpers():
    assert ToolResult.success("x").ok and not ToolResult.error("bad").ok
    assert ToolResult.error("bad").content == "ERROR: bad"



def test_run_tests_accepts_several_targets_in_one_run(tmp_path):
    from harness.sandbox.runner import TestReport
    from harness.tools.test_runner import RunTests, RunTestsArgs

    seen = []

    def runner(**kwargs):
        seen.append(kwargs["targets"])
        return TestReport(exit_code=0)

    tool = RunTests(tmp_path, runner_fn=runner)
    tool.run(RunTestsArgs(target="tests/a.py", targets=["tests/b.py::t", "tests/a.py"]))
    assert seen == [["tests/a.py", "tests/b.py::t"]]
    assert not tool.run(RunTestsArgs(targets=["tests/a.py", "-k x"])).ok
