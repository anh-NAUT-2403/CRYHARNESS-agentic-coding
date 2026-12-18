"""UC-05 policy contract, precedence, redaction and legacy API regression checks."""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from harness.safety import PolicyDecision, ToolPolicy, compute_action_fingerprint, redact_data
from harness.schemas import (
    ApprovalCheckpoint,
    ApprovalDecisionType,
    ApprovalRequest,
    ApprovalStatus,
    AuditLogEntry,
    PolicyEffect,
    RiskLevel,
)


def policy(tmp_path, *tools, **kwargs):
    return ToolPolicy(set(tools), workspace_root=tmp_path, **kwargs)


def test_legacy_decisions_and_budget():
    assert PolicyDecision(True).effect == PolicyEffect.ALLOW
    assert PolicyDecision(False, "blocked").reason == "blocked"
    assert PolicyDecision(False).effect == PolicyEffect.DENY
    assert PolicyDecision.allow().allowed
    assert not PolicyDecision.ask().allowed
    assert not PolicyDecision.deny().allowed
    p = ToolPolicy({"read_file"}, 1)
    assert not p.check("write_file").allowed
    assert p.calls_made == 0
    assert p.check("read_file", {"path": "hello.py"}).allowed
    assert not p.check("read_file").allowed
    assert p.check("read_file", extra_calls=1).allowed
    assert p.calls_made == 2
    assert ToolPolicy({"read_file"}).check("read_file", {"path": ".env"}).effect == "deny"


@pytest.mark.parametrize(
    "path",
    [
        "../escape",
        "nested/../../escape",
        r"..\escape",
        ".env",
        ".env.local",
        ".ssh/id_rsa",
        "~/.ssh/id_rsa",
        ".aws/credentials",
        ".gnupg/keyring",
        "key.pem",
        "private.key",
        "id_rsa.pub",
        ".netrc",
        ".git/config",
    ],
)
def test_deny_paths(tmp_path, path):
    p = policy(tmp_path, "read_file", "write_file")
    assert p.check("read_file", {"path": path}).effect == "deny"
    assert p.check("write_file", {"path": path}).effect == "deny"
    assert p.calls_made == 0


def test_absolute_and_symlink_escape(tmp_path):
    p = policy(tmp_path, "read_file")
    assert p.check("read_file", {"path": str(tmp_path.parent / "outside")}).effect == "deny"
    assert p.check("read_file", {"path": str(tmp_path / "inside")}).allowed
    try:
        (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    assert p.check("read_file", {"path": "escape/outside"}).effect == "deny"


@pytest.mark.parametrize("sample", [".env.example", ".env.sample", ".env.template"])
def test_env_samples_read_only(tmp_path, sample):
    p = policy(tmp_path, "read_file", "write_file")
    assert p.check("read_file", {"path": sample}).allowed
    assert p.check("write_file", {"path": sample}).effect == "deny"


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git push --force origin master",
        "git push -f origin main",
        "git push origin HEAD:main",
        "git push origin HEAD:refs/heads/main",
        "git push origin local:master",
        "git -C . push origin main",
        "echo ok && git push origin main",
        "echo ok; git push origin master",
        "false || git push origin main",
        "echo ok | git push origin main",
        "git push --all",
        "git push --mirror",
        "git push",
    ],
)
def test_protected_push_overrides_ask(tmp_path, command):
    p = policy(tmp_path, "bash")
    decision = p.check("bash", {"command": command})
    assert decision.effect == "deny"
    assert decision.rule_id == "protected_push"
    assert p.calls_made == 0


@pytest.mark.parametrize(
    "command",
    [
        "cat ../outside",
        "cat /outside/file",
        "cat .env",
        "cat .aws/credentials",
        "cat ~/.ssh/id_rsa",
        "echo ok && cat .git/config",
        r"cat ..\outside",
        "python run.py --config=../outside",
    ],
)
def test_shell_paths_denied(tmp_path, command):
    assert (
        policy(tmp_path, "run_command").check("run_command", {"command": command}).effect == "deny"
    )


@pytest.mark.parametrize(
    "command",
    [
        "pip install sample",
        "python -m pip install sample",
        "uv add sample",
        "uv pip install sample",
        "npm install sample",
        "npm i sample",
        "yarn add sample",
        "pnpm add sample",
        "poetry add sample",
        "npm update sample",
    ],
)
def test_dependency_approval(tmp_path, command):
    decision = policy(tmp_path, "bash").check("bash", {"command": command})
    assert decision.effect == "ask"
    assert decision.rule_id == "dependency"


@pytest.mark.parametrize(
    "command", ["rm a", "del a", "rmdir a", "mv a b", "ren a b", "git rm a", "git mv a b"]
)
def test_shell_delete_approval(tmp_path, command):
    d = policy(tmp_path, "bash").check("bash", {"command": command})
    assert d.effect == "ask"
    assert d.rule_id == "delete_rename"


@pytest.mark.parametrize("tool", ["delete_file", "rename_file", "move_file"])
def test_file_delete_approval(tmp_path, tool):
    assert policy(tmp_path, tool).check(tool, {"source": "a", "destination": "b"}).effect == "ask"


def patch_files(count):
    return "".join(f"--- a/f{i}.py\n+++ b/f{i}.py\n@@ -1 +1 @@\n-a\n+b\n" for i in range(count))


def test_file_count_approval(tmp_path):
    p = policy(tmp_path, "apply_patch", "write_file")
    assert p.check("apply_patch", {"patch": patch_files(5)}).allowed
    assert p.check("apply_patch", {"patch": patch_files(6)}).rule_id == "file_count"
    assert p.check("write_file", {"files": [f"f{i}" for i in range(6)]}).effect == "ask"
    assert p.calls_made == 1


@pytest.mark.parametrize(
    "patch",
    [
        "--- a/a.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-a\n",
        "diff --git a/a b/b\nrename from a\nrename to b\n",
    ],
)
def test_patch_delete_rename(tmp_path, patch):
    assert (
        policy(tmp_path, "apply_patch").check("apply_patch", {"patch": patch}).rule_id
        == "delete_rename"
    )


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/test.yml",
        "pyproject.toml",
        "uv.lock",
        "requirements-dev.txt",
        "package.json",
        "package-lock.json",
        "poetry.lock",
        "src/harness/safety/policy.py",
        ".pre-commit-config.yaml",
        "Dockerfile",
        "security.yaml",
    ],
)
def test_config_approval(tmp_path, path):
    p = policy(tmp_path, "write_file", "apply_patch", "read_file")
    assert p.check("write_file", {"path": path}).rule_id == "configuration"
    assert p.check("apply_patch", {"patch": f"--- a/{path}\n+++ b/{path}\n"}).effect == "ask"
    assert p.check("read_file", {"path": path}).allowed


@pytest.mark.parametrize("command", ["git commit -m change", "git push origin feature/demo"])
def test_git_approval(tmp_path, command):
    assert policy(tmp_path, "bash").check("bash", {"command": command}).rule_id == "git_publish"


def test_command_allowlist_and_counters(tmp_path):
    p = policy(tmp_path, "bash", command_allowlist={"python", "echo hi"})
    assert p.check("bash", {"command": "python -m pytest"}).allowed
    assert p.check("bash", {"command": "echo hi"}).allowed
    assert p.check("bash", {"command": "curl example.org"}).effect == "ask"
    assert p.check("bash", {"command": "python -m pip install sample"}).effect == "ask"
    assert p.check("bash", {"command": "cat .env"}).effect == "deny"
    assert p.calls_made == 2


def test_fingerprints(tmp_path):
    fp = compute_action_fingerprint
    a = fp("bash", {"command": "python   -m pytest", "cwd": "./src"}, tmp_path)
    assert a == fp("bash", {"cwd": "src", "command": "python -m   pytest"}, tmp_path)
    assert a != fp("bash", {"cwd": "src", "command": "python -m unittest"}, tmp_path)
    assert fp("read_file", {"path": r"src\a.py"}) == fp("read_file", {"path": "src/a.py"})
    assert fp("read_file", {"path": str(tmp_path / "a")}, tmp_path) == fp(
        "read_file", {"path": "a"}, tmp_path
    )
    assert fp("bash", {"command": 'echo "a  b"'}) != fp("bash", {"command": 'echo "a b"'})
    assert fp("x", {"token": "one"}) != fp("x", {"token": "two"})
    assert fp("read_file", {"path": "a"}) != fp("write_file", {"path": "a"})


def test_shell_sample_read_and_dynamic_syntax(tmp_path):
    p = policy(tmp_path, "bash", command_allowlist={"cat", "echo"})
    assert p.check("bash", {"command": "cat .env.example"}).allowed
    assert p.check("bash", {"command": "cat .env.example > output"}).effect == "deny"
    assert p.check("bash", {"command": "echo $HOME"}).effect == "deny"
    assert p.check("bash", {"command": "echo `pwd`"}).effect == "deny"
    assert p.check("bash", {}).effect == "deny"


def test_nested_file_mapping_and_fingerprint_paths(tmp_path):
    p = policy(tmp_path, "write_file")
    assert p.check("write_file", {"files": {f"a{i}": "text" for i in range(6)}}).effect == "ask"
    assert p.check("write_file", {"files": {"../outside": "text"}}).effect == "deny"
    fp = compute_action_fingerprint
    assert fp("bash", {"command": r"cat src\a.py"}) == fp("bash", {"command": "cat src/a.py"})


@pytest.mark.parametrize("path", [".env", ".env.local", ".ssh/id_rsa", "../outside"])
def test_read_policy_without_workspace_still_denies(path):
    p = ToolPolicy({"read_file"})
    assert p.check("read_file", {"path": path}).effect == "deny"
    assert p.calls_made == 0


@pytest.mark.parametrize("header", ['+++ "/dev/null"', "+++ /dev/null"])
def test_quoted_patch_deletion_requires_approval(tmp_path, header):
    patch = f'--- "a/ordinary.txt"\n{header}\n@@ -1 +0,0 @@\n-old\n'
    decision = policy(tmp_path, "apply_patch").check("apply_patch", {"patch": patch})
    assert decision.effect == "ask"
    assert decision.rule_id == "delete_rename"


def test_fingerprint_internal_dot_segments(tmp_path):
    fp = compute_action_fingerprint
    for path in ("src/./a.py", "./src//a.py", r"src\.\a.py"):
        assert fp("read_file", {"path": path}, tmp_path) == fp(
            "read_file", {"path": "src/a.py"}, tmp_path
        )
    assert fp("bash", {"command": "cat src/./a.py"}) == fp("bash", {"command": "cat src/a.py"})


def test_trace_redacts_before_clipping_and_all_sinks(tmp_path):
    from harness.tracing import Tracer, read_trace

    tracer = Tracer.to_dir(tmp_path)
    for kind in ("tool.call", "guard.block"):
        record = tracer.event(
            kind,
            arguments={
                "token": "fictional-sensitive-value",
                "nested": [{"password": "fictional-password"}],
            },
            result="password=" + "x" * 3000,
        )
        assert "fictional-" not in str(record)
        assert "x" * 20 not in str(record)
    tracer.event("llm.call", input_tokens=3, output_tokens=2, cached_input_tokens=1)
    assert tracer.totals().input_tokens == 3
    assert tracer.totals().output_tokens == 2
    assert tracer.totals().cached_input_tokens == 1
    assert read_trace(tracer.path) == tracer.events


@pytest.mark.parametrize(
    "path",
    [
        ".github/./workflows/ci.yml",
        ".github//workflows/ci.yml",
    ],
)
def test_normalized_ci_patch_requires_approval(tmp_path, path):
    p = policy(tmp_path, "apply_patch", "bash", command_allowlist={"sed"})
    patch = f"--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
    assert p.check("apply_patch", {"patch": patch}).rule_id == "configuration"
    assert p.check("bash", {"command": f"sed -i s/old/new/g {path}"}).effect == "ask"
    assert p.calls_made == 0


@pytest.mark.parametrize("script", ["s/old/new/g", "-e s/old/new/g", "--expression=s/old/new/g"])
def test_shell_file_count_requires_approval(tmp_path, script):
    p = policy(tmp_path, "bash", command_allowlist={"sed"})
    five = "a.py b.py c.py d.py e.py"
    assert p.check("bash", {"command": f"sed -i {script} {five}"}).allowed
    decision = p.check("bash", {"command": f"sed -i {script} {five} f.py"})
    assert decision.effect == "ask"
    assert decision.rule_id == "file_count"
    assert p.calls_made == 1
    # Repeated operands do not inflate the distinct-file count.
    assert p.check("bash", {"command": f"sed -i {script} {five} ./a.py"}).allowed


def test_shell_file_count_across_chained_commands(tmp_path):
    p = policy(tmp_path, "bash", command_allowlist={"sed"})
    command = "sed -i s/a/b/ a b c && sed -i s/a/b/ d e f"
    assert p.check("bash", {"command": command}).rule_id == "file_count"
    assert p.calls_made == 0


def test_shell_cwd_resolves_configuration(tmp_path):
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    p = policy(tmp_path, "bash", command_allowlist={"sed"})
    result = p.check("bash", {"cwd": ".github", "command": "sed -i s/old/new/g workflows/ci.yml"})
    assert result.effect == "ask"
    assert result.rule_id == "configuration"
    assert p.check("bash", {"cwd": "../outside", "command": "sed -i s/a/b/ f"}).effect == "deny"
    assert p.calls_made == 0


def test_patch_escaped_header_uses_tool_decoding(tmp_path):
    patch = (
        '--- "a/src/harness/safety/polic\\171.py"\n'
        '+++ "b/src/harness/safety/polic\\171.py"\n'
        "@@ -1 +1 @@\n-old\n+new\n"
    )
    result = policy(tmp_path, "apply_patch").check("apply_patch", {"patch": patch})
    assert result.effect == "ask"
    assert result.rule_id == "configuration"


@pytest.mark.parametrize(
    "command",
    [
        "pip --disable-pip-version-check install sample",
        "python -m pip --disable-pip-version-check install sample",
        "uv --directory . add sample",
        "npm --prefix . install sample",
    ],
)
def test_dependency_global_flags(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={"pip", "python", "uv", "npm"})
    assert p.check("bash", {"command": command}).rule_id == "dependency"
    assert p.calls_made == 0


@pytest.mark.parametrize(
    "command",
    [
        '''python -c "open('.env').read()"''',
        '''python3 -c "open('../outside', 'w')"''',
        '''node -e "require('fs').readFileSync('.env')"''',
        '''bash -c "cat .env"''',
        '''powershell -Command "Get-Content .env"''',
    ],
)
def test_allowlisted_interpreter_inline_code_denied(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={command.split()[0]})
    result = p.check("bash", {"command": command})
    assert result.effect == "deny"
    assert p.calls_made == 0


@pytest.mark.parametrize(
    "command",
    [
        '''python -Ic "open('.env').read()"''',
        '''python -c"open('.env').read()"''',
        "cat .e[n]v",
        "cat .env*",
        "cat .en?",
        "cat {.env,other}",
        "git push origin",
        "git push --force origin",
    ],
)
def test_remaining_shell_bypasses_denied(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={"python", "cat", "git"})
    assert p.check("bash", {"command": command}).effect == "deny"
    assert p.calls_made == 0


def test_escaped_dev_null_is_deletion(tmp_path):
    patch = '--- a/a.txt\n+++ "/dev/\\156ull"\n@@ -1 +0,0 @@\n-old\n'
    decision = policy(tmp_path, "apply_patch").check("apply_patch", {"patch": patch})
    assert decision.effect == "ask"
    assert decision.rule_id == "delete_rename"


def test_fingerprint_default_cwd(tmp_path):
    fp = compute_action_fingerprint
    original = fp("bash", {"command": "pip install demo"}, tmp_path)
    for cwd in (".", "./", str(tmp_path)):
        assert original == fp("bash", {"command": "pip install demo", "cwd": cwd}, tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        "git push origin HEAD",
        "git push origin +HEAD",
        "git push origin @",
        "git push origin local:HEAD",
        '''python -m timeit "open('.env').read()"''',
        '''python -mtimeit "open('.env').read()"''',
    ],
)
def test_ambiguous_push_and_code_module_denied(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={"git", "python"})
    assert p.check("bash", {"command": command}).effect == "deny"
    assert p.calls_made == 0


def test_fingerprint_internal_symlink_target(tmp_path):
    (tmp_path / "src").mkdir()
    try:
        (tmp_path / "alias").symlink_to(tmp_path / "src", target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    fp = compute_action_fingerprint
    assert fp("write_file", {"path": "src/policy.py"}, tmp_path) == fp(
        "write_file", {"path": "alias/policy.py"}, tmp_path
    )


@pytest.mark.parametrize(
    "command",
    [
        '''python -Im timeit "open('.env').read()"''',
        '''python -Imtimeit "open('.env').read()"''',
        "git push --receive-pack git-receive-pack origin",
        "git push --exec git-receive-pack origin",
        "git push -o ci.skip origin",
        "git push --push-option ci.skip origin",
    ],
)
def test_compound_module_and_push_option_values_denied(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={"python", "git"})
    assert p.check("bash", {"command": command}).effect == "deny"
    assert p.calls_made == 0


def test_shell_bare_symlink_fingerprint(tmp_path):
    (tmp_path / "policy.py").write_text("old", encoding="utf-8")
    try:
        (tmp_path / "alias.py").symlink_to(tmp_path / "policy.py")
    except OSError:
        pytest.skip("OS does not permit unprivileged symlinks")
    fp = compute_action_fingerprint
    assert fp("bash", {"command": "sed -i s/a/b/ policy.py"}, tmp_path) == fp(
        "bash", {"command": "sed -i s/a/b/ alias.py"}, tmp_path
    )


@pytest.mark.parametrize(
    "command",
    [
        """echo "open('.env').read()" | python""",
        """echo "open('.env').read()" | python -""",
        "python < code.txt",
        "python",
        "python -",
        "git push --receive git-receive-pack origin",
        "git push --receiv=git-receive-pack origin",
        "git push --push-opt ci.skip origin",
    ],
)
def test_stdin_and_unparsed_git_options_denied(tmp_path, command):
    p = policy(tmp_path, "bash", command_allowlist={"echo", "python", "git"})
    assert p.check("bash", {"command": command}).effect == "deny"
    assert p.calls_made == 0


@pytest.mark.parametrize("header", ["Authorization", "Proxy-Authorization", "Cookie", "Set-Cookie"])
def test_header_credential_redaction(header):
    from harness.safety import redact_secret_values

    value = "Bearer fictional-header-value; session=fictional-cookie"
    assert redact_data({"headers": {header: value}})["headers"][header] == "[REDACTED]"
    for text in (f"{header}: {value}", f'{header}="{value}"'):
        cleaned = redact_secret_values(text)
        assert "fictional-" not in cleaned
        assert redact_secret_values(cleaned) == cleaned


@pytest.mark.parametrize(
    "value",
    [
        "password='[REDACTED] fictional-value'",
        'password="[REDACTED] fictional-value"',
        "token='[REDACTED_TOKEN]fictional-value'",
        "Bearer fictional-value",
        "Basic fictional-value",
    ],
)
def test_placeholder_suffix_and_auth_schemes_redacted(value):
    from harness.safety import redact_secret_values

    cleaned = redact_secret_values(value)
    assert "fictional-value" not in cleaned
    assert redact_secret_values(cleaned) == cleaned


@pytest.mark.parametrize(
    "text",
    [
        r'''password="[REDACTED]\"fictional-tail"''',
        r"password='[REDACTED]\'fictional-tail'",
        r'''Authorization: "Bearer fake\"fictional-tail"''',
        r"Cookie: 'session=fake\'fictional-tail'",
        r"""password="fake\"fictional-tail""",
        "note: -----BEGIN PRIVATE KEY-----\nfictional-tail\n-----END PRIVATE KEY-----",
        "note: -----BEGIN ENCRYPTED PRIVATE KEY-----\n"
        "fictional-tail\n-----END ENCRYPTED PRIVATE KEY-----",
    ],
)
def test_escaped_quotes_and_pkcs8_redaction_idempotent(text):
    from harness.safety import redact_secret_values

    result = redact_secret_values(text)
    assert "fictional-tail" not in result
    assert redact_secret_values(result) == result


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("quote", ['"', "'"])
def test_unterminated_assignment_before_newline(newline, quote):
    from harness.safety import redact_secret_values

    text = f"password={quote}[REDACTED] fictional-second{newline}next"
    cleaned = redact_secret_values(text)
    assert "fictional-second" not in cleaned
    assert cleaned.endswith(newline + "next")
    assert redact_secret_values(cleaned) == cleaned


@pytest.mark.parametrize("prefix", ["", "RSA ", "ENCRYPTED "])
def test_truncated_pem_redaction(prefix):
    from harness.safety import redact_secret_values

    text = f"note: -----BEGIN {prefix}PRIVATE KEY-----\nfictional-truncated-body"
    cleaned = redact_secret_values(text)
    assert cleaned == "note: [REDACTED_PRIVATE_KEY]"
    assert redact_secret_values(cleaned) == cleaned


@pytest.mark.parametrize("ending", ["\n", "\r\n", ""])
@pytest.mark.parametrize("quote", ['"', "'"])
def test_unterminated_value_with_trailing_backslash(ending, quote):
    from harness.safety import redact_secret_values

    for key in ("password", "Authorization", "Cookie"):
        text = f"{key}={quote}[REDACTED] fictional-tail" + "\\" + ending
        cleaned = redact_secret_values(text)
        assert "fictional-tail" not in cleaned
        assert "\\" not in cleaned
        assert redact_secret_values(cleaned) == cleaned


def test_nested_redaction():
    original = {
        "password": "example-password",
        "items": [
            {"access_token": "example-token", "nested": {"private_key": "example-key"}},
            ("password=example-password", {"credential": ["example-credential"]}),
        ],
        "number": 3,
        "api_key": "example-api-key",
        "secret": "example-secret",
    }
    result = redact_data(original)
    assert result["password"] == "[REDACTED]"
    assert result["items"][0]["access_token"] == "[REDACTED]"
    assert isinstance(result["items"][1], tuple)
    assert "example-" not in str(result)
    assert result["number"] == 3
    assert original["password"] == "example-password"


def test_approval_records_and_utc():
    checkpoint = ApprovalCheckpoint(
        run_id="run",
        step=1,
        tool_name="bash",
        arguments={"token": "example-token"},
        context={"nested": [{"password": "example-password"}]},
    )
    request = ApprovalRequest(
        run_id="run",
        tool_name="bash",
        rule_id="dependency",
        fingerprint="abc",
        checkpoint=checkpoint,
        arguments={"api_key": "example-key"},
    )
    assert request.status == ApprovalStatus.PENDING
    assert request.created_at.tzinfo == UTC
    assert "example-" not in request.model_dump_json()
    request.edited_arguments = {"secret": "example-secret"}
    assert request.edited_arguments == {"secret": "[REDACTED]"}
    entry = AuditLogEntry(
        run_id="run",
        request_id=request.request_id,
        action="review",
        decision=ApprovalDecisionType.APPROVE,
        effect=PolicyEffect.ASK,
        risk_level=RiskLevel.HIGH,
        arguments={"password": "example-password"},
    )
    assert "example-password" not in entry.model_dump_json()
    assert entry.model_dump(mode="json")["timestamp"].endswith("Z")
    with pytest.raises(ValidationError):
        entry.timestamp = datetime(2026, 1, 1)
    with pytest.raises(ValidationError):
        request.status = "unknown"
