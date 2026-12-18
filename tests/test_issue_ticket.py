import pytest
from pydantic import ValidationError

from harness.schemas import IssueInput, IssueTicket, IssueType, Route, TicketDraft, derive_route


def ticket(**over):
    base = dict(
        type="bug",
        priority="P1",
        priority_reason="Làm hỏng đăng nhập",
        affected_files=["src/app.py"],
        reproduction_steps=["Gọi login()"],
        acceptance_criteria=["login() trả về 200"],
        route="fix",
    )
    base.update(over)
    return base


def test_valid_bug_ticket():
    t = IssueTicket(**ticket())
    assert t.type is IssueType.BUG and t.route is Route.FIX and t.warnings == []


def test_valid_ask_user_ticket():
    t = IssueTicket(
        **ticket(
            type="bug",
            affected_files=[],
            reproduction_steps=[],
            missing_info=["Chạy chậm ở màn hình nào?"],
            clarifying_questions=["Bạn thấy chậm ở thao tác nào, với bao nhiêu dữ liệu?"],
            route="ask_user",
        )
    )
    assert t.route is Route.ASK_USER


@pytest.mark.parametrize(
    "issue_type,route",
    [
        ("bug", "fix"),
        ("feature", "implement"),
        ("refactor", "implement"),
        ("docs", "implement"),
        ("question", "answer"),
        ("invalid", "reject"),
    ],
)
def test_derive_route_table(issue_type, route):
    assert derive_route(IssueType(issue_type), []) == Route(route)
    assert derive_route(IssueType(issue_type), ["thiếu"]) == Route.ASK_USER
    IssueTicket(**ticket(type=issue_type, route=route, summary="s"))  # khớp bảng -> hợp lệ


def test_route_must_match_derivation():
    with pytest.raises(ValidationError, match="route"):
        IssueTicket(**ticket(type="bug", route="implement"))


def test_missing_info_forces_ask_user():
    with pytest.raises(ValidationError, match="route"):
        IssueTicket(**ticket(missing_info=["thiếu log"], clarifying_questions=["Log đâu?"]))


def test_missing_info_needs_questions():
    with pytest.raises(ValidationError, match="clarifying_questions"):
        IssueTicket(**ticket(missing_info=["thiếu log"], route="ask_user"))


def test_needs_acceptance_criteria():
    with pytest.raises(ValidationError, match="tiêu chí"):
        IssueTicket(**ticket(acceptance_criteria=[]))
    with pytest.raises(ValidationError):
        IssueTicket(**ticket(acceptance_criteria=["   "]))


def test_affected_files_limits():
    six = [f"f{i}.py" for i in range(6)]
    with pytest.raises(ValidationError, match="tối đa 5"):
        IssueTicket(**ticket(affected_files=six))
    with pytest.raises(ValidationError, match="trùng"):
        IssueTicket(**ticket(affected_files=["a.py", "a.py"]))


@pytest.mark.parametrize("path", ["/etc/passwd", "../secret.py", "a/../../b.py"])
def test_affected_files_must_be_relative_and_inside_repo(path):
    with pytest.raises(ValidationError, match="tương đối"):
        IssueTicket(**ticket(affected_files=[path]))


def test_unknown_fields_and_bad_enums_rejected():
    with pytest.raises(ValidationError):
        IssueTicket(**ticket(severity="high"))
    with pytest.raises(ValidationError):
        IssueTicket(**ticket(priority="P9"))
    with pytest.raises(ValidationError):
        IssueTicket(**ticket(type="chore"))


def test_json_roundtrip_and_json_schema():
    t = IssueTicket(**ticket())
    assert IssueTicket.model_validate_json(t.model_dump_json()) == t
    assert "acceptance_criteria" in IssueTicket.model_json_schema()["properties"]


# --- invalid cần summary; TicketDraft; IssueInput -------------------------------------------


def test_invalid_requires_summary():
    with pytest.raises(ValidationError, match="summary"):
        IssueTicket(**ticket(type="invalid", route="reject"))
    with pytest.raises(ValidationError, match="summary"):
        IssueTicket(**ticket(type="invalid", route="reject", summary="   "))
    t = IssueTicket(**ticket(type="invalid", route="reject", summary="Không liên quan tới code"))
    assert t.summary == "Không liên quan tới code"


def draft_fields(**over):
    base = ticket(**over)
    base.pop("route")
    return base


def test_draft_has_no_route_or_warnings():
    d = TicketDraft(**draft_fields())
    assert not hasattr(d, "route") and not hasattr(d, "warnings")
    with pytest.raises(ValidationError):
        TicketDraft(**draft_fields(), route="fix")


def test_draft_applies_same_field_rules():
    with pytest.raises(ValidationError, match="tối đa 5"):
        TicketDraft(**draft_fields(affected_files=[f"f{i}.py" for i in range(6)]))
    with pytest.raises(ValidationError, match="clarifying_questions"):
        TicketDraft(**draft_fields(missing_info=["x"]))


def test_to_ticket_derives_route_and_overrides_files():
    d = TicketDraft(**draft_fields(affected_files=["a.py", "ghost.py"]))
    t = d.to_ticket(affected_files=["a.py"], warnings=["dropped ghost.py"])
    assert t.route is Route.FIX and t.affected_files == ["a.py"]
    assert t.warnings == ["dropped ghost.py"]
    asking = TicketDraft(
        **draft_fields(missing_info=["log"], clarifying_questions=["Log đâu?"], affected_files=[])
    ).to_ticket()
    assert asking.route is Route.ASK_USER


def test_issue_input():
    assert IssueInput(title="  App chậm ", body="x").title == "App chậm"
    assert IssueInput(title="t").body == ""
    with pytest.raises(ValidationError):
        IssueInput(title="  ")

