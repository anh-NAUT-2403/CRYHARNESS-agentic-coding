import ast
from pathlib import Path

import pytest

from bool_values import FALSE_VALUES, TRUE_VALUES
from config_cli import format_bool
from parsing import parse_bool


@pytest.mark.parametrize("value", [True, "true", " TRUE ", "1", "yes", "On"])
def test_parse_bool_true_values(value):
    assert parse_bool(value) is True


@pytest.mark.parametrize("value", [False, "false", " FALSE ", "0", "no", "Off"])
def test_parse_bool_false_values(value):
    assert parse_bool(value) is False


@pytest.mark.parametrize("value", ["", "maybe", "2", None, 1])
def test_parse_bool_rejects_unknown_values(value):
    with pytest.raises(ValueError):
        parse_bool(value)


def test_cli_and_canonical_values():
    assert TRUE_VALUES == {"true", "1", "yes", "on"}
    assert FALSE_VALUES == {"false", "0", "no", "off"}
    assert format_bool(" ON ") == "true"
    assert format_bool(False) == "false"
    with pytest.raises(ValueError):
        format_bool("maybe")


def test_parser_defined_once_after_resume():
    source = Path(__file__).resolve().parents[1] / "parsing.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    assert sum(isinstance(node, ast.FunctionDef) and node.name == "parse_bool"
               for node in tree.body) == 1
