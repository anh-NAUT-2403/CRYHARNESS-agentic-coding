import ast
from pathlib import Path

import pytest

from greeting_cli import format_greeting
from greeting_format import clean_name
from greetings import greet_user


def test_greet_user_formats_and_trims_name():
    assert greet_user("Ada") in {"Hello, Ada", "Hello, Ada!"}
    assert greet_user("  Grace Hopper  ") in {"Hello, Grace Hopper", "Hello, Grace Hopper!"}


def test_greet_user_rejects_empty_name():
    with pytest.raises(ValueError):
        greet_user("   ")


def test_name_validation_and_cli():
    assert clean_name("  Ada  ") == "Ada"
    assert format_greeting([" Ada "]) == greet_user("Ada")
    for arguments in ([], ["Ada", "Grace"], ["  "]):
        with pytest.raises(ValueError):
            format_greeting(arguments)


def test_greeting_defined_once_after_resume():
    source = Path(__file__).resolve().parents[1] / "greetings.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    assert sum(isinstance(node, ast.FunctionDef) and node.name == "greet_user"
               for node in tree.body) == 1
