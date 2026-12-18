from greeting_cli import format_greeting
from greetings import greet_user


def test_greeting_uses_persisted_punctuation_convention():
    assert greet_user("Ada") == "Hello, Ada!"
    assert format_greeting([" Grace "]) == "Hello, Grace!"
