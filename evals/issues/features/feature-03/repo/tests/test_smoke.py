from greetings import greeting_prefix


def test_greeting_prefix_baseline():
    assert greeting_prefix() == "Hello"
