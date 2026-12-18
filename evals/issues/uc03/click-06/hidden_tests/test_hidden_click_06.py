import click

def test_choice_case_insensitive_returns_original():
    t = click.Choice(["dev", "prod"], case_sensitive=False)
    assert t.convert("PROD", None, None) == "prod"
    assert t.convert("Dev", None, None) == "dev"
