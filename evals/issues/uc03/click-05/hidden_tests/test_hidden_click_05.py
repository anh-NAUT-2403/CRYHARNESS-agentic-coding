import click
from click.testing import CliRunner

def test_arguments_after_variadic_keep_order():
    seen = {}

    @click.command()
    @click.argument("src", nargs=-1)
    @click.argument("first")
    @click.argument("second")
    def cli(src, first, second):
        seen.update(src=src, first=first, second=second)

    result = CliRunner().invoke(cli, ["a", "b", "c", "x", "y"])
    assert result.exit_code == 0
    assert seen == {"src": ("a", "b", "c"), "first": "x", "second": "y"}
