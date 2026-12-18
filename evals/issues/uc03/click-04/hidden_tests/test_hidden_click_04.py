import click
from click.testing import CliRunner

def test_help_line_for_boolean_flag():
    @click.command()
    @click.option("-v", "--verbose/--quiet", default=False)
    def cli(verbose):
        pass

    out = CliRunner().invoke(cli, ["--help"]).output
    assert "-v, --verbose / --quiet" in out

def test_short_name_first():
    @click.command()
    @click.option("--name", "-n")
    def cli(name):
        pass

    assert "-n, --name TEXT" in CliRunner().invoke(cli, ["--help"]).output
