import click


class Config:
    pass


def test_find_object_missing_in_nested_context_returns_none():
    root = click.Context(click.Group("app"))
    mid = click.Context(click.Group("db"), parent=root)
    leaf = click.Context(click.Command("migrate"), parent=mid)
    assert leaf.find_object(Config) is None


def test_find_object_from_grandparent():
    root = click.Context(click.Group("app"), obj=Config())
    mid = click.Context(click.Group("db"), parent=root)
    leaf = click.Context(click.Command("migrate"), parent=mid)
    assert leaf.find_object(Config) is root.obj
