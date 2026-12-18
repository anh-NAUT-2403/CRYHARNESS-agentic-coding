Add `clamp(value, minimum, maximum)` to `math_utils.py`, keeping `add` unchanged.

Put the interval rule in `math_bounds.clamp_to_interval(value, minimum, maximum)` so
the public helper and other callers can reuse it. The result must stay within the
inclusive interval. If minimum is greater than maximum, raise `ValueError`.

Expose the feature in `math_cli.format_clamp(arguments)`, which accepts three
numeric strings, calls the public helper, and returns the result as a string.
Use float conversion. Raise `ValueError` for an invalid number or argument count.
Add a test covering the public helper and CLI.
