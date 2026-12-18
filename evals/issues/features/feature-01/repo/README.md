# Numeric utilities

These helpers are used by small jobs that keep their dependencies limited to the
Python standard library. Values may come from Python callers or text passed in
by a command adapter. Keep the rules for intervals in the reusable numeric layer
and keep string conversion at the command boundary.

The existing `add` helper supports the first smoke test. Keep it importable
from `math_utils` as the repository gains more helpers. Run tests from the
repository root with `python -m pytest`. Tests should make invalid inputs easy
to distinguish from valid boundary values and should exercise the public entry
points.
