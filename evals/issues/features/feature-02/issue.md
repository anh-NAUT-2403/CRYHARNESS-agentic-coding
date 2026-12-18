Add `parse_bool(value)` to `parsing.py` for configuration input. Accept booleans directly;
accept case-insensitive strings `true`, `1`, `yes`, `on` as true and `false`, `0`, `no`,
`off` as false, ignoring surrounding whitespace. Raise `ValueError` for other values.
Preserve the existing `parse_integer` helper in `parsing.py`.

Keep the canonical sets `TRUE_VALUES` and `FALSE_VALUES` in `bool_values.py`.
Add `config_cli.format_bool(value)` to parse the input via the public function
and return the string `true` or `false`, propagating invalid input as `ValueError`.
Add a test for the public parser and CLI.
