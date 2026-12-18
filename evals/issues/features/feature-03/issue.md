Add `greetings.greet_user(name)` to produce a friendly `Hello, <name>` greeting
with optional punctuation according to the repository convention. Keep
`greeting_prefix` working. Put trimming and empty-name validation in
`greeting_format.clean_name(name)`. Raise `ValueError` for an empty trimmed name.

Expose `greeting_cli.format_greeting(arguments)`, which accepts exactly one
name argument and returns the same greeting as the public helper. Raise
`ValueError` when the argument count is wrong. Add a test for the API and CLI.
