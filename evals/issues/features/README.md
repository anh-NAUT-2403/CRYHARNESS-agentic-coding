# UC-04 feature evaluation fixtures

Each feature directory contains a public request, a small starter repository and a separate
`hidden_tests/` directory. The UC-04 runner copies only `repo/` into the task workspace. It
copies hidden acceptance tests and the separate memory-behavior test into that workspace
only after the workflow returns success. The ordered edits in `offline_steps.yaml`
provide the scripted FakeLLM responses, with one edit per step.

Do not import these tests from the agent workspace or add `hidden_tests/` to the repo fixture.
The tests are evaluation assets, not context for the implementer.
