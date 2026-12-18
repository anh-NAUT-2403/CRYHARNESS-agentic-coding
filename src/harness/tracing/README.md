# harness/tracing

`Tracer` ghi event có thứ tự (run_id, seq, ts, kind, ...) ra bộ nhớ và file JSONL.
Các kind: run.start/end, node.start/end, llm.call, tool.call, guard.block, guard.dropped_path,
injection.suspected, submit.invalid/ok, route.taken, agent.error.

