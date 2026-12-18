"""Server-sent events and redaction shared by the web workflows."""

import asyncio
import json
from typing import Any

from fastapi.responses import StreamingResponse

from harness.safety import redact_secret_values


async def stream_events(events):
    while True:
        try:
            event = await asyncio.wait_for(events.get(), timeout=10)
        except TimeoutError:
            yield ": keep-alive\n\n"
            continue
        if event is None:
            break
        kind, data = event
        yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_response(events, *, run_id=None):
    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    if run_id is not None:
        headers["X-Run-Id"] = run_id
    return StreamingResponse(stream_events(events), media_type="text/event-stream", headers=headers)


def scrub(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secret_values(value)
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [scrub(item) for item in value]
    return value
