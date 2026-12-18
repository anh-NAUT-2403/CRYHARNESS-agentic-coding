"""Cooperative cancellation for workflow operations."""

from concurrent.futures import Future, TimeoutError
from threading import Event, Thread
from types import SimpleNamespace


class OperationStopped(Exception):
    """The user stopped the current operation."""


def check_stop(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise OperationStopped()


def stoppable_client(client, stop: Event | None):
    if stop is None:
        return client

    def complete(messages, tools=None):
        check_stop(stop)
        if hasattr(client, "complete_cancellable"):
            return client.complete_cancellable(messages, tools, stop=stop)
        return wait_for_result(lambda: client.complete(messages, tools), stop)

    return SimpleNamespace(complete=complete)


def wait_for_result(work, stop: Event):
    """Discard the result of a synchronous, read-only operation on stop."""
    if stop.is_set():
        raise OperationStopped()
    future = Future()

    def run():
        try:
            future.set_result(work())
        except Exception as exc:
            future.set_exception(exc)

    Thread(target=run, daemon=True).start()
    while not stop.is_set():
        try:
            return future.result(timeout=0.05)
        except TimeoutError:
            if future.done():
                return future.result()
    raise OperationStopped()
