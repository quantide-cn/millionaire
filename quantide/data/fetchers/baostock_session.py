"""Keep the BaoStock SDK's single global socket under one owner, including retries."""

import socket
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from importlib import import_module
from types import SimpleNamespace

from filelock import FileLock

from quantide.config.paths import temporary_runtime_dir

_LOCAL = threading.local()
MAX_BATCH_QUERIES = 32
MAX_BATCH_SECONDS = 30.0
RESPONSE_TIMEOUT = 30.0


class _SessionSocket:
    """Bound each SDK message, including paginated responses and logout."""

    def __init__(self, family: int, kind: int) -> None:
        self._conn = socket.socket(family, kind)
        self._conn.settimeout(RESPONSE_TIMEOUT)
        self._deadline = 0.0

    def connect(self, address: tuple[str, int]) -> None:
        self._conn.connect(address)

    def send(self, data: bytes) -> int:
        self._deadline = time.monotonic() + RESPONSE_TIMEOUT
        self._conn.settimeout(RESPONSE_TIMEOUT)
        self._conn.sendall(data)
        return len(data)

    def recv(self, size: int) -> bytes:
        # SDK 0.9.4 loops until a delimiter, even on EOF. A per-read timeout
        # alone would still let a partial response hold the sync lock forever.
        try:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("BaoStock response deadline exceeded")
            self._conn.settimeout(remaining)
            block = self._conn.recv(size)
            if not block:
                raise ConnectionError("BaoStock closed an incomplete response")
            return block
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        self._conn.close()


@contextmanager
def sdk_login_socket() -> Iterator[None]:
    """Scope the factory to SDK login under the existing single-session lock."""
    transport = vars(import_module("baostock.util.socketutil"))
    original = transport["socket"]
    # BaoStock constructs the socket internally and exposes no timeout option.
    # Replace only its local module reference, never socket.socket or process defaults.
    transport["socket"] = SimpleNamespace(
        socket=_SessionSocket, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM
    )
    try:
        yield
    finally:
        transport["socket"] = original


def user_socket_lock() -> FileLock:
    """Coordinate CLI and background processes even with separate local profiles."""
    root = temporary_runtime_dir()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    return FileLock(root / "baostock-socket.lock", timeout=60)


def close_sdk_socket() -> None:
    """SDK 0.9.4 can return early on login/logout errors without closing the socket."""
    context = import_module("baostock.common.context")
    socket = getattr(context, "default_socket", None)
    if socket is not None:
        with suppress(OSError):
            socket.close()
        vars(context)["default_socket"] = None


class _Batch:
    def __init__(self) -> None:
        self.stack = ExitStack()
        self.owner: object | None = None
        self.calls = 0
        self.started = 0.0

    def release(self) -> None:
        self.owner = None
        self.stack.close()

    def acquire(self, owner: object, connect: Callable[[], AbstractContextManager[None]]) -> None:
        expired = time.monotonic() - self.started >= MAX_BATCH_SECONDS
        if self.owner is not owner or self.calls >= MAX_BATCH_QUERIES or expired:
            if self.owner is not None:
                self.release()
                # Allow another FileLock waiter a polling interval between batches.
                time.sleep(0.1)
            self.stack.enter_context(connect())
            self.owner = owner
            self.calls = 0
            self.started = time.monotonic()
        self.calls += 1


@contextmanager
def baostock_batch() -> Iterator[None]:
    """Reuse only on this worker, lazily, so other providers never open a BaoStock session."""
    if getattr(_LOCAL, "batch", None) is not None:
        yield
        return
    batch = _LOCAL.batch = _Batch()
    try:
        yield
    finally:
        del _LOCAL.batch
        batch.release()


@contextmanager
def borrow_session(
    owner: object, connect: Callable[[], AbstractContextManager[None]]
) -> Iterator[None]:
    batch: _Batch | None = getattr(_LOCAL, "batch", None)
    if batch is None:
        with connect():
            yield
        return
    batch.acquire(owner, connect)
    try:
        yield
    except BaseException:
        batch.release()
        raise
