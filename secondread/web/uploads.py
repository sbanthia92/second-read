"""Turn an uploaded file into text, in a separate process with a time limit.

The file comes from anyone on the internet, and a PDF can be built to keep a
parser busy for hours. A worker process can be killed; a thread cannot.
"""

from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path, PurePath

import anyio
import anyio.to_process

from secondread.documents import DOCUMENT_SUFFIXES, UnreadableDocument, read_document

READ_TIMEOUT_SECONDS = 60.0
MAX_WORKER_BYTES = 1_000_000_000

_workers: anyio.CapacityLimiter | None = None


def _read(data: bytes, suffix: str) -> tuple[str, str]:
    """``(text, "")`` or ``("", problem)``. Runs in the worker process."""
    with contextlib.suppress(ImportError, ValueError, OSError):
        import resource  # not on Windows

        resource.setrlimit(resource.RLIMIT_AS, (MAX_WORKER_BYTES, MAX_WORKER_BYTES))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder).resolve() / f"draft{suffix}"
        path.write_bytes(data)
        try:
            return read_document(str(path), allowed=DOCUMENT_SUFFIXES), ""
        except UnreadableDocument as exc:
            return "", str(exc).replace(f": {path}", "").replace(str(path), "the file")
        except MemoryError:
            return "", "it is too complex to read"


async def read_upload(name: str, data: bytes) -> str:
    """The text of an uploaded draft. Raises ``UnreadableDocument``."""
    global _workers
    if _workers is None:
        _workers = anyio.CapacityLimiter(2)
    suffix = PurePath(name.replace("\\", "/")).suffix.lower()
    if not suffix.removeprefix(".").isalnum():
        suffix = ""
    try:
        with anyio.fail_after(READ_TIMEOUT_SECONDS):
            text, problem = await anyio.to_process.run_sync(
                _read, data, suffix[:12], cancellable=True, limiter=_workers
            )
    except (TimeoutError, anyio.BrokenWorkerProcess):
        raise UnreadableDocument("it is too complex to read") from None
    if problem:
        raise UnreadableDocument(problem)
    return text
