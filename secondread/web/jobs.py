"""Reviews in progress and just finished, held in memory only.

A review outlives the request that started it, because phones drop connections
when the screen locks. The page polls with the review's id, a random token that
is the only way to reach it. A finished report is kept for ``KEEP_SECONDS`` and
then forgotten; nothing is written to disk, and a restart loses everything.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal

from secondread.contracts import ProgressCallback, ProgressEvent
from secondread.web.errors import BadRequest, web_message

log = logging.getLogger(__name__)

KEEP_SECONDS = 3600.0
MAX_RUNNING = 10
MAX_RUNNING_PER_KEY = 2
MAX_KEPT = 200
REVIEW_TIMEOUT_SECONDS = 900.0


@dataclass(frozen=True)
class Rendered:
    """A finished report, as the page shows it and as the person saves it."""

    html: str
    markdown: str


Work = Callable[[ProgressCallback], Awaitable[Rendered]]


@dataclass
class Job:
    """One review. It never holds the keys or the draft."""

    owner: str
    """Hash of the Anthropic key, to limit how many reviews one key runs at once."""
    state: Literal["running", "done", "failed"] = "running"
    percent: float = 0.0
    message: str = "Starting"
    error: str = ""
    result: Rendered | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    def on_progress(self, event: ProgressEvent) -> None:
        self.percent = max(self.percent, event.percent)
        self.message = event.message


class JobStore:
    def __init__(
        self,
        *,
        keep_seconds: float = KEEP_SECONDS,
        max_running: int = MAX_RUNNING,
        max_running_per_key: int = MAX_RUNNING_PER_KEY,
        max_kept: int = MAX_KEPT,
        timeout: float = REVIEW_TIMEOUT_SECONDS,
    ) -> None:
        self._jobs: dict[str, Job] = {}
        self._keep_seconds = keep_seconds
        self._max_running = max_running
        self._max_running_per_key = max_running_per_key
        self._max_kept = max_kept
        self._timeout = timeout

    def check_room(self, key: str) -> None:
        """Raise ``BadRequest`` when ``key``, or the server, has enough running."""
        running = [job for job in self._jobs.values() if job.state == "running"]
        if sum(job.owner == _owner(key) for job in running) >= self._max_running_per_key:
            raise BadRequest(
                f"You already have {self._max_running_per_key} reviews running. "
                "Wait for one to finish."
            )
        if len(running) >= self._max_running:
            raise BadRequest("Too many reviews are running right now. Try again in a few minutes.")

    def start(self, key: str, work: Work) -> str:
        """Run ``work`` in the background and return the review's id."""
        self.check_room(key)
        while len(self._jobs) >= self._max_kept:
            oldest = next((i for i, j in self._jobs.items() if j.state != "running"), None)
            if oldest is None:
                break
            del self._jobs[oldest]
        job_id = secrets.token_urlsafe(32)
        job = Job(owner=_owner(key))
        self._jobs[job_id] = job
        job.task = asyncio.create_task(self._run(job_id, job, work))
        return job_id

    async def _run(self, job_id: str, job: Job, work: Work) -> None:
        try:
            async with asyncio.timeout(self._timeout):
                job.result = await work(job.on_progress)
            job.state = "done"
            log.info("review finished")
        except Exception as exc:
            job.error = web_message(exc)
            job.state = "failed"
            log.info("review failed: %s", type(exc).__name__)
        asyncio.get_running_loop().call_later(self._keep_seconds, self._jobs.pop, job_id, None)

    @property
    def busy(self) -> bool:
        """Whether switching the server off now would lose a review or a report."""
        return bool(self._jobs)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def forget(self, job_id: str) -> None:
        """Stop the review if it is running, and drop its report."""
        job = self._jobs.pop(job_id, None)
        if job is not None and job.task is not None:
            job.task.cancel()

    async def aclose(self) -> None:
        tasks = [job.task for job in self._jobs.values() if job.task is not None]
        for job_id in list(self._jobs):
            self.forget(job_id)
        await asyncio.gather(*tasks, return_exceptions=True)


def _owner(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()
