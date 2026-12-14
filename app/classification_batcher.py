"""Collect individual classification requests into timed microbatches."""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass


logger = logging.getLogger("uvicorn.error")


@dataclass
class ClassificationItem:
    comment: str
    future: asyncio.Future


class ClassificationBatcher:
    def __init__(
        self,
        classify_batch: Callable[[list[str]], Awaitable[list[dict]]],
        *,
        window_ms: int | None = None,
        max_batch_size: int | None = None,
        max_queue_size: int | None = None,
    ) -> None:
        self.window_ms = int(os.getenv("BATCH_WINDOW_MS", "200")) if window_ms is None else window_ms
        self.max_batch_size = int(os.getenv("MAX_BATCH_SIZE", "8")) if max_batch_size is None else max_batch_size
        queue_size = int(os.getenv("MAX_QUEUE_SIZE", "128")) if max_queue_size is None else max_queue_size
        if self.window_ms < 0 or self.max_batch_size < 1 or queue_size < 1:
            raise ValueError("Batch window must be nonnegative; batch and queue sizes must be positive")
        self.queue: asyncio.Queue[ClassificationItem] = asyncio.Queue(maxsize=queue_size)
        self._classify_batch = classify_batch
        self._worker: asyncio.Task | None = None

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        while not self.queue.empty():
            item = self.queue.get_nowait()
            item.future.cancel()
            self.queue.task_done()

    async def submit(self, comment: str) -> dict:
        self.start()
        future = asyncio.get_running_loop().create_future()
        # A full queue is reported to the HTTP caller instead of growing indefinitely.
        self.queue.put_nowait(ClassificationItem(comment, future))
        return await future

    async def _run(self) -> None:
        while True:
            batch = [await self.queue.get()]
            try:
                deadline = asyncio.get_running_loop().time() + self.window_ms / 1000
                while len(batch) < self.max_batch_size:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        break
                    try:
                        batch.append(await asyncio.wait_for(self.queue.get(), remaining))
                    except asyncio.TimeoutError:
                        break

                logger.info("Classification microbatch: size=%d", len(batch))
                results = await self._classify_batch([item.comment for item in batch])
                if len(results) != len(batch):
                    raise ValueError("Classifier returned an unexpected number of results")
                for item, result in zip(batch, results, strict=True):
                    if not item.future.done():
                        item.future.set_result(result)
            except asyncio.CancelledError:
                for item in batch:
                    item.future.cancel()
                raise
            except Exception as exc:
                logger.exception("Classification microbatch failed")
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
            finally:
                for _ in batch:
                    self.queue.task_done()
