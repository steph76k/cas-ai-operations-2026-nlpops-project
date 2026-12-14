import asyncio
import unittest

from app.classification_batcher import ClassificationBatcher


class ClassificationBatcherTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.batchers = []

    async def asyncTearDown(self):
        for batcher in self.batchers:
            await batcher.stop()

    async def predict(self, comments):
        self.calls.append(comments)
        return [{"comment": comment, "label": "Agreement or support", "score": 0.9} for comment in comments]

    def make_batcher(self, predict=None, **kwargs):
        batcher = ClassificationBatcher(predict or self.predict, **kwargs)
        self.batchers.append(batcher)
        return batcher

    async def test_partial_batch_waits_for_window_and_preserves_request_mapping(self):
        batcher = self.make_batcher(window_ms=80, max_batch_size=8)
        start = asyncio.get_running_loop().time()
        results = await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(text) for text in ["First comment", "Second comment", "Third comment"])),
            timeout=2,
        )
        self.assertGreaterEqual(asyncio.get_running_loop().time() - start, 0.07)
        self.assertEqual(self.calls, [["First comment", "Second comment", "Third comment"]])
        self.assertEqual([result["comment"] for result in results], self.calls[0])

    async def test_full_batch_runs_before_long_window_expires(self):
        batcher = self.make_batcher(window_ms=10000, max_batch_size=3)
        await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(str(index)) for index in range(3))), timeout=2
        )
        self.assertEqual(self.calls, [["0", "1", "2"]])

    async def test_batch_size_limit_splits_requests(self):
        batcher = self.make_batcher(window_ms=10, max_batch_size=2)
        results = await asyncio.wait_for(
            asyncio.gather(*(batcher.submit(str(index)) for index in range(5))), timeout=2
        )
        self.assertEqual([len(call) for call in self.calls], [2, 2, 1])
        self.assertEqual([result["comment"] for result in results], [str(index) for index in range(5)])

    async def test_worker_recovers_after_inference_failure(self):
        async def predict(comments):
            if comments == ["Fail"]:
                raise RuntimeError("Inference failed")
            return await self.predict(comments)

        batcher = self.make_batcher(predict, window_ms=0, max_batch_size=1)
        with self.assertLogs("uvicorn.error", level="ERROR"):
            outcomes = await asyncio.wait_for(
                asyncio.gather(batcher.submit("Fail"), return_exceptions=True), timeout=2
            )
        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertEqual(str(outcomes[0]), "Inference failed")
        result = await asyncio.wait_for(batcher.submit("Recover"), timeout=2)
        self.assertEqual(result["comment"], "Recover")

    async def test_full_queue_rejects_instead_of_waiting(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def predict(comments):
            entered.set()
            await release.wait()
            return await self.predict(comments)

        batcher = self.make_batcher(predict, window_ms=0, max_batch_size=1, max_queue_size=1)
        first = asyncio.create_task(batcher.submit("In inference"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        second = asyncio.create_task(batcher.submit("In queue"))
        await asyncio.sleep(0)
        with self.assertRaises(asyncio.QueueFull):
            await batcher.submit("Queue overflow")
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=2)

    async def test_shutdown_cancels_pending_request(self):
        batcher = self.make_batcher(window_ms=10000, max_batch_size=8)
        request = asyncio.create_task(batcher.submit("Pending comment"))
        await asyncio.sleep(0)
        await batcher.stop()
        with self.assertRaises(asyncio.CancelledError):
            await request
        self.assertEqual(batcher.queue.qsize(), 0)


if __name__ == "__main__":
    unittest.main()
