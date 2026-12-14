import asyncio
import unittest

try:
    from prometheus_client import CollectorRegistry, generate_latest
except ModuleNotFoundError:
    CollectorRegistry = None

from app.classification_batcher import ClassificationBatcher


@unittest.skipIf(CollectorRegistry is None, "prometheus_client is required for metric tests")
class ClassificationMetricsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from app.classification_metrics import ClassificationMetrics

        self.registry = CollectorRegistry()
        self.metrics = ClassificationMetrics(["Agreement or support", "Anger or rant"], self.registry)
        self.batchers = []

    async def asyncTearDown(self):
        for batcher in self.batchers:
            await batcher.stop()

    def value(self, name, labels=None):
        return self.registry.get_sample_value(name, labels or {})

    def make_batcher(self, predict, **kwargs):
        batcher = ClassificationBatcher(predict, metrics=self.metrics, **kwargs)
        self.batchers.append(batcher)
        return batcher

    async def test_success_counts_comments_batches_labels_and_histograms(self):
        async def predict(comments):
            return [{"comment": comment, "label": "Agreement or support", "score": 0.9} for comment in comments]

        batcher = self.make_batcher(predict, window_ms=10000, max_batch_size=3)
        await asyncio.wait_for(asyncio.gather(*(batcher.submit(str(i)) for i in range(3))), timeout=2)
        self.assertEqual(self.value("comments_classified_total"), 3)
        self.assertEqual(self.value("batches_processed_total"), 1)
        self.assertEqual(self.value("comments_classified_by_label_total", {"label": "Agreement or support"}), 3)
        self.assertEqual(self.value("comments_classified_by_label_total", {"label": "Anger or rant"}), 0)
        self.assertEqual(self.value("batch_size_count"), 1)
        self.assertEqual(self.value("batch_size_sum"), 3)
        self.assertEqual(self.value("batch_inference_duration_seconds_count"), 1)
        self.assertEqual(self.value("batch_wait_time_seconds_count"), 3)
        self.assertEqual(self.value("microbatch_queue_size"), 0)
        exported = generate_latest(self.registry).decode()
        self.assertIn("# TYPE comments_classified_total counter", exported)
        self.assertIn("# TYPE batch_size histogram", exported)

    async def test_failed_inference_is_timed_but_not_counted_as_success(self):
        async def predict(comments):
            raise RuntimeError("Inference failed")

        batcher = self.make_batcher(predict, window_ms=0, max_batch_size=1)
        with self.assertLogs("uvicorn.error", level="ERROR"):
            outcomes = await asyncio.wait_for(
                asyncio.gather(batcher.submit("Fail"), return_exceptions=True), timeout=2
            )
        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertEqual(self.value("comments_classified_total"), 0)
        self.assertEqual(self.value("batches_processed_total"), 0)
        self.assertEqual(self.value("batch_inference_duration_seconds_count"), 1)
        self.assertEqual(self.value("batch_wait_time_seconds_count"), 1)

    async def test_queue_gauge_excludes_inflight_batch_and_rejected_request(self):
        entered = asyncio.Event()
        release = asyncio.Event()

        async def predict(comments):
            entered.set()
            await release.wait()
            return [{"comment": comment, "label": "Agreement or support", "score": 0.9} for comment in comments]

        batcher = self.make_batcher(predict, window_ms=0, max_batch_size=1, max_queue_size=1)
        first = asyncio.create_task(batcher.submit("In inference"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        self.assertEqual(self.value("microbatch_queue_size"), 0)
        second = asyncio.create_task(batcher.submit("Queued"))
        await asyncio.sleep(0)
        self.assertEqual(self.value("microbatch_queue_size"), 1)
        with self.assertRaises(asyncio.QueueFull):
            await batcher.submit("Rejected")
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=2)
        self.assertEqual(self.value("microbatch_queue_size"), 0)
        self.assertEqual(self.value("comments_classified_total"), 2)
        self.assertEqual(self.value("batch_wait_time_seconds_count"), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
