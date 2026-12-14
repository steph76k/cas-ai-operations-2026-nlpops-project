"""Prometheus metrics for comment classification."""

from prometheus_client import REGISTRY, Counter, Gauge, Histogram


class ClassificationMetrics:
    def __init__(self, labels, registry=REGISTRY):
        self.comments = Counter(
            "comments_classified_total", "Successfully classified comments", registry=registry
        )
        self.batches = Counter(
            "batches_processed_total", "Successfully processed classification microbatches", registry=registry
        )
        self.batch_size = Histogram(
            "batch_size", "Comments per attempted classification microbatch",
            buckets=(1, 2, 4, 8, 16, 32, 64, 128), registry=registry,
        )
        self.inference_duration = Histogram(
            "batch_inference_duration_seconds", "Classification pipeline duration including initial model loading",
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300), registry=registry,
        )
        self.wait_time = Histogram(
            "batch_wait_time_seconds", "Time from enqueueing a comment until its batch starts inference",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120), registry=registry,
        )
        self.queue_size = Gauge(
            "microbatch_queue_size", "Comments queued, excluding the batch being collected or inferred",
            registry=registry,
        )
        self.by_label = Counter(
            "comments_classified_by_label_total", "Successfully classified comments by predicted label",
            ["label"], registry=registry,
        )
        for label in labels:
            self.by_label.labels(label=label)

    def record_success(self, results):
        self.batches.inc()
        self.comments.inc(len(results))
        for result in results:
            self.by_label.labels(label=result["label"]).inc()
