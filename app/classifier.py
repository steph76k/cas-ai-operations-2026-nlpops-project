"""English zero-shot comment classification for the project."""

import asyncio
import os
import threading

import torch
from transformers import pipeline


CANDIDATE_LABELS = [
    "Constructive criticism",
    "Agreement or support",
    "Sarcasm or irony",
    "Off-topic",
    "Anger or rant",
    "Conspiracy claims",
]


class CommentClassifier:
    def __init__(self) -> None:
        # Keep CPU usage predictable for local inference.
        torch.set_num_threads(max(1, int(os.getenv("TORCH_NUM_THREADS", "2"))))
        self._pipeline = None
        self._lock = threading.Lock()

    def _classify_batch_sync(self, comments: list[str]) -> list[dict]:
        # Serialize loading and inference to avoid competing CPU jobs.
        with self._lock:
            if self._pipeline is None:
                self._pipeline = pipeline(
                    "zero-shot-classification",
                    model=os.getenv("CLASSIFIER_MODEL_ID", "facebook/bart-large-mnli"),
                    device=os.getenv("MODEL_DEVICE", "cpu"),
                )
            results = self._pipeline(
                comments,
                candidate_labels=CANDIDATE_LABELS,
                hypothesis_template="This comment expresses {}.",
                multi_label=False,
                batch_size=len(comments),
            )
        return [
            {
                "comment": comment,
                "label": result["labels"][0],
                "score": float(result["scores"][0]),
            }
            for comment, result in zip(comments, results, strict=True)
        ]

    async def classify_batch(self, comments: list[str]) -> list[dict]:
        if not comments:
            return []
        return await asyncio.to_thread(self._classify_batch_sync, comments)

    async def classify(self, comment: str) -> dict:
        return (await self.classify_batch([comment]))[0]


classifier = CommentClassifier()
