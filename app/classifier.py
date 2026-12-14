"""English zero-shot comment classification for the project."""

import asyncio
import os
import threading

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
        self._pipeline = None
        self._lock = threading.Lock()

    def _classify_sync(self, comment: str) -> dict:
        # Serialize loading and inference to avoid competing CPU jobs.
        with self._lock:
            if self._pipeline is None:
                self._pipeline = pipeline(
                    "zero-shot-classification",
                    model=os.getenv("CLASSIFIER_MODEL_ID", "facebook/bart-large-mnli"),
                    device=os.getenv("MODEL_DEVICE", "cpu"),
                )
            result = self._pipeline(
                comment,
                candidate_labels=CANDIDATE_LABELS,
                hypothesis_template="This comment expresses {}.",
                multi_label=False,
            )
        return {
            "comment": comment,
            "label": result["labels"][0],
            "score": float(result["scores"][0]),
        }

    async def classify(self, comment: str) -> dict:
        return await asyncio.to_thread(self._classify_sync, comment)


classifier = CommentClassifier()
