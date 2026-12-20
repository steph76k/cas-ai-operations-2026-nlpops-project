import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import (
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from pydantic import BaseModel, Field

from app.classifier import CANDIDATE_LABELS, classifier
from app.classification_batcher import ClassificationBatcher
from app.classification_metrics import ClassificationMetrics

classification_metrics = ClassificationMetrics(CANDIDATE_LABELS)
classification_batcher = ClassificationBatcher(classifier.classify_batch, metrics=classification_metrics)


@asynccontextmanager
async def lifespan(app: FastAPI):
    classification_batcher.start()
    try:
        yield
    finally:
        await classification_batcher.stop()


app = FastAPI(title="Classifier Lab", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    comment: str = Field(..., min_length=1, pattern=r"\S")


class ClassifyResponse(BaseModel):
    comment: str
    label: str
    score: float = Field(..., ge=0, le=1)


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest):
    try:
        return await classification_batcher.submit(req.comment)
    except asyncio.QueueFull:
        raise HTTPException(status_code=503, detail="Classification queue is full") from None


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return PlainTextResponse(
        generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST
    )
