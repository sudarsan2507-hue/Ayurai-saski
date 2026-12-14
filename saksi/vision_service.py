"""Isolated VisionPsy2 service so image loading cannot crash the case engine."""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from . import vision_language

app = FastAPI(title="Sākṣī VisionPsy2 helper")


@app.get("/health")
def health() -> dict:
    return {"ready": True, "model_loaded": vision_language._MODEL is not None,
            "model": vision_language.MODEL_DIR.name}


@app.post("/describe")
async def describe(request: Request) -> dict:
    data = await request.body()
    if not data or len(data) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image must be between 1 byte and 12 MiB")
    try:
        return await run_in_threadpool(vision_language.describe, data)
    except Exception as exc:
        raise HTTPException(503, f"VisionPsy2 unavailable: {exc}") from exc
