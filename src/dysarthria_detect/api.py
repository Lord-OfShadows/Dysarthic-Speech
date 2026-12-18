"""FastAPI service.

Run with ``dysarthria-detect serve --model <folder-or-repo>`` or
``DYSARTHRIA_MODEL=<folder-or-repo> uvicorn dysarthria_detect.api:app``.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import __version__
from .audio import AudioTooShortError
from .detector import DysarthriaDetector

MAX_UPLOAD_BYTES = int(os.environ.get("DYSARTHRIA_MAX_UPLOAD_MB", "20")) * 1024 * 1024
DISCLAIMER = "Research prototype. Not a medical device; do not use for diagnosis."


def create_app(detector: Optional[DysarthriaDetector] = None) -> FastAPI:
    state = {"detector": detector}

    @asynccontextmanager
    async def lifespan(_app):
        if state["detector"] is None:
            model = os.environ.get("DYSARTHRIA_MODEL")
            if not model:
                raise RuntimeError("set DYSARTHRIA_MODEL to an exported model folder or HF repo id")
            state["detector"] = DysarthriaDetector.from_pretrained(model)
        yield

    app = FastAPI(title="Dysarthria Detection API", version=__version__,
                  description=DISCLAIMER, lifespan=lifespan)

    @app.get("/health")
    def health():
        det = state["detector"]
        return {"status": "ok" if det else "loading", "version": __version__,
                "config": det.config.__dict__ if det else None}

    @app.post("/predict")
    async def predict(
        file: UploadFile = File(..., description="WAV/FLAC/OGG/MP3 speech recording"),
        long_audio: str = Query("truncate", pattern="^(truncate|windows)$"),
    ):
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data:
            raise HTTPException(400, "empty file")
        suffix = Path(file.filename or "").suffix[:10] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            pred = await run_in_threadpool(state["detector"].predict, tmp_path, long_audio=long_audio)
        except AudioTooShortError as e:
            raise HTTPException(422, str(e))
        except Exception as e:  # undecodable audio etc.
            raise HTTPException(400, f"could not process audio: {type(e).__name__}")
        finally:
            os.unlink(tmp_path)
        return {**pred.to_dict(), "disclaimer": DISCLAIMER}

    return app


def __getattr__(name):
    # Lazily build ``app`` so importing this module doesn't need a model.
    if name == "app":
        return create_app()
    raise AttributeError(name)
