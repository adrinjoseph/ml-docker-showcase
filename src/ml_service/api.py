import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from ml_service.config import Settings
from ml_service.schemas import IrisIn, IrisOut

INDEX = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = Settings()
    app.state.bundle = joblib.load(s.model_path)
    app.state.metrics = json.loads(s.metrics_path.read_text())
    yield


app = FastAPI(title="ML Docker Showcase", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(INDEX)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model-info")
def model_info(req: Request) -> dict[str, Any]:
    return req.app.state.metrics


@app.post("/predict", response_model=IrisOut)
def predict(x: IrisIn, req: Request) -> IrisOut:
    b = req.app.state.bundle
    p = b["pipe"].predict_proba(np.array([list(x.model_dump().values())]))[0]
    i = int(p.argmax())
    return IrisOut(
        class_id=i,
        label=b["classes"][i],
        probabilities={c: float(v) for c, v in zip(b["classes"], p)},
    )
