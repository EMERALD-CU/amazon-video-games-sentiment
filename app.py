"""Backend service sentimen ulasan Video Games (FastAPI) - Kasus B.

    POST /sentiment/predict   (alias: /predict)
    header : x-api-key
    body   : {"title": "(opsional)", "text": "(wajib)"}
    respons: model_name, model_version, label, score, threshold, status

Jalankan (PowerShell):
    $env:API_KEY = "ganti-dengan-kunci-rahasia"
    uvicorn app:app --reload
"""
import hashlib
import json
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import mlflow
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "sentiment_pipeline.joblib"
META_PATH = BASE_DIR / "model" / "metadata.json"

MODEL_NAME = "sentiment-tfidf-logreg"
MAX_INPUT_CHARS = 10_000          # lebih panjang dari ini ditolak (422)
MAX_TITLE, MAX_TEXT = 200, 2000   # pemotongan internal, sama dengan saat training
STAR_TITLE = re.compile(r"^\s*(one|two|three|four|five|[1-5])[\s-]*stars?\.?\s*$", re.I)

# Static security key: dibaca dari environment variable, tidak ditulis di kode
API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError('Set dulu environment variable API_KEY, misalnya: $env:API_KEY = "kunci-rahasia"')

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "sentimen-video-games-predict")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_PATH)                       # load joblib sekali saat start
    state["meta"] = json.loads(META_PATH.read_text())
    state["version"] = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
    if MLFLOW_TRACKING_URI:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    yield


app = FastAPI(title="Sentimen Ulasan Video Games (Case B)", version="1.0", lifespan=lifespan)
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def verify_api_key(key: str | None = Security(api_key_header)) -> None:
    if key is None or not secrets.compare_digest(key.encode(), API_KEY.encode()):
        raise HTTPException(status_code=401, detail="API key salah atau tidak ada (header: x-api-key)")


# ---- Format error seragam: {"status": "error", "message": ...} ----
@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(status_code=exc.status_code,
                        content={"status": "error", "message": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(x) for x in e["loc"] if x != "body"), "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422,
                        content={"status": "error", "message": "input tidak valid", "errors": errors})


# ---- Skema ----
class PredictRequest(BaseModel):
    text: str = Field(..., max_length=MAX_INPUT_CHARS, description="Isi ulasan. WAJIB.")
    title: str | None = Field(None, max_length=MAX_INPUT_CHARS, description="Judul ulasan. Opsional.")

    @field_validator("text")
    @classmethod
    def text_tidak_kosong(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text tidak boleh kosong")
        return v


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    model_version: str
    label: str = Field(..., description="'positive' atau 'negative'")
    score: float = Field(..., description="Peluang ulasan positif (0-1)")
    threshold: float = Field(..., description="Batas peluang: score >= threshold berarti positive")
    status: str = "ok"


# ---- Endpoint ----
@app.get("/")
def root():
    return {"status": "ok", "service": MODEL_NAME, "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_name": MODEL_NAME, "model_version": state.get("version"),
            "model_loaded": "model" in state}

@mlflow.trace(name="sentiment_predict")
def trace_prediction(
    endpoint: str, title: str, text: str, label: str, score: float, model_version: str
) -> dict:
    return {
        "endpoint": endpoint,
        "label": label,
        "score": round(score, 6),
        "model_version": model_version,
    }


def track_prediction(
    endpoint: str, title: str, text: str, label: str, score: float, thr: float, latency_ms: float
) -> None:
    if not MLFLOW_TRACKING_URI:
        return
    try:
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name="predict"):
            mlflow.log_params({
                "endpoint": endpoint,
                "model_name": MODEL_NAME,
                "model_version": state["version"],
                "title": title[:100],
                "text_preview": text[:200],
                "label": label,
            })
            mlflow.log_metrics({
                "score": round(score, 6),
                "threshold": thr,
                "latency_ms": round(latency_ms, 2),
            })
            trace_prediction(
                endpoint=endpoint,
                title=title[:100],
                text=text[:200],
                label=label,
                score=score,
                model_version=state["version"],
            )
    except Exception as exc:
        print(f"[MLflow] gagal tracking: {exc}")


@app.post("/sentiment/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)],
          include_in_schema=False)
def predict(req: PredictRequest, request: Request, background_tasks: BackgroundTasks) -> PredictResponse:
    start = time.perf_counter()
    raw_title = req.title or ""
    title = "" if STAR_TITLE.match(raw_title) else raw_title.strip()[:MAX_TITLE]
    text = req.text.strip()[:MAX_TEXT]
    review = f"{title}. {text}".strip()                            # format sama dengan training

    score = float(state["model"].predict_proba([review])[0, 1])
    thr = float(state["meta"]["threshold_positive"])
    label = "positive" if score >= thr else "negative"
    latency_ms = (time.perf_counter() - start) * 1000

    background_tasks.add_task(
        track_prediction, request.url.path, title, text, label, score, thr, latency_ms
    )
    return PredictResponse(model_name=MODEL_NAME, model_version=state["version"],
                           label=label,
                           score=round(score, 6), threshold=thr)


# Dipakai saat dijalankan langsung (`python app.py`), misalnya di Hugging Face Spaces (port 7860).
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
