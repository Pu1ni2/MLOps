"""
The API: FastAPI routes on top of the model. uvicorn runs it (see the Dockerfile):

    uvicorn penguin_api.main:app --host 0.0.0.0 --port 8000

    POST /v1/predict         one penguin -> its species, the chance of each species, and any warnings (micro-batched)
    POST /v1/predict/batch   up to 1,000 penguins in one request
    GET  /v1/model           the model card: version, training ranges, test scores
    GET  /health             liveness: the API process is up and answering
    GET  /ready              readiness: the model is loaded and the batcher is running (503 until then)
    GET  /metrics            Prometheus metrics
    GET  /docs               interactive documentation, built from schemas.py
"""
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse, RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST

from penguin_api import errors
from penguin_api.batching import BatcherStopped, MicroBatcher
from penguin_api.model import PenguinModel
from penguin_api.observability import Metrics, ObservabilityMiddleware, configure_logging, request_id_of
from penguin_api.schemas import (BATCH_EXAMPLES, PREDICT_EXAMPLES, BatchRequest, BatchResponse, Health, Penguin,
                                 PredictResponse, Problem, Ready)
from penguin_api.settings import Settings

logger = logging.getLogger("penguin_api")

DESCRIPTION = """
Predicts a penguin's species (**Adelie**, **Chinstrap** or **Gentoo**) from its bill and flipper measurements,
body mass, island and sex.

- Impossible values are rejected; unusual ones are answered with a warning. `GET /v1/model` shows the ranges the
  model was trained on.
- Every error has the same shape (RFC 9457 problem details) and names the fields that were wrong.
- Every response carries an **X-Request-ID** header (send your own, or the API makes one), and every prediction
  carries **X-Model-Version**.
"""

TAGS = [
    {"name": "predictions", "description": "Ask the model about one penguin or many"},
    {"name": "model", "description": "About the model that answers"},
    {"name": "health", "description": "For load balancers, container platforms and monitoring"},
]

NOT_READY = {"model": Problem, "description": "The model isn't loaded yet"}
INVALID = {"model": Problem, "description": "Invalid request: errors names each field that broke a rule"}


async def current_model(request: Request):
    """The loaded model, or a 503 error while there is none. Async, so FastAPI doesn't hand it to a worker thread."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, "The model isn't loaded yet: try again in a few seconds.")
    return model


Model = Annotated[PenguinModel, Depends(current_model)]


def prediction(model, penguin, result, metrics):
    """The model's result for one penguin plus its warnings, counted in the metrics."""
    notes = model.warnings(penguin)
    metrics.predictions.labels(result["species"]).inc()
    for note in notes:
        metrics.input_warnings.labels(note["field"], note["kind"]).inc()
    return {**result, "warnings": [note["message"] for note in notes]}


def answer(model, penguin, result, request, response):
    """The response for one penguin: its prediction, the model version and the request ID."""
    response.headers["X-Model-Version"] = model.version
    return PredictResponse(**prediction(model, penguin, result, request.app.state.metrics),
                           model_version=model.version, request_id=request_id_of(request))


def create_app(settings=None):
    settings = settings or Settings()
    configure_logging(settings.log_level)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app):
        # Load the model once, before the first request. If the file doesn't match its card, this raises
        # and the API doesn't start.
        started = time.perf_counter()
        model = PenguinModel.load(settings.model_dir)
        metrics.model_load_seconds.set(time.perf_counter() - started)
        # Every call to the model runs in this one thread, one after another. Threads running the model at the same
        # time are slower, not faster: they take turns on Python's GIL, which the forest releases and re-takes for
        # each of its 300 trees (the load study measures it). The event loop never runs the model itself.
        app.state.model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model")
        app.state.batcher = MicroBatcher(model.predict, app.state.model_thread, settings.max_batch_size,
                                         settings.max_wait_ms,
                                         on_batch=metrics.batch_size.labels("main").observe)
        # The same, but never waiting for more requests: only for the load study's /study/batched-no-wait
        app.state.study_batcher = MicroBatcher(model.predict, app.state.model_thread, settings.max_batch_size, 0,
                                               on_batch=metrics.batch_size.labels("no-wait").observe)
        for batcher in (app.state.batcher, app.state.study_batcher):
            await batcher.start()
        app.state.model = model
        metrics.model_info.labels(model.version).set(1)
        logger.info("Model %s loaded from %s", model.version, settings.model_dir)
        yield
        app.state.model = None
        for batcher in (app.state.batcher, app.state.study_batcher):
            await batcher.stop()
        app.state.model_thread.shutdown()

    app = FastAPI(title="Penguin species API", version="1.0.0", description=DESCRIPTION, openapi_tags=TAGS,
                  lifespan=lifespan)
    app.state.model = None
    app.state.batcher = None
    app.state.metrics = metrics
    app.add_middleware(ObservabilityMiddleware, metrics=metrics)
    errors.install(app)

    @app.post("/v1/predict", tags=["predictions"], responses={422: INVALID, 503: NOT_READY})
    async def predict(penguin: Annotated[Penguin, Body(openapi_examples=PREDICT_EXAMPLES)], model: Model,
                      request: Request, response: Response) -> PredictResponse:
        """The species of one penguin, with the chance of each species."""
        row = penguin.model_dump(mode="json")
        try:
            result = await request.app.state.batcher.submit(row)
        except BatcherStopped:
            raise HTTPException(503, "The API is starting or shutting down: try again in a few seconds.") from None
        return answer(model, row, result, request, response)

    @app.post("/v1/predict/batch", tags=["predictions"], responses={422: INVALID, 503: NOT_READY})
    async def predict_batch(batch: Annotated[BatchRequest, Body(openapi_examples=BATCH_EXAMPLES)], model: Model,
                            request: Request, response: Response) -> BatchResponse:
        """The species of up to 1,000 penguins, answered with one call to the model."""
        rows = [penguin.model_dump(mode="json") for penguin in batch.penguins]
        results = await asyncio.get_running_loop().run_in_executor(request.app.state.model_thread, model.predict, rows)
        metrics.batch_size.labels("batch-endpoint").observe(len(rows))
        response.headers["X-Model-Version"] = model.version
        return BatchResponse(predictions=[prediction(model, row, result, metrics) for row, result in zip(rows, results)],
                             model_version=model.version, request_id=request_id_of(request))

    @app.get("/v1/model", tags=["model"], responses={503: NOT_READY})
    async def model_card(model: Model) -> dict:
        """The model card: version, SHA-256, classes, training ranges, test scores and library versions."""
        return model.card

    @app.get("/health", tags=["health"])
    async def health() -> Health:
        """Liveness: the API process is up and its event loop is answering."""
        return Health(status="ok")

    @app.get("/ready", tags=["health"], responses={503: NOT_READY})
    async def ready(model: Model, request: Request) -> Ready:
        """Readiness: the model is loaded and the batcher is running, so predictions can be served."""
        if not request.app.state.batcher.running:
            raise HTTPException(503, "The batcher isn't running.")
        return Ready(status="ready", model_version=model.version)

    @app.get("/metrics", tags=["health"], response_class=PlainTextResponse)
    async def prometheus_metrics():
        """Prometheus metrics: requests, latency, predictions per species, input warnings and batch sizes."""
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/docs")

    # Three more ways to compute the same answer as /v1/predict, for the load study (loadtest/study.py) to compare.
    # They are hidden from /docs.

    @app.post("/study/batched-no-wait", include_in_schema=False)
    async def predict_batched_no_wait(penguin: Penguin, model: Model, request: Request,
                                      response: Response) -> PredictResponse:
        """Micro-batched like /v1/predict, but each call takes only the requests already queued (MAX_WAIT_MS = 0)."""
        row = penguin.model_dump(mode="json")
        try:
            result = await request.app.state.study_batcher.submit(row)
        except BatcherStopped:
            raise HTTPException(503, "The API is starting or shutting down: try again in a few seconds.") from None
        return answer(model, row, result, request, response)

    @app.post("/study/original-style", include_in_schema=False)
    async def predict_original_style(penguin: Penguin, model: Model, request: Request,
                                     response: Response) -> PredictResponse:
        """
        Like the original lab: an async endpoint that calls the model directly. The event loop waits for the model,
        so nothing else (other requests, /health) is handled meanwhile. (The original also reloaded the model from
        disk on every request; the study measures that cost separately.)
        """
        row = penguin.model_dump(mode="json")
        [result] = model.predict([row])
        return answer(model, row, result, request, response)

    @app.post("/study/threadpool", include_in_schema=False)
    def predict_threadpool(penguin: Penguin, model: Model, request: Request, response: Response) -> PredictResponse:
        """A plain def endpoint: FastAPI runs it in a worker thread, so the event loop stays free. One call per penguin."""
        row = penguin.model_dump(mode="json")
        [result] = model.predict([row])
        return answer(model, row, result, request, response)

    return app


app = create_app()
