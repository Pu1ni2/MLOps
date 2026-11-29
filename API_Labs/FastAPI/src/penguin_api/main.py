"""
The API: FastAPI routes on top of the model. uvicorn runs it (see the Dockerfile):

    uvicorn penguin_api.main:app --host 0.0.0.0 --port 8000

    POST /v1/predict         one penguin -> its species, the chance of each species, and any warnings
    POST /v1/predict/batch   up to 1,000 penguins in one request
    GET  /v1/model           the model card: version, training ranges, test scores
    GET  /health             liveness: the API process is up and answering
    GET  /ready              readiness: the model is loaded, so predictions can be served (503 until then)
    GET  /docs               interactive documentation, built from schemas.py
"""
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse

from penguin_api import errors
from penguin_api.model import PenguinModel
from penguin_api.observability import RequestIdMiddleware, request_id_of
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
    {"name": "health", "description": "For load balancers and container platforms"},
]

NOT_READY = {"model": Problem, "description": "The model isn't loaded yet"}
INVALID = {"model": Problem, "description": "Invalid request: errors names each field that broke a rule"}


def current_model(request: Request):
    """The loaded model, or a 503 error while there is none."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, "The model isn't loaded yet: try again in a few seconds.")
    return model


Model = Annotated[PenguinModel, Depends(current_model)]


def create_app(settings=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        # Load the model once, before the first request. If the file doesn't match its card, this raises
        # and the API doesn't start.
        app.state.model = PenguinModel.load(settings.model_dir)
        logger.info("Model %s loaded from %s", app.state.model.version, settings.model_dir)
        yield
        app.state.model = None

    app = FastAPI(title="Penguin species API", version="1.0.0", description=DESCRIPTION, openapi_tags=TAGS,
                  lifespan=lifespan)
    app.state.model = None
    app.add_middleware(RequestIdMiddleware)
    errors.install(app)

    @app.post("/v1/predict", tags=["predictions"], responses={422: INVALID, 503: NOT_READY})
    async def predict(penguin: Annotated[Penguin, Body(openapi_examples=PREDICT_EXAMPLES)], model: Model,
                      request: Request, response: Response) -> PredictResponse:
        """The species of one penguin, with the chance of each species."""
        row = penguin.model_dump(mode="json")
        [result] = await run_in_threadpool(model.predict, [row])
        response.headers["X-Model-Version"] = model.version
        return PredictResponse(**result, warnings=model.warnings(row), model_version=model.version,
                               request_id=request_id_of(request))

    @app.post("/v1/predict/batch", tags=["predictions"], responses={422: INVALID, 503: NOT_READY})
    async def predict_batch(batch: Annotated[BatchRequest, Body(openapi_examples=BATCH_EXAMPLES)], model: Model,
                            request: Request, response: Response) -> BatchResponse:
        """The species of up to 1,000 penguins, answered with one call to the model."""
        rows = [penguin.model_dump(mode="json") for penguin in batch.penguins]
        results = await run_in_threadpool(model.predict, rows)
        response.headers["X-Model-Version"] = model.version
        return BatchResponse(predictions=[{**result, "warnings": model.warnings(row)} for result, row in zip(results, rows)],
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
    async def ready(model: Model) -> Ready:
        """Readiness: the model is loaded, so predictions can be served."""
        return Ready(status="ready", model_version=model.version)

    @app.get("/", include_in_schema=False)
    async def home():
        return RedirectResponse("/docs")

    return app


app = create_app()
