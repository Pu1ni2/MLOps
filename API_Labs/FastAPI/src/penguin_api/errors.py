"""
One shape for every error the API returns (RFC 9457 "problem details"), sent as application/problem+json:

    {"type": "about:blank", "title": "Unprocessable Content", "status": 422,
     "detail": "...", "request_id": "...", "errors": [{"field": "body_mass_g", "message": "..."}]}

Internal details (exception messages, tracebacks) go to the logs only, never to the caller.
"""
import logging
from http import HTTPStatus

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from penguin_api.observability import REQUEST_ID_HEADER, request_id_of

PROBLEM_JSON = "application/problem+json"
logger = logging.getLogger("penguin_api")


def problem(request, status, detail, errors=None, headers=None):
    request_id = request_id_of(request)
    body = {"type": "about:blank", "title": HTTPStatus(status).phrase, "status": status, "detail": detail,
            "request_id": request_id}
    if errors:
        body["errors"] = errors
    return JSONResponse(body, status_code=status, media_type=PROBLEM_JSON,
                        headers={**(headers or {}), REQUEST_ID_HEADER: request_id})


def field_errors(error):
    """Pydantic's errors as {"field", "message"} pairs. "body" is left out of the field: it's where every field is."""
    found = []
    for item in error.errors():
        location = [str(part) for part in item["loc"]]
        if item["type"] == "json_invalid":
            # The location is a character position in the body, not a field
            reason = item.get("ctx", {}).get("error", "it can't be read")
            found.append({"field": "body", "message": f"Not valid JSON at character {location[-1]}: {reason}"})
            continue
        if location[:1] == ["body"] and len(location) > 1:
            location = location[1:]
        found.append({"field": ".".join(location), "message": item["msg"]})
    return found


def install(app):
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        if any(item["type"] == "json_invalid" for item in error.errors()):
            detail = "The request body isn't valid JSON."
        else:
            detail = "The request doesn't match the API's schema: see errors for each field."
        return problem(request, 422, detail, field_errors(error))

    @app.exception_handler(HTTPException)
    async def http_error(request, error):
        return problem(request, error.status_code, str(error.detail), headers=error.headers)

    @app.exception_handler(Exception)
    async def unexpected_error(request, error):
        logger.exception("Unexpected error while handling request %s", request_id_of(request))
        return problem(request, 500, "Something went wrong on our side. Quote the request ID if you report it.")
