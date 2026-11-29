"""
Request IDs: every request gets one, so a response, an error and a log line can be matched up.
"""
import re
import uuid

from starlette.datastructures import Headers, MutableHeaders

REQUEST_ID_HEADER = "X-Request-ID"
# An ID sent by the caller is kept only if it looks like an ID: short, and letters, digits, dots, dashes, underscores.
# Anything else (very long, spaces, line breaks that could fake log lines) is replaced with a new ID.
SAFE_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def request_id_of(request):
    return getattr(request.state, "request_id", "-")


class RequestIdMiddleware:
    """
    Gives every request an ID: the caller's X-Request-ID if it sent a sensible one, otherwise a new one.
    The ID goes back in the X-Request-ID response header and is kept in request.state.request_id.
    A plain ASGI middleware: Starlette's BaseHTTPMiddleware is simpler to write but slower.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        sent = Headers(scope=scope).get(REQUEST_ID_HEADER, "")
        request_id = sent if SAFE_ID.fullmatch(sent) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_id(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        await self.app(scope, receive, send_with_id)
