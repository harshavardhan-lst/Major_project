"""Transport restrictions and bounded JSON intake."""

from ipaddress import ip_address
from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

JSON_BODY_LIMIT = 16 * 1024
MUTATIONS = {"POST", "PUT", "PATCH", "DELETE"}
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def apply_headers(headers, *, production: bool, api_response: bool = True):
    headers["Cache-Control"] = "no-store"
    headers["X-Content-Type-Options"] = "nosniff"
    headers["X-Frame-Options"] = "DENY"
    headers["Referrer-Policy"] = "no-referrer"
    headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    if api_response:
        headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    if production:
        headers["Strict-Transport-Security"] = "max-age=31536000"


def loopback(value: str) -> bool:
    try:
        return ip_address(value).is_loopback
    except ValueError:
        return False


class HttpSecurity:
    def __init__(self, app, settings):
        self.app, self.settings = app, settings
        self.production = settings.security_mode == "production"
        self.host = urlsplit(settings.public_origin).netloc if self.production else None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        path, method = scope["path"], scope["method"]
        host = headers.get("host", "")

        async def secured_send(message):
            if message["type"] == "http.response.start":
                apply_headers(MutableHeaders(scope=message), production=self.production,
                              api_response=path.startswith("/api/"))
            await send(message)

        async def reject(status, code, reason):
            response = JSONResponse({"error": {"code": code, "message": reason}}, status_code=status)
            await response(scope, receive, secured_send)

        if self.production:
            permitted = host == self.host and scope["scheme"] == "https"
        else:
            try:
                parsed = urlsplit("//" + host)
                port = parsed.port
                permitted = (parsed.hostname in LOCAL_HOSTS and not parsed.path and not parsed.username
                             and not parsed.query and not parsed.fragment and port != 0
                             and loopback((scope.get("client") or ("",))[0]))
            except ValueError:
                permitted = False
        if not permitted:
            return await reject(400, "invalid_transport", "Use the configured application origin.")

        if not path.startswith("/api/") or method not in MUTATIONS:
            return await self.app(scope, receive, secured_send)

        origin = headers.get("origin")
        local_same_origin = not self.production and origin == f"{scope['scheme']}://{host}"
        if origin not in self.settings.browser_origins and not local_same_origin:
            auth = scope["app"].state.auth
            await run_in_threadpool(auth.audit_denial, "origin_denied", scope["state"]["request_id"])
            return await reject(403, "origin_denied", "The request origin could not be verified.")
        if path.rstrip("/") == "/api/inspections":
            return await self.app(scope, receive, secured_send)

        size = 0
        content_length = headers.get("content-length")
        if content_length is not None:
            if not content_length.isascii() or not content_length.isdecimal():
                return await reject(400, "invalid_request", "Invalid request length.")
            if len(content_length) > 12 or int(content_length) > JSON_BODY_LIMIT:
                return await reject(413, "body_too_large", "The request body exceeds the allowed size.")

        async def limited_receive():
            nonlocal size
            message = await receive()
            if message["type"] == "http.request":
                size += len(message.get("body", b""))
                if size > JSON_BODY_LIMIT:
                    raise HTTPException(413, "body_too_large")
            return message

        return await self.app(scope, limited_receive, secured_send)
