"""Google OpenID Connect authorization-code flow for application sessions."""

from base64 import urlsafe_b64encode
from hashlib import sha256
import re
from secrets import compare_digest, token_urlsafe
from time import time
from urllib.parse import urlencode

from fastapi import APIRouter, Request, Response
from fastapi.responses import RedirectResponse
import httpx
import jwt

from .auth import session_digest
from .auth_routes import browser_session
from .auth_schemas import EMAIL_PATTERN
from .service import ApiError

google_router = APIRouter(prefix="/api/auth/google")
CALLBACK = "/api/auth/google/callback"
AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN = "https://oauth2.googleapis.com/token"
GOOGLE_KEYS = jwt.PyJWKClient("https://www.googleapis.com/oauth2/v3/certs", timeout=8)
ATTEMPT_SECONDS = 600
OPAQUE_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")


def browser_cookie(settings):
    return "__Host-bridge_google" if settings.security_mode == "production" else "bridge_google"


def hash_token(value):
    return sha256(value.encode("ascii")).hexdigest()


def verify_identity(settings, code, attempt):
    """Exchange the one-time code and verify the returned Google identity."""
    reply = httpx.post(TOKEN, data={
        "code": code, "grant_type": "authorization_code",
        "client_id": settings.google_client_id, "client_secret": settings.google_client_secret.get_secret_value(),
        "redirect_uri": settings.google_origin + CALLBACK, "code_verifier": attempt["verifier"],
    }, timeout=8)
    reply.raise_for_status()
    token = reply.json()["id_token"]
    if not isinstance(token, str) or len(token) > 16384:
        raise ValueError("Invalid ID token.")
    key = GOOGLE_KEYS.get_signing_key_from_jwt(token)
    claims = jwt.decode(
        token, key, algorithms=["RS256"], audience=settings.google_client_id,
        issuer=("https://accounts.google.com", "accounts.google.com"),
        options={"require": ["exp", "iat", "iss", "aud", "sub", "nonce", "email", "email_verified"], "strict_aud": True},
    )
    nonce, subject, email = claims["nonce"], claims["sub"], claims["email"]
    if (not isinstance(nonce, str) or not OPAQUE_TOKEN.fullmatch(nonce)
            or not compare_digest(nonce, attempt["nonce"]) or not subject or len(subject) > 255
            or claims["email_verified"] is not True or claims.get("azp", settings.google_client_id) != settings.google_client_id
            or not isinstance(email, str) or len(email) > 254 or not EMAIL_PATTERN.fullmatch(email.lower())):
        raise ValueError("Unverified Google identity.")
    display = claims.get("name")
    name = "".join(char for char in display if char.isprintable()).strip()[:120] if isinstance(display, str) else ""
    return subject, email.lower(), name if len(name) >= 2 else "Google user"


@google_router.get("/availability")
def availability(request: Request):
    settings = request.app.state.auth.settings
    return {"enabled": bool(settings.google_client_id)}


@google_router.post("/start")
def start(request: Request, response: Response):
    auth = request.app.state.auth
    settings = auth.settings
    if not settings.google_client_id:
        raise ApiError(503, "google_unavailable", "Google sign-in needs a configured OAuth client.")
    if request.headers.get("origin") != settings.google_origin:
        raise ApiError(403, "google_origin", "Open BridgeInspect at its configured sign-in address.")
    request_id = request.state.request_id
    auth.limit("google_start_ip", request.client.host, settings.login_limit * 2, request_id)
    auth.limit("google_start_total", "all", settings.login_limit * 16, request_id)
    state, browser, nonce, verifier = (token_urlsafe(32) for _ in range(4))
    auth.accounts.create_google_attempt(hash_token(state), hash_token(browser), nonce, verifier, int(time()) + ATTEMPT_SECONDS)
    response.set_cookie(browser_cookie(settings), browser, max_age=ATTEMPT_SECONDS, httponly=True, samesite="lax",
                        secure=settings.security_mode == "production", path="/")
    challenge = urlsafe_b64encode(sha256(verifier.encode("ascii")).digest()).decode("ascii").rstrip("=")
    query = urlencode({
        "client_id": settings.google_client_id, "redirect_uri": settings.google_origin + CALLBACK,
        "response_type": "code", "scope": "openid email profile", "state": state, "nonce": nonce,
        "code_challenge": challenge, "code_challenge_method": "S256", "prompt": "select_account",
    })
    return {"authorization_url": f"{AUTHORIZE}?{query}"}


@google_router.get("/callback")
def callback(request: Request):
    auth = request.app.state.auth
    settings = auth.settings
    cookie = browser_cookie(settings)
    secure = settings.security_mode == "production"
    request_id = request.state.request_id

    def finish(status):
        response = RedirectResponse("/" if status == "active" else f"/login?google={status}", status_code=303)
        response.delete_cookie(cookie, path="/", secure=secure, httponly=True, samesite="lax")
        return response

    if not settings.google_client_id or str(request.base_url).rstrip("/") != settings.google_origin:
        return finish("unavailable")
    auth.limit("google_callback_ip", request.client.host, settings.login_limit * 3, request_id)
    auth.limit("google_callback_total", "all", settings.login_limit * 24, request_id)
    state = request.query_params.get("state", "")
    browser = request.cookies.get(cookie, "")
    if not OPAQUE_TOKEN.fullmatch(state) or not OPAQUE_TOKEN.fullmatch(browser):
        return finish("expired")
    attempt = auth.accounts.consume_google_attempt(hash_token(state), hash_token(browser))
    if not attempt:
        return finish("expired")
    code = request.query_params.get("code", "")
    if request.query_params.get("error") or not 1 <= len(code) <= 2048:
        return finish("cancelled")
    try:
        identity = verify_identity(settings, code, attempt)
    except (httpx.HTTPError, jwt.PyJWTError, IndexError, KeyError, TypeError, ValueError):
        return finish("failed")
    status, user = auth.accounts.google_account(*identity, request_id)
    if status != "active":
        return finish(status)
    raw, session = auth._session()
    profile = auth.accounts.login(user, session, session_digest(request.cookies.get(settings.cookie_name)), request_id)
    if profile is None:
        return finish("inactive")
    response = finish("active")
    browser_session(response, auth, raw, session, profile)
    return response
