"""Session, account management, and authorization dependencies."""

from secrets import compare_digest
import sqlite3
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.concurrency import run_in_threadpool
from src.bridge_inspection.timing import measure

from .accounts import Principal
from .auth_schemas import (
    AccountUpdate, Credentials, LegacyAssignment, LegacyRecord, PasswordChange, Registration,
    SecurityEvent, SessionInfo, UserProfile,
)
from .http_security import MUTATIONS
from .service import ApiError


async def current_user(request: Request) -> Principal:
    auth = request.app.state.auth
    with measure("authentication"):
        try:
            principal = await run_in_threadpool(auth.get_session, request.cookies.get(auth.settings.cookie_name))
        except sqlite3.Error as exc:
            raise ApiError(503, "account_storage_unavailable", "Session verification is temporarily unavailable.") from exc
    if principal is None:
        raise ApiError(401, "session_required", "Sign in to continue.")
    request.state.actor_id = principal.id
    if request.method in MUTATIONS:
        csrf = request.headers.get("x-csrf-token", "")
        if len(csrf) != 43 or not csrf.isascii() or not compare_digest(csrf, principal.csrf_token):
            raise ApiError(403, "csrf_invalid", "The session security token is invalid. Reload and try again.")
    return principal


CurrentUser = Annotated[Principal, Depends(current_user)]


async def engineer(user: CurrentUser) -> Principal:
    if user.user.role != "engineer":
        raise ApiError(403, "role_required", "An engineer account is required.")
    return user


async def administrator(user: CurrentUser) -> Principal:
    if user.user.role != "administrator":
        raise ApiError(403, "role_required", "An administrator account is required.")
    return user


Engineer = Annotated[Principal, Depends(engineer)]
Administrator = Annotated[Principal, Depends(administrator)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
auth_router = APIRouter(prefix="/api/auth")
admin_router = APIRouter(prefix="/api/admin")


def browser_session(response, auth, raw, session, profile):
    response.set_cookie(auth.settings.cookie_name, raw, max_age=auth.settings.session_seconds,
                        secure=auth.settings.security_mode == "production", httponly=True, samesite="lax", path="/")
    return SessionInfo(user=profile, csrf_token=session.csrf_token, expires_at=session.expires_at)


@auth_router.post("/register", status_code=202)
def register(request: Request, registration: Registration):
    request.app.state.auth.register(registration, request.client.host, request.state.request_id)
    return {"message": "If the registration is eligible, an administrator can approve access."}


@auth_router.post("/login", response_model=SessionInfo)
def login(request: Request, response: Response, credentials: Credentials):
    auth = request.app.state.auth
    raw, session, profile = auth.login(
        credentials, request.cookies.get(auth.settings.cookie_name), request.client.host, request.state.request_id,
    )
    return browser_session(response, auth, raw, session, profile)


@auth_router.get("/me", response_model=SessionInfo)
def me(user: CurrentUser):
    return SessionInfo(user=user.user, csrf_token=user.csrf_token, expires_at=user.expires_at)


@auth_router.post("/logout", status_code=204)
def logout(request: Request, response: Response, user: CurrentUser):
    auth = request.app.state.auth
    auth.accounts.logout(user, request.state.request_id)
    response.delete_cookie(auth.settings.cookie_name, path="/", secure=auth.settings.security_mode == "production",
                           httponly=True, samesite="lax")


@auth_router.post("/change-password", response_model=SessionInfo)
def change_password(request: Request, response: Response, change: PasswordChange, user: CurrentUser):
    auth = request.app.state.auth
    return browser_session(response, auth, *auth.change_password(user, change, request.state.request_id))


@admin_router.get("/users", response_model=list[UserProfile])
def list_users(request: Request, _actor: Administrator, limit: Limit = 30, offset: Offset = 0):
    return request.app.state.auth.accounts.users(limit, offset)


@admin_router.patch("/users/{user_id}", response_model=UserProfile)
def update_user(request: Request, user_id: UUID, update: AccountUpdate, actor: Administrator):
    result, user = request.app.state.auth.accounts.update_user(actor, str(user_id), update, request.state.request_id)
    if result == "denied":
        raise ApiError(403, "role_required", "This account change is not permitted.")
    if result == "invalid":
        raise ApiError(422, "invalid_account_change", "An administrator must be activated explicitly.")
    if result == "missing":
        raise ApiError(404, "account_not_found", "The account does not exist.")
    return user


@admin_router.get("/audit", response_model=list[SecurityEvent])
def audit(request: Request, _actor: Administrator, limit: Limit = 30, offset: Offset = 0):
    return request.app.state.auth.accounts.events(limit, offset)


@admin_router.get("/legacy-inspections", response_model=list[LegacyRecord])
def legacy(request: Request, _actor: Administrator, limit: Limit = 30, offset: Offset = 0):
    return request.app.state.auth.accounts.legacy(limit, offset)


@admin_router.post("/legacy-inspections/{inspection_id}/assign", status_code=204)
def assign(request: Request, inspection_id: UUID, assignment: LegacyAssignment, actor: Administrator):
    result = request.app.state.auth.accounts.assign_legacy(
        actor, str(inspection_id), str(assignment.engineer_id), request.state.request_id,
    )
    if result == "denied":
        raise ApiError(403, "role_required", "An active administrator account is required.")
    if result == "invalid":
        raise ApiError(422, "invalid_assignee", "Select an active engineer.")
    if result == "missing":
        raise ApiError(404, "legacy_not_found", "The unassigned inspection does not exist.")
