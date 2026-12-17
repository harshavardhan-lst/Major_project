"""Password and session policies, independent of HTTP handlers."""

from contextlib import contextmanager
from hashlib import sha256
from math import ceil
from secrets import token_urlsafe
import sqlite3
from threading import BoundedSemaphore, Lock
from time import monotonic, time

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError

from .accounts import AccountStore, GOOGLE_ONLY_PASSWORD, NewSession, Principal
from .service import ApiError

PASSWORDS = PasswordHasher(time_cost=2, memory_cost=19 * 1024, parallelism=1, type=Type.ID)


def session_digest(raw: str | None) -> str | None:
    if raw and len(raw) == 43 and raw.isascii():
        return sha256(raw.encode("ascii")).hexdigest()
    return None


class RateLimiter:
    """Bounded per-process fixed windows. New keys fail closed at capacity."""

    def __init__(self, seconds: int):
        self.seconds = seconds
        self.entries: dict[tuple[str, str], tuple[int, float]] = {}
        self.lock = Lock()
        self.next_cleanup = 0.0

    def take(self, action: str, key: str, limit: int) -> int:
        with self.lock:
            now = monotonic()
            if now >= self.next_cleanup:
                self.entries = {key: value for key, value in self.entries.items() if value[1] > now}
                self.next_cleanup = now + self.seconds
            identity = (action, key)
            prior = self.entries.get(identity)
            if prior is None and len(self.entries) >= 4096:
                return self.seconds
            count, expires = prior if prior and prior[1] > now else (0, now + self.seconds)
            if count >= limit:
                return max(1, ceil(expires - now))
            self.entries[identity] = (count + 1, expires)
            return 0


class AuthService:
    def __init__(self, settings):
        self.settings = settings
        self.accounts = AccountStore(settings.database)
        self.limiter = RateLimiter(settings.rate_window_seconds)
        self.password_slots = BoundedSemaphore(2)
        self.dummy_hash = PASSWORDS.hash(token_urlsafe(32))

    def limit(self, action, key, maximum, request_id, actor_id=None):
        if wait := self.limiter.take(action, key, maximum):
            self.audit_denial("rate_limit_" + action, request_id, actor_id)
            raise ApiError(429, "rate_limited", "Too many requests. Wait before trying again.", retry=wait)

    def audit_denial(self, event, request_id, actor_id=None):
        if not self.limiter.take("audit_denials", event, 60):
            try:
                self.accounts.audit(event, request_id, actor_id=actor_id, outcome="denied")
            except sqlite3.Error:
                # The caller still rejects the request when security storage is unavailable.
                pass

    @contextmanager
    def password_work(self):
        if not self.password_slots.acquire(blocking=False):
            raise ApiError(503, "authentication_busy", "Authentication is busy. Try again shortly.", retry=2)
        try:
            yield
        finally:
            self.password_slots.release()

    @staticmethod
    def _password_matches(encoded, value):
        try:
            return PASSWORDS.verify(encoded, value)
        except (VerificationError, InvalidHashError):
            return False

    def _session(self):
        raw = token_urlsafe(32)
        return raw, NewSession(session_digest(raw), token_urlsafe(32), int(time()) + self.settings.session_seconds)

    def get_session(self, raw: str | None) -> Principal | None:
        digest = session_digest(raw)
        return self.accounts.authenticate(digest) if digest else None

    def register(self, registration, ip, request_id):
        self.limit("register_ip", ip, self.settings.registration_limit, request_id)
        self.limit("register_total", "all", self.settings.registration_limit * 8, request_id)
        with self.password_work():
            encoded = PASSWORDS.hash(registration.password.get_secret_value())
        self.accounts.create(registration, encoded, request_id)

    def login(self, credentials, previous, ip, request_id):
        self.limit("login_ip", ip, self.settings.login_limit * 2, request_id)
        self.limit("login_account", credentials.email, self.settings.login_limit, request_id)
        self.limit("login_total", "all", self.settings.login_limit * 16, request_id)
        user = self.accounts.credentials(credentials.email)
        password_enabled = user is not None and user["password_hash"] != GOOGLE_ONLY_PASSWORD
        with self.password_work():
            valid = self._password_matches(user["password_hash"] if password_enabled else self.dummy_hash, credentials.password.get_secret_value())
        if not valid or not password_enabled or user["status"] != "active":
            self.accounts.audit("login", request_id, outcome="denied")
            raise self.invalid_credentials()
        raw, session = self._session()
        user_profile = self.accounts.login(user, session, session_digest(previous), request_id)
        if user_profile is None:
            raise self.invalid_credentials()
        return raw, session, user_profile

    @staticmethod
    def invalid_credentials():
        return ApiError(401, "invalid_credentials", "Unable to sign in with those credentials.")

    def change_password(self, principal, change, request_id):
        self.limit("password_change", principal.id, self.settings.password_change_limit, request_id, principal.id)
        user = self.accounts.credentials(principal.user.email)
        with self.password_work():
            if not user or not self._password_matches(user["password_hash"], change.current_password.get_secret_value()):
                self.accounts.audit("password_change", request_id, actor_id=principal.id, outcome="denied")
                raise ApiError(403, "invalid_password", "The current password did not match.")
            encoded = PASSWORDS.hash(change.new_password.get_secret_value())
        raw, session = self._session()
        profile = self.accounts.set_password(principal, encoded, session, request_id)
        if not profile:
            raise ApiError(401, "session_required", "Sign in to continue.")
        return raw, session, profile
