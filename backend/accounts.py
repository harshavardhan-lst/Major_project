"""SQLite accounts, sessions, and audit transactions."""

from dataclasses import dataclass
from pathlib import Path
from time import time
from uuid import uuid4

from .database import database_connection
from .auth_schemas import UserProfile
from src.bridge_inspection.timing import measure

GOOGLE_ONLY_PASSWORD = "!google-only"
USER_FIELDS = "user_id, email, full_name, role, status, created_at, updated_at, last_login_at"


@dataclass(frozen=True)
class Principal:
    user: UserProfile
    auth_version: int
    token_hash: str
    csrf_token: str
    expires_at: int

    @property
    def id(self) -> str:
        return str(self.user.user_id)


@dataclass(frozen=True)
class NewSession:
    token_hash: str
    csrf_token: str
    expires_at: int


def audit_row(connection, event, request_id, *, actor_id=None, target_id=None, inspection_id=None, outcome="success"):
    connection.execute(
        "INSERT INTO security_events(at,event_type,actor_id,target_user_id,inspection_id,outcome,request_id)"
        " VALUES (?,?,?,?,?,?,?)",
        (int(time()), event, actor_id, target_id, inspection_id, outcome, request_id),
    )


class AccountStore:
    def __init__(self, path: Path):
        self.path = path

    def create(self, info, password_hash, request_id, *, role="engineer", status="pending", bootstrap=False):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if bootstrap and db.execute("SELECT 1 FROM users WHERE role='administrator' AND status='active'").fetchone():
                return None
            user_id = str(uuid4())
            now = int(time())
            added = db.execute(
                "INSERT INTO users(user_id,full_name,email,password_hash,role,status,created_at,updated_at)"
                " VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(email) DO NOTHING RETURNING user_id",
                (user_id, info.full_name, info.email, password_hash, role, status, now, now),
            ).fetchone()
            audit_row(db, "admin_bootstrap" if bootstrap else "registration", request_id,
                      target_id=user_id if added else None, outcome="created" if added else "duplicate")
            return user_id if added else None

    def google_account(self, subject, email, full_name, request_id):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            user = db.execute(
                "SELECT u.user_id, u.status, u.auth_version FROM google_identities g"
                " JOIN users u ON g.user_id=u.user_id WHERE g.subject=?", (subject,),
            ).fetchone()
            if user:
                return user["status"], user
            if db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone():
                audit_row(db, "google_email_collision", request_id, outcome="denied")
                return "existing_account", None
            user_id = str(uuid4())
            now = int(time())
            db.execute(
                "INSERT INTO users(user_id,full_name,email,password_hash,role,status,created_at,updated_at)"
                " VALUES(?,?,?,?, 'engineer','pending',?,?)",
                (user_id, full_name, email, GOOGLE_ONLY_PASSWORD, now, now),
            )
            db.execute("INSERT INTO google_identities(subject,user_id) VALUES(?,?)", (subject, user_id))
            audit_row(db, "google_registration", request_id, target_id=user_id, outcome="created")
            return "pending", None

    def create_google_attempt(self, state_hash, browser_hash, nonce, verifier, expires_at):
        with database_connection(self.path) as db:
            db.execute("DELETE FROM google_signin_attempts WHERE expires_at<=?", (int(time()),))
            db.execute("INSERT INTO google_signin_attempts VALUES (?,?,?,?,?)",
                       (state_hash, browser_hash, nonce, verifier, expires_at))

    def consume_google_attempt(self, state_hash, browser_hash):
        with database_connection(self.path) as db:
            return db.execute(
                "DELETE FROM google_signin_attempts WHERE state_hash=? AND browser_hash=? AND expires_at>?"
                " RETURNING nonce, verifier", (state_hash, browser_hash, int(time())),
            ).fetchone()

    def credentials(self, email):
        with database_connection(self.path) as db:
            return db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    def authenticate(self, token_hash: str) -> Principal | None:
        with measure("session_database"), database_connection(self.path) as db:
            row = db.execute(
                f"SELECT {USER_FIELDS}, auth_version, csrf_token, expires_at FROM sessions JOIN users USING(user_id)"
                " WHERE token_hash=? AND expires_at>? AND status='active'",
                (token_hash, int(time())),
            ).fetchone()
        if row is None:
            return None
        return Principal(UserProfile.model_validate(dict(row)), row["auth_version"], token_hash, row["csrf_token"], row["expires_at"])

    def login(self, user, session: NewSession, previous_hash: str | None, request_id: str):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            profile = db.execute(
                f"UPDATE users SET last_login_at=? WHERE user_id=? AND auth_version=? AND status='active' RETURNING {USER_FIELDS}",
                (int(time()), user["user_id"], user["auth_version"]),
            ).fetchone()
            if not profile:
                audit_row(db, "login", request_id, outcome="denied")
                return None
            db.execute("DELETE FROM sessions WHERE expires_at<=? OR token_hash=?", (int(time()), previous_hash))
            self._insert_session(db, session, user["user_id"])
            audit_row(db, "login", request_id, actor_id=user["user_id"])
            return UserProfile.model_validate(dict(profile))

    @staticmethod
    def _insert_session(db, session, user_id):
        db.execute("INSERT INTO sessions(token_hash,user_id,csrf_token,expires_at) VALUES(?,?,?,?)",
                   (session.token_hash, user_id, session.csrf_token, session.expires_at))

    def logout(self, principal: Principal, request_id: str):
        with database_connection(self.path) as db:
            db.execute("DELETE FROM sessions WHERE token_hash=? AND user_id=?", (principal.token_hash, principal.id))
            audit_row(db, "logout", request_id, actor_id=principal.id)

    def set_password(self, principal: Principal, new_hash: str, session: NewSession, request_id: str):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                f"UPDATE users SET password_hash=?, updated_at=?, auth_version=auth_version+1"
                f" WHERE user_id=? AND auth_version=? AND status='active' AND EXISTS("
                f" SELECT 1 FROM sessions WHERE token_hash=? AND user_id=users.user_id AND expires_at>?) RETURNING {USER_FIELDS}",
                (new_hash, int(time()), principal.id, principal.auth_version, principal.token_hash, int(time())),
            ).fetchone()
            if not row:
                return None
            db.execute("DELETE FROM sessions WHERE user_id=?", (principal.id,))
            self._insert_session(db, session, principal.id)
            audit_row(db, "password_change", request_id, actor_id=principal.id)
            return UserProfile.model_validate(dict(row))

    def audit(self, event, request_id, **fields):
        with database_connection(self.path) as db:
            audit_row(db, event, request_id, **fields)

    def users(self, limit, offset):
        with database_connection(self.path) as db:
            return [dict(row) for row in db.execute(
                f"SELECT {USER_FIELDS} FROM users ORDER BY created_at DESC,user_id DESC LIMIT ? OFFSET ?", (limit, offset),
            )]

    def events(self, limit, offset):
        with database_connection(self.path) as db:
            return [dict(row) for row in db.execute("SELECT * FROM security_events ORDER BY event_id DESC LIMIT ? OFFSET ?", (limit, offset))]

    @staticmethod
    def _is_admin(db, actor: Principal):
        return db.execute(
            "SELECT 1 FROM users JOIN sessions USING(user_id) WHERE user_id=? AND auth_version=?"
            " AND status='active' AND role='administrator' AND token_hash=? AND expires_at>?",
            (actor.id, actor.auth_version, actor.token_hash, int(time())),
        ).fetchone() is not None

    def update_user(self, actor, target_id, update, request_id):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if actor.id == target_id or not self._is_admin(db, actor):
                return "denied", None
            before = db.execute(f"SELECT {USER_FIELDS} FROM users WHERE user_id=?", (target_id,)).fetchone()
            if before is None:
                return "missing", None
            role, status = update.role or before["role"], update.status or before["status"]
            if (role, status) == (before["role"], before["status"]):
                return "ok", dict(before)
            if status == "pending" and role == "administrator":
                return "invalid", None
            saved = db.execute(
                f"UPDATE users SET role=?, status=?, updated_at=?, auth_version=auth_version+1"
                f" WHERE user_id=? RETURNING {USER_FIELDS}", (role, status, int(time()), target_id),
            ).fetchone()
            db.execute("DELETE FROM sessions WHERE user_id=?", (target_id,))
            if before["role"] != role:
                audit_row(db, "role_change", request_id, actor_id=actor.id, target_id=target_id)
            if before["status"] != status:
                audit_row(db, "account_activated" if status == "active" else "account_deactivated",
                          request_id, actor_id=actor.id, target_id=target_id)
            return "ok", dict(saved)

    def legacy(self, limit, offset):
        with database_connection(self.path) as db:
            return [dict(row) for row in db.execute(
                "SELECT inspection_id,inspected_at_utc FROM inspections WHERE owner_id IS NULL"
                " ORDER BY inspected_at_utc DESC,inspection_id DESC LIMIT ? OFFSET ?", (limit, offset),
            )]

    def assign_legacy(self, actor, inspection_id, target_id, request_id):
        with database_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if not self._is_admin(db, actor):
                return "denied"
            if not db.execute("SELECT 1 FROM users WHERE user_id=? AND role='engineer' AND status='active'", (target_id,)).fetchone():
                return "invalid"
            assigned = db.execute(
                "UPDATE inspections SET owner_id=? WHERE inspection_id=? AND owner_id IS NULL RETURNING inspection_id",
                (target_id, inspection_id),
            ).fetchone()
            if not assigned:
                return "missing"
            audit_row(db, "legacy_assignment", request_id, actor_id=actor.id, target_id=target_id, inspection_id=inspection_id)
            return "ok"
