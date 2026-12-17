"""Versioned additions for authentication and object ownership."""

AUTH_SCHEMA = """
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('engineer','administrator')),
    status TEXT NOT NULL CHECK(status IN ('pending','active','inactive')),
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    last_login_at INTEGER,
    auth_version INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    csrf_token TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX session_user ON sessions(user_id);
CREATE INDEX session_expiry ON sessions(expires_at);
CREATE TABLE security_events (
    event_id INTEGER PRIMARY KEY,
    at INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    actor_id TEXT REFERENCES users(user_id),
    target_user_id TEXT REFERENCES users(user_id),
    inspection_id TEXT REFERENCES inspections(inspection_id),
    outcome TEXT NOT NULL,
    request_id TEXT NOT NULL
);
ALTER TABLE inspections ADD COLUMN owner_id TEXT REFERENCES users(user_id);
CREATE UNIQUE INDEX inspection_owner_identity ON inspections(inspection_id, owner_id);
CREATE INDEX inspection_owner_history ON inspections(owner_id, inspected_at_utc DESC, inspection_id DESC);
CREATE INDEX inspection_owner_review ON inspections(owner_id, review_status, inspected_at_utc DESC, inspection_id DESC);
CREATE TABLE owned_inspection_requests (
    owner_id TEXT NOT NULL REFERENCES users(user_id),
    request_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    inspection_id TEXT,
    PRIMARY KEY(owner_id, request_key),
    FOREIGN KEY(inspection_id, owner_id) REFERENCES inspections(inspection_id, owner_id)
);
CREATE TABLE inspection_reviews (
    review_id INTEGER PRIMARY KEY,
    inspection_id TEXT NOT NULL REFERENCES inspections(inspection_id),
    actor_id TEXT NOT NULL REFERENCES users(user_id),
    status TEXT NOT NULL CHECK(status IN ('pending','in_review','reviewed','needs_follow_up')),
    notes TEXT NOT NULL,
    reviewed_at_utc TEXT NOT NULL
);
CREATE INDEX inspection_reviews_record ON inspection_reviews(inspection_id, review_id);
PRAGMA user_version = 2;
"""

GOOGLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS google_identities (
    subject TEXT PRIMARY KEY NOT NULL,
    user_id TEXT NOT NULL UNIQUE REFERENCES users(user_id)
);
CREATE TABLE IF NOT EXISTS google_signin_attempts (
    state_hash TEXT PRIMARY KEY NOT NULL,
    browser_hash TEXT NOT NULL,
    nonce TEXT NOT NULL,
    verifier TEXT NOT NULL,
    expires_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS google_signin_expiry ON google_signin_attempts(expires_at);
PRAGMA user_version = 3;
"""
