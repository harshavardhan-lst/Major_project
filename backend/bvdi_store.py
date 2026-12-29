"""Local extension tables. Automated reports are never rewritten."""
from datetime import datetime, timezone
import json
from uuid import uuid4

from .database import InspectionRequest, database_connection


def install(store, *, existing):
    with database_connection(store.path) as db:
        if db.execute("SELECT count(*) FROM sqlite_master WHERE type='table' AND "
                      "name IN ('bvdi_diagnostics','bvdi_reviews')").fetchone()[0] == 2:
            return
    if existing:
        from .admin_cli import backup_database
        backup_database(store.path, store.path.with_name(f"{store.path.name}.before-bvdi-{uuid4().hex}.sqlite3"))
    with database_connection(store.path) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS bvdi_diagnostics(
            inspection_id TEXT PRIMARY KEY REFERENCES inspections(inspection_id) ON DELETE CASCADE,
            payload TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS bvdi_reviews(
            revision INTEGER PRIMARY KEY, reviewer TEXT NOT NULL REFERENCES users(user_id),
            first_id TEXT NOT NULL, second_id TEXT NOT NULL CHECK(first_id<>second_id),
            reviewed_at TEXT NOT NULL, payload TEXT NOT NULL,
            FOREIGN KEY(first_id,reviewer) REFERENCES inspections(inspection_id,owner_id) ON DELETE CASCADE,
            FOREIGN KEY(second_id,reviewer) REFERENCES inspections(inspection_id,owner_id) ON DELETE CASCADE)""")
        db.execute("CREATE INDEX IF NOT EXISTS bvdi_history ON bvdi_reviews(reviewer,first_id,second_id,revision DESC)")


def diagnostic(store, key, owner):
    with database_connection(store.path) as db:
        row = db.execute("SELECT payload FROM bvdi_diagnostics JOIN inspections USING(inspection_id) "
                         "WHERE inspection_id=? AND owner_id=?", (str(key), owner)).fetchone()
    return json.loads(row[0]) if row else None


def latest(store, user, first, second):
    with database_connection(store.path) as db:
        row = db.execute("SELECT payload FROM bvdi_reviews WHERE reviewer=? AND first_id=? AND second_id=? "
                         "ORDER BY revision DESC LIMIT 1", (user.id, str(first), str(second))).fetchone()
    return json.loads(row[0]) if row else None


def save(store, user, result):
    now = datetime.now(timezone.utc).isoformat()
    first, second = (item["inspection_id"] for item in result["photos"])
    record = result | {"saved": True, "reviewer": user.id, "reviewed_at": now}
    with database_connection(store.path) as db:
        db.execute("BEGIN IMMEDIATE")
        store._check_engineer(db, InspectionRequest(user.id, user.auth_version))
        db.execute("INSERT INTO bvdi_reviews(reviewer,first_id,second_id,reviewed_at,payload) VALUES(?,?,?,?,?)",
                   (user.id, first, second, now, json.dumps(record, allow_nan=False)))
    return record
