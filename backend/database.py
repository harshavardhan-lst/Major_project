"""Persist immutable inspection snapshots and separately editable engineer review."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from src.bridge_inspection.reporting.inspection import InspectionReport, render_json, render_markdown
from src.bridge_inspection.timing import measure
from .migrations import AUTH_SCHEMA, GOOGLE_SCHEMA

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    inspection_id TEXT PRIMARY KEY,
    inspected_at_utc TEXT NOT NULL,
    inference_mode TEXT NOT NULL,
    report_json TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending'
        CHECK (review_status IN ('pending', 'in_review', 'reviewed', 'needs_follow_up')),
    review_notes TEXT NOT NULL DEFAULT '',
    reviewed_at_utc TEXT
);
CREATE INDEX IF NOT EXISTS inspection_timestamp ON inspections(inspected_at_utc DESC, inspection_id DESC);
"""

MIGRATION_1 = """
CREATE TABLE IF NOT EXISTS inspection_requests (
    scope TEXT NOT NULL,
    request_key TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    inspection_id TEXT REFERENCES inspections(inspection_id),
    PRIMARY KEY(scope, request_key)
);
CREATE INDEX IF NOT EXISTS inspection_run_kind_timestamp ON inspections(
    json_extract(report_json, '$.run_kind'), inspected_at_utc DESC, inspection_id DESC);
CREATE INDEX IF NOT EXISTS inspection_severity_timestamp ON inspections(
    json_extract(report_json, '$.visual_severity.level'), inspected_at_utc DESC, inspection_id DESC);
CREATE INDEX IF NOT EXISTS inspection_review_timestamp ON inspections(
    review_status, inspected_at_utc DESC, inspection_id DESC);
CREATE INDEX IF NOT EXISTS inspection_mode_timestamp ON inspections(
    inference_mode, inspected_at_utc DESC, inspection_id DESC);
PRAGMA user_version = 1;
"""
RUN_KIND = "json_extract(report_json, '$.run_kind')"
SEVERITY = "json_extract(report_json, '$.visual_severity.level')"
FILENAME = "json_extract(report_json, '$.image.filename')"
DAMAGE = "json_extract(report_json, '$.vision.observation.damage_types')"
ORDER = "ORDER BY inspected_at_utc DESC, inspection_id DESC"
SUMMARY = (
    "SELECT inspection_id, inspected_at_utc, inference_mode, review_status, "
    f"{RUN_KIND} AS run_kind, {FILENAME} AS image_filename, {DAMAGE} AS damage_types, {SEVERITY} AS visual_severity "
    "FROM inspections"
)


@dataclass(frozen=True)
class InspectionRequest:
    owner_id: str
    auth_version: int
    key: str | None = None
    fingerprint: str | None = None
    request_id: str = ""


class IdempotencyConflict(Exception):
    pass


class InactiveEngineer(Exception):
    pass


@dataclass(frozen=True)
class HistoryFilters:
    search: str = ""
    run_kind: str | None = None
    severity: str | None = None
    inference_mode: str | None = None
    review_status: str | None = None

    def predicate(self, owner_id: str):
        conditions, bindings = ["owner_id = ?"], [owner_id]
        for column, value in ((RUN_KIND, self.run_kind), (SEVERITY, self.severity),
                              ("inference_mode", self.inference_mode), ("review_status", self.review_status)):
            if value is not None:
                conditions.append(f"{column} = ?")
                bindings.append(value)
        if search := self.search.strip().lower():
            conditions.append(
                f"(instr(lower(inspection_id), ?) OR instr(lower({FILENAME}), ?) OR "
                f"EXISTS (SELECT 1 FROM json_each({DAMAGE}) WHERE instr(lower(replace(value, '_', ' ')), ?)))"
            )
            bindings.extend([search] * 3)
        return " WHERE " + " AND ".join(conditions), bindings


def summaries(rows):
    return [dict(row) | {"damage_types": json.loads(row["damage_types"] or "[]")} for row in rows]


class InspectionStore:
    def __init__(self, path: Path, *, allow_legacy: bool = False):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > 3:
                raise sqlite3.DatabaseError("The inspection schema version is unsupported.")
            if version < 2 and not allow_legacy and connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='inspections'"
            ).fetchone() and connection.execute("SELECT 1 FROM inspections LIMIT 1").fetchone():
                raise sqlite3.DatabaseError("A populated legacy database requires the explicit backup and migration command.")
            connection.execute("PRAGMA journal_mode=WAL")
            if version < 3:
                base = SCHEMA + MIGRATION_1 if version == 0 else ""
                auth = AUTH_SCHEMA if version < 2 else ""
                connection.executescript("BEGIN IMMEDIATE;\n" + base + auth + GOOGLE_SCHEMA)
                if version < 2 and connection.execute("PRAGMA foreign_key_check").fetchone():
                    raise sqlite3.IntegrityError("Migration foreign key validation failed.")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS inspection_previews ("
                "inspection_id TEXT PRIMARY KEY REFERENCES inspections(inspection_id) ON DELETE CASCADE,"
                "jpeg BLOB NOT NULL)"
            )

    def _connection(self):
        return database_connection(self.path)

    def _find_request(self, connection, request: InspectionRequest) -> dict | None:
        row = connection.execute(
            "SELECT i.*, r.fingerprint FROM owned_inspection_requests r LEFT JOIN inspections i"
            " ON i.inspection_id = r.inspection_id AND i.owner_id = r.owner_id"
            " WHERE r.owner_id = ? AND r.request_key = ?", (request.owner_id, request.key),
        ).fetchone()
        if row is None:
            return None
        if row["fingerprint"] != request.fingerprint:
            raise IdempotencyConflict()
        return inspection_from(row) if row["inspection_id"] is not None else None

    def find_request(self, request: InspectionRequest) -> dict | None:
        with self._connection() as connection:
            return self._find_request(connection, request)

    def claim_request(self, request: InspectionRequest) -> dict | None:
        # Bind a validated upload even if a later model error prevents the report commit.
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if previous := self._find_request(connection, request):
                return previous
            connection.execute(
                "INSERT INTO owned_inspection_requests (owner_id, request_key, fingerprint) VALUES (?, ?, ?)"
                " ON CONFLICT(owner_id, request_key) DO NOTHING", (request.owner_id, request.key, request.fingerprint),
            )
        return None

    def check_engineer(self, request: InspectionRequest):
        with self._connection() as connection:
            self._check_engineer(connection, request)

    @staticmethod
    def _check_engineer(connection, request: InspectionRequest):
        if not connection.execute(
            "SELECT 1 FROM users WHERE user_id=? AND auth_version=? AND status='active' AND role='engineer'",
            (request.owner_id, request.auth_version),
        ).fetchone():
            raise InactiveEngineer()

    def save(self, report: InspectionReport, request: InspectionRequest, *, preview: bytes | None = None,
             diagnostics: str | None = None) -> tuple[dict, bool]:
        with measure("report_rendering"):
            data, markdown = render_json(report), render_markdown(report)
        with measure("database_persistence"), self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._check_engineer(connection, request)
            if request.key is not None:
                if previous := self._find_request(connection, request):
                    return previous, True
            connection.execute(
                "INSERT INTO inspections (inspection_id, inspected_at_utc, inference_mode, report_json, report_markdown, owner_id)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (report.inspection_id, report.inspected_at_utc, report.inference_mode, data, markdown, request.owner_id),
            )
            if preview is not None:
                connection.execute("INSERT INTO inspection_previews(inspection_id, jpeg) VALUES (?, ?)",
                                   (report.inspection_id, preview))
            if diagnostics is not None:
                connection.execute("INSERT INTO bvdi_diagnostics(inspection_id,payload) VALUES (?,?)",
                                   (report.inspection_id, diagnostics))
            if request.key is not None:
                connection.execute(
                    "INSERT INTO owned_inspection_requests VALUES (?, ?, ?, ?)"
                    " ON CONFLICT(owner_id, request_key) DO UPDATE SET inspection_id = excluded.inspection_id",
                    (request.owner_id, request.key, request.fingerprint, report.inspection_id),
                )
        return {"report": json.loads(data), "review": {"status": "pending", "notes": "", "updated_at_utc": None}}, False

    def get(self, inspection_id: str, owner_id: str) -> sqlite3.Row | None:
        with self._connection() as connection:
            return connection.execute(
                "SELECT * FROM inspections WHERE inspection_id = ? AND owner_id = ?", (inspection_id, owner_id),
            ).fetchone()

    def preview(self, inspection_id: str, owner_id: str) -> bytes | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT p.jpeg FROM inspection_previews p JOIN inspections i USING(inspection_id)"
                " WHERE i.inspection_id = ? AND i.owner_id = ?", (inspection_id, owner_id),
            ).fetchone()
        return row[0] if row else None

    def probe(self):
        with self._connection() as connection:
            connection.execute("SELECT 1 FROM inspections LIMIT 1").fetchone()

    def list(self, owner_id: str, limit: int, offset: int, filters: HistoryFilters) -> dict:
        where, bindings = filters.predicate(owner_id)
        with self._connection() as connection:
            connection.execute("BEGIN")
            rows = connection.execute(
                f"{SUMMARY}{where} {ORDER} LIMIT ? OFFSET ?", (*bindings, limit, offset),
            ).fetchall()
            total = connection.execute(f"SELECT COUNT(*) FROM inspections{where}", bindings).fetchone()[0]
        return {"items": summaries(rows), "total": total, "limit": limit, "offset": offset}

    def statistics(self, owner_id: str, run_kind: str | None) -> dict:
        where, bindings = HistoryFilters(run_kind=run_kind).predicate(owner_id)
        with self._connection() as connection:
            connection.execute("BEGIN")
            rows = connection.execute(
                f"SELECT {RUN_KIND} AS kind, {SEVERITY} AS severity, COUNT(*) AS n,"
                " COUNT(CASE WHEN review_status = 'reviewed' THEN 1 END) AS reviewed"
                f" FROM inspections{where} GROUP BY kind, severity", bindings,
            ).fetchall()
            damage = connection.execute(
                f"SELECT labels.value, COUNT(DISTINCT inspection_id) FROM inspections, json_each({DAMAGE}) AS labels"
                f"{where} GROUP BY labels.value", bindings,
            ).fetchall()
            recent = connection.execute(f"{SUMMARY}{where} {ORDER} LIMIT 5", bindings).fetchall()
        by_kind, by_severity = {}, {}
        for row in rows:
            by_kind[row["kind"]] = by_kind.get(row["kind"], 0) + row["n"]
            by_severity[row["severity"]] = by_severity.get(row["severity"], 0) + row["n"]
        return {
            "total": sum(by_kind.values()), "reviewed": sum(row["reviewed"] for row in rows),
            "by_run_kind": by_kind, "by_severity": by_severity, "by_damage": dict(damage),
            "recent": summaries(recent),
        }

    def update_review(self, inspection_id: str, actor: InspectionRequest, status: str | None, notes: str | None) -> sqlite3.Row | None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._check_engineer(connection, actor)
            row = connection.execute(
                "UPDATE inspections SET review_status = COALESCE(?, review_status), "
                "review_notes = COALESCE(?, review_notes), reviewed_at_utc = ?"
                " WHERE inspection_id = ? AND owner_id = ? RETURNING *",
                (status, notes, datetime.now(timezone.utc).isoformat(), inspection_id, actor.owner_id),
            ).fetchone()
            if row:
                connection.execute(
                    "INSERT INTO inspection_reviews(inspection_id, actor_id, status, notes, reviewed_at_utc) VALUES (?, ?, ?, ?, ?)",
                    (inspection_id, actor.owner_id, row["review_status"], row["review_notes"], row["reviewed_at_utc"]),
                )
            return row

    def review_history(self, inspection_id: str, owner_id: str, limit: int, offset: int) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT r.review_id, r.status, r.notes, r.reviewed_at_utc AS updated_at_utc "
                "FROM inspection_reviews r JOIN inspections i USING(inspection_id) "
                "WHERE r.inspection_id = ? AND i.owner_id = ? ORDER BY r.review_id DESC LIMIT ? OFFSET ?",
                (inspection_id, owner_id, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows]


@contextmanager
def database_connection(path: Path):
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        with connection:
            yield connection
    finally:
        connection.close()


def review_from(row: sqlite3.Row) -> dict:
    return {"status": row["review_status"], "notes": row["review_notes"], "updated_at_utc": row["reviewed_at_utc"]}


def inspection_from(row: sqlite3.Row) -> dict:
    return {"report": json.loads(row["report_json"]), "review": review_from(row)}
