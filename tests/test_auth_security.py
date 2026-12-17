from contextlib import closing, redirect_stdout
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4
import sqlite3
from io import StringIO

from pydantic import ValidationError

from api_fixtures import ENGINEER, ORIGIN, PASSWORD, seed, sign_in, transport
from backend.admin_cli import backup_database
from backend import admin_cli
from backend.config import Settings
from backend.database import InspectionStore, SCHEMA, database_connection
from backend.main import create_app
from test_inspection_api import synthetic_png

ADMIN = "fixture.admin@example.test"
ENGINEER_B = "fixture.second@example.test"


class AuthSecurityTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "isolated.sqlite3"

    def client(self, **kwargs):
        settings = Settings(database=self.path, knowledge_index=self.path.parent / "missing-index", **kwargs)
        origin = settings.public_origin or ORIGIN
        return transport(create_app(settings), base_url=origin, headers={"Origin": origin})

    def second_client(self, same):
        client = transport(same.app, headers={"Origin": ORIGIN})
        client.portal = same.portal
        self.addCleanup(client.close)
        return client

    def upload(self, client, key=None, data=None):
        return client.post("/api/inspections", files={"file": ("fixture.png", data or synthetic_png())},
                           headers={"Idempotency-Key": key} if key else None)

    def test_registration_normalizes_email_and_duplicate_responses_match(self):
        with self.client() as admin:
            seed(admin.app.state.auth, ADMIN, role="administrator")
            sign_in(admin, ADMIN)
            engineer = self.second_client(admin)
            row = {"full_name": "Example Engineer", "email": "  Engineer@Example.Test ", "password": PASSWORD}
            one = engineer.post("/api/auth/register", json=row)
            two = engineer.post("/api/auth/register", json=row | {"email": "engineer@example.test"})
            self.assertEqual(one.status_code, 202)
            self.assertEqual(one.json(), two.json())
            self.assertEqual(engineer.post("/api/auth/register", json=row | {"role": "administrator"}).status_code, 422)
            pending = engineer.post("/api/auth/login", json={"email": row["email"], "password": PASSWORD})
            unknown = engineer.post("/api/auth/login", json={"email": "unknown@example.test", "password": PASSWORD})
            self.assertEqual(pending.status_code, 401)
            self.assertEqual(pending.json(), unknown.json())
            records = admin.get("/api/admin/users").json()
            registered, = [user for user in records if user["role"] == "engineer"]
            self.assertEqual(registered["status"], "pending")
            self.assertEqual(registered["email"], "engineer@example.test")
            self.assertEqual(admin.patch("/api/admin/users/" + registered["user_id"], json={"status": "active"}).status_code, 200)
            session = sign_in(engineer, "ENGINEER@example.test")
            self.assertEqual(session["user"]["role"], "engineer")
            self.assertIsNotNone(session["user"]["last_login_at"])
            with database_connection(self.path) as db:
                encoded, = db.execute("SELECT password_hash FROM users WHERE user_id=?", (registered["user_id"],)).fetchone()
                self.assertTrue(encoded.startswith("$argon2id$"))
                self.assertNotIn(PASSWORD, encoded)
                self.assertEqual(db.execute("PRAGMA foreign_keys").fetchone()[0], 1)

    def test_cookie_rotation_expiration_and_logout_revoke_original_tokens(self):
        with self.client() as c:
            seed(c.app.state.auth)
            first = sign_in(c)
            raw = c.cookies.get("bridge_session")
            second = sign_in(c)
            current = c.cookies.get("bridge_session")
            self.assertNotEqual(raw, current)
            self.assertNotEqual(first["csrf_token"], second["csrf_token"])
            with database_connection(self.path) as db:
                rows = db.execute("SELECT token_hash FROM sessions").fetchall()
                self.assertEqual([r[0] for r in rows], [sha256(current.encode()).hexdigest()])
                db.execute("UPDATE sessions SET expires_at=?", (int(time()) - 1,))
            self.assertEqual(c.get("/api/auth/me").status_code, 401)
            sign_in(c)
            raw = c.cookies.get("bridge_session")
            logout = c.post("/api/auth/logout")
            self.assertEqual(logout.status_code, 204)
            self.assertIn("Max-Age=0", logout.headers["set-cookie"])
            c.cookies.set("bridge_session", raw)
            self.assertEqual(c.get("/api/auth/me").status_code, 401)

    def test_password_change_rotates_and_revokes_other_sessions(self):
        with self.client() as c:
            seed(c.app.state.auth)
            sign_in(c)
            other = self.second_client(c)
            sign_in(other)
            new_password = uuid4().hex + uuid4().hex
            invalid = c.post("/api/auth/change-password", json={"current_password": "incorrect", "new_password": new_password})
            self.assertEqual(invalid.status_code, 403)
            raw = c.cookies.get("bridge_session")
            changed = c.post("/api/auth/change-password", json={"current_password": PASSWORD, "new_password": new_password})
            self.assertEqual(changed.status_code, 200)
            self.assertNotEqual(raw, c.cookies.get("bridge_session"))
            self.assertEqual(other.get("/api/auth/me").status_code, 401)
            self.assertEqual(other.post("/api/auth/login", json={"email": ENGINEER, "password": PASSWORD}).status_code, 401)
            sign_in(other, password=new_password)

    def test_origin_and_csrf_reject_mutations_before_image_processing(self):
        with self.client() as c, patch("backend.inspection_requests.read_upload") as read:
            self.assertEqual(self.upload(c).status_code, 401)
            seed(c.app.state.auth)
            sign_in(c)
            c.headers.pop("X-CSRF-Token")
            self.assertEqual(self.upload(c).json()["error"]["code"], "csrf_invalid")
            c.headers["Origin"] = "https://unrelated.example.test"
            self.assertEqual(self.upload(c).json()["error"]["code"], "origin_denied")
            read.assert_not_called()
        with self.client() as c:
            self.assertEqual(c.get("/api/health").json(), {"status": "ok"})
            self.assertEqual(c.get("/api/ready").status_code, 401)
            self.assertEqual(c.get("/api/system/info").status_code, 401)
            self.assertEqual(c.post("/api/auth/login", content=b"x" * (16 * 1024 + 1)).status_code, 413)

    def test_per_user_inspections_exports_reviews_dashboard_and_retry(self):
        with self.client() as a:
            seed(a.app.state.auth)
            seed(a.app.state.auth, ENGINEER_B)
            one = sign_in(a)
            b = self.second_client(a)
            sign_in(b, ENGINEER_B)
            created = self.upload(a, "user-owned-key")
            self.assertEqual(created.status_code, 201, created.text)
            record = created.json()["report"]["inspection_id"]
            route = "/api/inspections/" + record
            missing = b.get("/api/inspections/" + str(uuid4()))
            for path in (route, route + "/report/json", route + "/report/markdown"):
                denied = b.get(path)
                self.assertEqual(denied.status_code, 404)
                self.assertEqual(denied.json(), missing.json())
                self.assertEqual(denied.headers["cache-control"], "no-store")
            self.assertEqual(b.patch(route + "/review", json={"notes": "Unavailable"}).status_code, 404)
            self.assertEqual(b.get(route + "/review/history").status_code, 404)
            theirs = self.upload(b, "user-owned-key", synthetic_png(81))
            self.assertEqual(theirs.status_code, 201)
            self.assertNotEqual(record, theirs.json()["report"]["inspection_id"])
            self.assertEqual(self.upload(a, "user-owned-key").json()["report"]["inspection_id"], record)
            self.assertEqual(self.upload(a, "user-owned-key", synthetic_png(81)).status_code, 409)
            self.assertEqual(a.patch(route + "/review", json={"status": "reviewed"}).status_code, 200)
            self.assertEqual(a.get("/api/inspections/statistics").json()["reviewed"], 1)
            self.assertEqual(b.get("/api/inspections/statistics").json()["reviewed"], 0)
            self.assertEqual(b.get("/api/inspections?limit=1&search=" + record).json()["total"], 0)
            self.assertEqual(b.get("/api/inspections?limit=1&offset=1&owner_id=" + one["user"]["user_id"]).json()["total"], 1)
            self.assertEqual(a.get(route + "/report/markdown").status_code, 200)
            with database_connection(self.path) as db:
                self.assertEqual(db.execute("SELECT actor_id FROM inspection_reviews").fetchone()[0], one["user"]["user_id"])

    def test_admin_limitation_deactivation_and_privilege_changes(self):
        with self.client() as admin:
            user = seed(admin.app.state.auth)
            admin_id = seed(admin.app.state.auth, ADMIN, role="administrator")
            sign_in(admin, ADMIN)
            c = self.second_client(admin)
            sign_in(c)
            self.assertEqual(c.get("/api/admin/users").status_code, 403)
            self.assertEqual(c.get("/api/admin/audit").status_code, 403)
            self.assertEqual(c.patch("/api/admin/users/" + user, json={"role": "administrator"}).status_code, 403)
            self.assertEqual(admin.get("/api/inspections").status_code, 403)
            self.assertEqual(self.upload(admin).status_code, 403)
            self.assertEqual(admin.patch("/api/admin/users/" + admin_id, json={"status": "inactive"}).status_code, 403)
            self.assertEqual(admin.patch("/api/admin/users/" + user, json={"role": "administrator"}).status_code, 200)
            self.assertEqual(c.get("/api/auth/me").status_code, 401)
            self.assertEqual(sign_in(c)["user"]["role"], "administrator")
            self.assertEqual(admin.patch("/api/admin/users/" + user, json={"status": "inactive"}).status_code, 200)
            self.assertEqual(c.get("/api/auth/me").status_code, 401)
            self.assertEqual(c.post("/api/auth/login", json={"email": ENGINEER, "password": PASSWORD}).status_code, 401)
            captured = admin.get("/api/admin/audit")
            events = {r["event_type"] for r in captured.json()}
            self.assertTrue({"role_change", "account_deactivated", "role_required", "login"} <= events)
            self.assertNotIn(PASSWORD, captured.text)
            self.assertNotIn(admin.cookies.get("bridge_session"), captured.text)

    def test_rate_limits_apply_across_new_keys_and_ignore_forwarded_input(self):
        with self.client(inference_limit=1, inspection_limit=3, login_limit=2, download_limit=1) as c:
            seed(c.app.state.auth)
            for i in range(3):
                denied = c.post("/api/auth/login", json={"email": "missing@example.test", "password": PASSWORD},
                                headers={"X-Forwarded-For": str(i)})
                self.assertEqual(denied.status_code, 401 if i < 2 else 429)
            self.assertIn("retry-after", denied.headers)
            sign_in(c)
            one = self.upload(c, "one")
            self.assertEqual(one.status_code, 201)
            self.assertEqual(self.upload(c, "one").status_code, 200)
            two = self.upload(c, "two")
            self.assertEqual(two.status_code, 429)
            self.assertEqual(self.upload(c, "three").status_code, 429)
            self.assertEqual(c.get("/api/inspections").json()["total"], 1)
            route = "/api/inspections/" + one.json()["report"]["inspection_id"] + "/report/json"
            self.assertEqual(c.get(route).status_code, 200)
            self.assertEqual(c.get(route).status_code, 429)

    def test_legacy_backup_and_assignment_preserve_original_record(self):
        record = str(uuid4())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?)",
                       (record, "2026-12-01T11:00:00Z", "synthetic", "{}", "prior report", "reviewed", "prior note", "2026-12-02"))
        with self.assertRaises(sqlite3.DatabaseError):
            InspectionStore(self.path)
        backup = self.path.with_name("pristine.sqlite3")
        backup_database(self.path, backup)
        with self.assertRaises(FileExistsError):
            backup_database(self.path, backup)
        InspectionStore(self.path, allow_legacy=True)
        with self.client() as admin:
            owner = seed(admin.app.state.auth)
            seed(admin.app.state.auth, ADMIN, role="administrator")
            c = self.second_client(admin)
            sign_in(c)
            self.assertEqual(c.get("/api/inspections/statistics").json()["total"], 0)
            self.assertEqual(c.get("/api/inspections/" + record + "/report/markdown").status_code, 404)
            sign_in(admin, ADMIN)
            self.assertEqual(admin.get("/api/admin/legacy-inspections").json()[0]["inspection_id"], record)
            path = f"/api/admin/legacy-inspections/{record}/assign"
            self.assertEqual(admin.post(path, json={"engineer_id": owner}).status_code, 204)
            self.assertEqual(admin.post(path, json={"engineer_id": owner}).status_code, 404)
            self.assertEqual(c.get("/api/inspections/" + record + "/report/markdown").status_code, 200)
        with database_connection(self.path) as db, closing(sqlite3.connect(backup)) as previous:
            new = db.execute("SELECT * FROM inspections").fetchone()
            old = previous.execute("SELECT * FROM inspections").fetchone()
            self.assertEqual(tuple(new)[:-1], old)
            self.assertEqual(new["owner_id"], owner)
            self.assertIsNone(db.execute("PRAGMA foreign_key_check").fetchone())
            self.assertEqual(previous.execute("PRAGMA user_version").fetchone()[0], 0)

    def test_production_requires_https_and_secure_cookie(self):
        with self.assertRaises(ValidationError):
            Settings(security_mode="production")
        with self.assertRaises(ValidationError):
            Settings(security_mode="production", public_origin=ORIGIN)
        with self.client(security_mode="production", public_origin="https://bridge.example.test") as c:
            seed(c.app.state.auth)
            reply = c.post("/api/auth/login", json={"email": ENGINEER, "password": PASSWORD})
            self.assertEqual(reply.status_code, 200)
            cookie = reply.headers["set-cookie"]
            for flag in ("__Host-bridge_session=", "Secure", "HttpOnly", "Path=/", "SameSite=lax"):
                self.assertIn(flag, cookie)
            self.assertNotIn("Domain=", cookie)
            self.assertIn("default-src 'none'", reply.headers["content-security-policy"])
            self.assertIn("strict-transport-security", reply.headers)
            self.assertEqual(c.get("/docs").status_code, 404)
            bad = transport(c.app, base_url="http://bridge.example.test")
            self.addCleanup(bad.close)
            self.assertEqual(bad.get("/api/health").status_code, 400)

    def test_bootstrap_cli_prompts_and_creates_one_initial_administrator(self):
        settings = Settings(database=self.path)
        output = StringIO()
        with (
            patch("sys.argv", ["admin_cli", "bootstrap-admin", "--name", "Test Administrator", "--email", ADMIN]),
            patch("backend.admin_cli.Settings.from_env", return_value=settings),
            patch("backend.admin_cli.getpass", return_value=PASSWORD),
            redirect_stdout(output),
        ):
            admin_cli.main()
            with self.assertRaises(SystemExit):
                admin_cli.main()
        self.assertIn("Administrator created", output.getvalue())
        self.assertNotIn(PASSWORD, output.getvalue())
        with database_connection(self.path) as db:
            accounts = db.execute("SELECT role,status FROM users").fetchall()
            self.assertEqual([tuple(row) for row in accounts], [("administrator", "active")])
