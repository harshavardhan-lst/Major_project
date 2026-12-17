from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt

from api_fixtures import ENGINEER, ORIGIN, PASSWORD, seed, sign_in, transport
from backend.config import Settings
from backend.database import MIGRATION_1, SCHEMA, InspectionStore
from backend.google_auth import CALLBACK, verify_identity
from backend.main import create_app
from backend.migrations import AUTH_SCHEMA


class GoogleAuthTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        self.settings = Settings(database=path / "auth.sqlite3", knowledge_index=path / "missing",
                                 google_client_id="test.apps.googleusercontent.com", google_client_secret="test-secret")

    def client(self):
        return transport(create_app(self.settings), headers={"Origin": ORIGIN})

    def start(self, client):
        response = client.post("/api/auth/google/start")
        self.assertEqual(response.status_code, 200)
        self.assertIn("HttpOnly", response.headers["set-cookie"])
        url = urlsplit(response.json()["authorization_url"])
        self.assertEqual(url.netloc, "accounts.google.com")
        query = parse_qs(url.query)
        self.assertEqual(query["redirect_uri"], [ORIGIN + CALLBACK])
        self.assertEqual(query["code_challenge_method"], ["S256"])
        return query["state"][0]

    def callback(self, client, state):
        return client.get(CALLBACK, params={"state": state, "code": "fixture-code"}, follow_redirects=False)

    def test_approval_returning_login_and_logout_without_history(self):
        with self.client() as client, patch(
            "backend.google_auth.verify_identity", return_value=("stable-subject", "google@example.test", "Test Engineer")
        ) as verify:
            auth = client.app.state.auth
            admin_id = seed(auth, "admin@example.test", role="administrator")
            first_state = self.start(client)
            first = self.callback(client, first_state)
            self.assertEqual(first.headers["location"], "/login?google=pending")
            self.assertEqual(client.get("/api/auth/me").status_code, 401)
            self.assertEqual(self.callback(client, first_state).headers["location"], "/login?google=expired")
            self.assertEqual(verify.call_count, 1)
            pending, = [u for u in auth.accounts.users(10, 0) if u["email"] == "google@example.test"]
            self.assertEqual((pending["role"], pending["status"]), ("engineer", "pending"))
            sign_in(client, "admin@example.test")
            self.assertEqual(client.patch("/api/admin/users/" + pending["user_id"], json={"status": "active"}).status_code, 200)
            prior_cookie = client.cookies.get(self.settings.cookie_name)
            # Inspection SQL fails, while the same database can still service accounts and sessions.
            with patch.object(InspectionStore, "statistics", side_effect=sqlite3.OperationalError("history offline")):
                login = self.callback(client, self.start(client))
                self.assertEqual(login.headers["location"], "/")
                rotated = client.cookies.get(self.settings.cookie_name)
                self.assertNotEqual(prior_cookie, rotated)
                self.assertIsNone(auth.get_session(prior_cookie))
                me = client.get("/api/auth/me").json()
                self.assertEqual(str(me["user"]["user_id"]), pending["user_id"])
                self.assertNotEqual(str(me["user"]["user_id"]), admin_id)
                self.assertEqual(client.get("/api/inspections/statistics").status_code, 503)
                self.assertEqual(client.get("/api/auth/me").status_code, 200)
                self.assertEqual(client.post("/api/auth/logout", headers={"X-CSRF-Token": me["csrf_token"]}).status_code, 204)
                self.assertIsNone(auth.get_session(rotated))
                self.assertEqual(client.get("/api/auth/me").status_code, 401)
            self.assertEqual(client.post("/api/auth/login", json={"email": "google@example.test", "password": PASSWORD}).status_code, 401)

    def test_google_cannot_link_password_account_or_use_another_browser_state(self):
        with self.client() as client, patch(
            "backend.google_auth.verify_identity", return_value=("unrelated-subject", ENGINEER, "Other User")
        ) as verify:
            seed(client.app.state.auth)
            state = self.start(client)
            original = client.cookies.get("bridge_google")
            client.cookies.clear()
            self.assertEqual(self.callback(client, state).headers["location"], "/login?google=expired")
            verify.assert_not_called()
            client.cookies.set("bridge_google", original)
            self.assertEqual(self.callback(client, state).headers["location"], "/login?google=existing_account")
            self.assertEqual(client.get("/api/auth/me").status_code, 401)
            sign_in(client)

    def test_version_two_upgrade_preserves_password_authentication(self):
        with closing(sqlite3.connect(self.settings.database)) as db:
            db.executescript(SCHEMA + MIGRATION_1 + AUTH_SCHEMA)
        from backend.auth import AuthService
        owner = seed(AuthService(self.settings))
        with self.client() as client:
            self.assertEqual(sign_in(client)["user"]["user_id"], owner)
            self.start(client)

    def test_signed_id_token_checks_signature_nonce_audience_and_verified_email(self):
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        now = int(time())
        nonce = "a" * 43
        claims = {"iss": "https://accounts.google.com", "aud": self.settings.google_client_id, "iat": now,
                  "exp": now + 60, "sub": "test-subject", "nonce": nonce, "email": "oidc@example.test",
                  "email_verified": True, "name": "OIDC Test"}
        attempt = {"nonce": nonce, "verifier": "v" * 43}
        with patch("backend.google_auth.GOOGLE_KEYS.get_signing_key_from_jwt", return_value=private_key.public_key()), patch(
            "backend.google_auth.httpx.post"
        ) as post:
            for changed, expected_error in (
                ({}, None), ({"nonce": "b" * 43}, ValueError), ({"email_verified": False}, ValueError),
                ({"aud": "another-client"}, jwt.InvalidAudienceError), ({"exp": now - 1}, jwt.ExpiredSignatureError),
                ({"iss": "https://other.example.test"}, jwt.InvalidIssuerError),
            ):
                token = jwt.encode(claims | changed, private_key, algorithm="RS256")
                post.return_value = httpx.Response(200, request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                                                   json={"id_token": token})
                if expected_error:
                    with self.assertRaises(expected_error):
                        verify_identity(self.settings, "code", attempt)
                else:
                    self.assertEqual(verify_identity(self.settings, "code", attempt)[0], "test-subject")
                self.assertEqual(post.call_args.kwargs["data"]["code_verifier"], attempt["verifier"])
            post.return_value = httpx.Response(200, request=httpx.Request("POST", "https://oauth2.googleapis.com/token"),
                                               json={"id_token": jwt.encode(claims, "x" * 32, algorithm="HS256")})
            with self.assertRaises(jwt.InvalidAlgorithmError):
                verify_identity(self.settings, "code", attempt)
