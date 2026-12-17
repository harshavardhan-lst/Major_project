from contextlib import contextmanager
from functools import lru_cache
from secrets import token_urlsafe
from uuid import uuid4

from fastapi.testclient import TestClient

from backend.auth import PASSWORDS
from backend.auth_schemas import Registration
from backend.main import create_app

ORIGIN = "http://127.0.0.1:8000"
PASSWORD = token_urlsafe(24)
ENGINEER = "fixture.engineer@example.test"


@lru_cache(maxsize=1)
def fixture_hash():
    return PASSWORDS.hash(PASSWORD)


def transport(app, **kwargs):
    return TestClient(app, base_url=kwargs.pop("base_url", ORIGIN), client=("127.0.0.1", 51000), **kwargs)


def seed(auth, email=ENGINEER, *, role="engineer"):
    info = Registration(full_name="Test User", email=email, password=PASSWORD)
    return auth.accounts.create(info, fixture_hash(), uuid4().hex, role=role, status="active")


def sign_in(client, email=ENGINEER, password=PASSWORD):
    reply = client.post("/api/auth/login", json={"email": email, "password": password})
    assert reply.status_code == 200, reply.text
    client.headers["X-CSRF-Token"] = reply.json()["csrf_token"]
    return reply.json()


@contextmanager
def authenticated_client(settings, *, authenticated=True):
    app = create_app(settings)
    with transport(app, headers={"Origin": ORIGIN}) as client:
        if authenticated:
            seed(app.state.auth)
            sign_in(client)
        yield client
