"""Repeatable isolated local portal check. No production DB, remote inference, or fake findings."""
import argparse
import csv
import hashlib
import json
import logging
import os
import socket
import subprocess
import threading
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
from uuid import uuid4

# Keep BLAS allocations bounded as in backend.local_validation.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from fastapi.testclient import TestClient

from backend.auth import PASSWORDS
from backend.auth_schemas import Registration
from backend.config import Settings
from backend.local_validation import application
from backend.local_cpu import memory_advisory, ADAPTER_SHA256
from experiments.phase14b.cpu_smoke import Paging, check_start

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "http://127.0.0.1:8000"


def development_pair(*, single=False):
    """Use only verified development images, never the frozen independent cohort."""
    chosen = []
    with (ROOT / "data/dataset/annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for label in (("spalling",) if single else ("spalling", "corrosion")):
        for row in rows:
            if row["verification_status"] != "verified" or row["evaluation_split"] != "development":
                continue
            if row["visible_damage_types"].split("|") != [label]:
                continue
            path = (ROOT / "data" / row["image_path"]).resolve()
            if not path.is_relative_to(ROOT / "data") or not path.is_file():
                continue
            chosen.append((path, [label]))
            break
        else:
            raise RuntimeError("No verified development image for " + label)
    return chosen


class Failure(RuntimeError):
    pass


def wait_for_memory(trace):
    """Bound recovery before submitting real pixels. No automatic upload retries."""
    samples = trace["before"] = []
    with Paging() as paging:
        for _ in range(45):
            samples.append(paging.sample())
            if len(samples) >= 6:
                try:
                    check_start(samples[-6:])
                except MemoryError as exc:
                    reason = str(exc)
                else:
                    if all(x["page_reads_per_sec"] < 50 and x["page_writes_per_sec"] < 20
                           for x in samples[-6:]):
                        return
                    reason = "Waiting for six quiet paging samples."
            sleep(1)
    raise Failure(reason)


def agreement(labels, expected):
    return {"matched": sorted(set(labels) & set(expected)), "additional": sorted(set(labels)-set(expected)),
            "missed": sorted(set(expected)-set(labels))}


def require(response, code, operation):
    if response.status_code != code:
        try:
            detail = response.json().get("error", {}).get("code", "")
        except ValueError:
            detail = ""
        raise Failure(f"{operation}: HTTP {response.status_code}, expected {code} ({detail})")
    return response


def check(result, name, value=True):
    result["checks"][name] = bool(value)
    if not value:
        raise Failure(name)


def login(client, email, password):
    reply = require(client.post("/api/auth/login", json={"email": email, "password": password}), 200, "login").json()
    client.headers["X-CSRF-Token"] = reply["csrf_token"]
    return reply["user"]


def logout(client):
    require(client.post("/api/auth/logout"), 204, "logout")
    client.headers.pop("X-CSRF-Token", None)
    require(client.get("/api/auth/me"), 401, "logged-out session")


def run(result, save, photos):
    with TemporaryDirectory(prefix="bridgeinspect-local-check-") as directory:
        settings = Settings(database=Path(directory) / "test.sqlite3",
                            inference_mode="local_cpu_validation",
                            inspection_timeout_seconds=200)
        app = application(settings)
        with TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 51000),
                        headers={"Origin": ORIGIN}, raise_server_exceptions=False) as client:
            require(client.get("/api/health"), 200, "health")
            require(client.get("/login"), 200, "built login page")
            require(client.get("/api/auth/me"), 401, "anonymous session")
            check(result, "health_login_page_and_anonymous_gate")
            admin_pass, engineer_pass = token_urlsafe(24), token_urlsafe(24)
            admin_email, engineer_email = "admin@example.test", "engineer@example.test"
            admin = Registration(full_name="Local QA Admin", email=admin_email, password=admin_pass)
            check(result, "temporary_administrator_bootstrapped", bool(app.state.auth.accounts.create(
                admin, PASSWORDS.hash(admin_pass), uuid4().hex, role="administrator", status="active", bootstrap=True)))
            require(client.post("/api/auth/register", json={"full_name": "Local QA Engineer",
                "email": engineer_email, "password": engineer_pass}), 202, "register pending engineer")
            require(client.post("/api/auth/login", json={"email": engineer_email, "password": engineer_pass}),
                    401, "pending engineer login blocked")
            check(result, "pending_account_blocked")
            check(result, "admin_login", login(client, admin_email, admin_pass)["role"] == "administrator")
            users = require(client.get("/api/admin/users"), 200, "admin users").json()
            engineer = next(user for user in users if user["email"] == engineer_email)
            require(client.patch("/api/admin/users/" + engineer["user_id"], json={"status": "active"}),
                    200, "approve engineer")
            logout(client)
            check(result, "engineer_login", login(client, engineer_email, engineer_pass)["role"] == "engineer")
            require(client.get("/api/admin/users"), 403, "engineer cannot administer users")
            check(result, "role_isolation")
            save()
            if not photos:
                logout(client)
                check(result, "signout_revokes_session")
                return

            deadline = monotonic() + 120
            while True:
                info = require(client.get("/api/system/info"), 200, "model readiness").json()
                result["readiness"] = info["readiness"]
                if info["readiness"]["accepts_inspections"]:
                    break
                if info["readiness"]["status"] != "initializing" or monotonic() >= deadline:
                    save()
                    raise Failure("Real model is not ready; no synthetic substitution performed.")
                sleep(2)
            check(result, "real_model_mode", info["inference_mode"] == "local_cpu_validation" and not info["synthetic"])
            for i, (path, expected) in enumerate(photos):
                result["stage"] = f"image_{i+1}_preflight"
                data = path.read_bytes()
                checksum = hashlib.sha256(data).hexdigest()
                check(result, f"image_{i+1}_unchanged", checksum == result["selection"][i]["sha256"])
                key = str(uuid4())
                def upload():
                    return client.post("/api/inspections",
                        files={"file": ("photo_" + str(i+1) + path.suffix.lower(), data,
                                        "image/png" if path.suffix.lower() == ".png" else "image/jpeg")},
                        headers={"Idempotency-Key": key})
                trace = {"image": i+1, "snapshot": memory_advisory()}
                result.setdefault("diagnostics", []).append(trace)
                app.state.service.backend.diagnostics = trace
                save()
                waiting = perf_counter()
                try:
                    wait_for_memory(trace)
                finally:
                    trace["wait_seconds"] = perf_counter() - waiting
                result["stage"] = f"image_{i+1}_upload"
                save()
                start = perf_counter()
                response = upload()
                elapsed = round(perf_counter() - start, 3)
                if response.status_code != 201:
                    result["failed_upload"] = {"image": i+1, "seconds": elapsed, "http_status": response.status_code,
                                               "error_code": response.json().get("error", {}).get("code")}
                    save()
                report = require(response, 201, "real image upload").json()["report"]
                result.setdefault("reports", []).append(report)
                result["stage"] = f"image_{i+1}_verification"
                save()
                check(result, f"image_{i+1}_real_and_hash_verified",
                      report["run_kind"] == "model" and report["inference_mode"] == "local_cpu_validation"
                      and report["image_sha256"] == checksum and report["adapter_sha256"] == ADAPTER_SHA256)
                observed = report["vision"]["observation"]["damage_types"]
                answers = report["target_review"]["predictions"]
                trace["screening_notes"] = report["target_review"].get("screening_notes")
                trace["inference_provenance"] = report["inference_provenance"]
                trace["adapter_sha256"] = report["adapter_sha256"]
                positives = [k for k, v in answers.items() if v == "yes"]
                row = {"image": i+1, "image_sha256": checksum, "expected_development_labels": expected,
                       "detector": answers, "detector_agreement": agreement(positives, expected),
                       "detector_abstentions": [k for k, v in answers.items() if v == "uncertain"],
                       "report_agreement": agreement(set(observed) & set(answers), expected),
                       "report_abstained": "uncertain" in observed,
                       "severity_reason": report["visual_severity"]["justification"],
                       "references": len(report["retrieved_engineering_references"]),
                       "reported_damage": observed, "expected_labels_detected": [x for x in expected if x in observed],
                       "severity": report["visual_severity"]["level"], "seconds": elapsed,
                       "inspection_id": report["inspection_id"], "request_id": response.headers.get("x-request-id")}
                result["images"].append(row)
                save()
                if len(photos) == 1:
                    logout(client)
                    check(result, "single_upload_only")
                    return
                result["stage"] = f"image_{i+1}_replay"
                save()
                start = perf_counter()
                replay = require(upload(), 200, "idempotency replay")
                row["replay_seconds"] = round(perf_counter() - start, 3)
                check(result, f"image_{i+1}_replay_preserves_report", replay.json()["report"] == report
                      and replay.headers.get("idempotency-replayed") == "true")
                print(f"Image {i+1} completed: {elapsed:.2f}s; severity {row['severity']}", flush=True)
                save()
            a, b = [item["inspection_id"] for item in result["images"]]
            check(result, "distinct_saved_reports", a != b)
            result["stage"] = "logout_and_retrieval"
            save()
            logout(client)
            for identifier in (a, b):
                require(client.get("/api/inspections/" + identifier), 401, "signed-out inspection")
            login(client, engineer_email, engineer_pass)
            for item, original in zip(result["images"], result["reports"], strict=True):
                saved = require(client.get("/api/inspections/" + item["inspection_id"]), 200, "saved report").json()["report"]
                check(result, "saved_image_" + str(item["image"]), saved == original)
                save()
            check(result, "signout_and_history_persistence")
            comparisons = []
            for order, (x, y) in zip(("AB", "BA"), ((a, b), (b, a))):
                result["stage"] = "compare_" + order
                save()
                comparison = require(client.get("/api/inspections/compare",
                    params={"first_id": x, "second_id": y}), 200, "compare").json()
                result.setdefault("orders", {})[order] = comparison
                check(result, order + "_saved_order", [i["inspection_id"] for i in comparison["inspections"]] == [x, y])
                lines = comparison["explanation"]
                check(result, order + "_three_lines", len(lines) == 3 and all(
                    line.strip() and len(line.splitlines()) == 1 for line in lines))
                check(result, order + "_review", comparison["basis"] == "model" and comparison["human_inspector_review_required"])
                if any(item["severity"] == "Uncertain" for item in result["images"]):
                    check(result, order + "_withheld", comparison["status"] == "review_required"
                          and comparison["higher_review_priority"] is None)
                comparisons.append({"status": comparison["status"], "priority": comparison["higher_review_priority"]})
                result.setdefault("explanations", []).append(comparison["explanation"])
                save()
            result["comparisons"] = comparisons
            check(result, "swap_invariance", comparisons[0] == comparisons[1])
            logout(client)


def browser_check(result):
    import uvicorn
    with TemporaryDirectory(prefix="bridge-browser-") as directory, socket.socket() as sock:
        sock.bind(("127.0.0.1", 5173))
        app = application(Settings(database=Path(directory)/"browser.sqlite3",
                                   inference_mode="local_cpu_validation"))
        server = uvicorn.Server(uvicorn.Config(app, access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 45
            while not server.started:
                if not thread.is_alive() or monotonic() > deadline:
                    raise Failure("Isolated browser server unavailable")
                sleep(.1)
            credentials = {key: token_urlsafe(24) for key in ("admin", "engineer")}
            info = Registration(full_name="Browser QA Admin", email="admin@example.test",
                                password=credentials["admin"])
            check(result, "temporary_admin", app.state.auth.accounts.create(
                info, PASSWORDS.hash(credentials["admin"]), uuid4().hex, role="administrator",
                status="active", bootstrap=True))
            output = subprocess.run(["node", "experiments/portal_browser.cjs"], cwd=ROOT,
                                    input=json.dumps(credentials), text=True, stdout=subprocess.PIPE,
                                    check=True, timeout=120)
            result["browser"] = json.loads(output.stdout)
        finally:
            server.should_exit = True
            thread.join(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--development-pair", action="store_true", help="Run two verified development photos.")
    modes.add_argument("--development-single", action="store_true", help="One verified development upload without replay.")
    modes.add_argument("--browser", action="store_true", help="Check the built portal with local Playwright.")
    args = parser.parse_args()
    folder = ROOT / "outputs" / "dot-local-check" / ("run-" + uuid4().hex[:12])
    folder.mkdir(parents=True)
    result = {"status": "running", "mode": "local_cpu_validation", "checks": {}, "images": [],
              "limitations": "Development labels test detection only. No independent severity or priority labels."}
    def save():
        pending = folder / "results.tmp"
        pending.write_text(json.dumps(result, indent=2), encoding="utf-8")
        pending.replace(folder / "results.json")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("Results:", folder.relative_to(ROOT), flush=True)
    started = perf_counter()
    try:
        if args.browser:
            browser_check(result)
        else:
            photos = development_pair(single=args.development_single) if args.development_pair or args.development_single else []
            if photos:
                result["selection"] = [{"id": path.stem, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                       for path, _ in photos]
                check(result, "distinct_inputs", len({r["sha256"] for r in result["selection"]}) == len(photos))
                save()
            run(result, save, photos)
        result["stage"] = "complete"
        result["status"] = "completed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["workflow_seconds"] = perf_counter() - started
        save()
    print(json.dumps({k:v for k,v in result.items() if k not in {"diagnostics", "reports", "orders"}}, indent=2), flush=True)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
