"""Manual Windows QA tasks. No implicit inference or parallel runs."""
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RUN = [sys.executable, "-m", "experiments.local_portal_check"]
TASKS = {
    "build": [[sys.executable, "-m", "unittest", "discover", "-s", "tests"],
              *[["npm.cmd", "--prefix", "frontend", "run", name] for name in ("test", "lint", "build")]],
    "auth": [RUN, [*RUN, "--browser"]],
    "pair": [[*RUN, "--development-pair"]],
}


def main():
    import msvcrt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    folder = ROOT / "outputs" / "dot-local-check"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "tasks.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            parser.exit(1, "Another QA task is active. Wait for it to finish. Nothing queued.\n")
        for command in TASKS[args.task]:
            print("Running", *command[1:], flush=True)
            status = subprocess.run(command, cwd=ROOT).returncode
            if status:
                return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
