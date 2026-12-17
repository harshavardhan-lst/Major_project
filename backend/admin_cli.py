"""Back up/migrate an inspection database and bootstrap its first administrator."""

import argparse
from contextlib import closing
from getpass import GetPassWarning, getpass
from pathlib import Path
import sqlite3
from uuid import uuid4
import warnings

from pydantic import ValidationError

from .accounts import AccountStore
from .auth import PASSWORDS
from .auth_schemas import Registration
from .config import Settings
from .database import InspectionStore


def backup_database(database: Path, backup: Path):
    source = database.resolve(strict=True)
    backup = backup.resolve()
    backup.parent.mkdir(parents=True, exist_ok=True)
    # Create exclusively before opening the SQLite target.
    with backup.open("xb"):
        pass
    try:
        with (
            closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as existing,
            closing(sqlite3.connect(backup)) as copy,
        ):
            existing.backup(copy)
            if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("The backup did not pass integrity checking.")
    except BaseException:
        backup.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    migrate = commands.add_parser("migrate")
    migrate.add_argument("--backup", required=True, type=Path)
    bootstrap = commands.add_parser("bootstrap-admin")
    bootstrap.add_argument("--name", required=True)
    bootstrap.add_argument("--email", required=True)
    arguments = parser.parse_args()
    settings = Settings.from_env()

    if arguments.action == "migrate":
        try:
            backup_database(settings.database, arguments.backup)
            InspectionStore(settings.database, allow_legacy=True)
        except (OSError, sqlite3.Error) as exc:
            parser.exit(1, f"Migration stopped: {exc}\n")
        print("Database backup passed verification. Schema version 3 is ready.")
        return

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            password = getpass("Administrator passphrase: ")
            confirmation = getpass("Confirm passphrase: ")
    except (GetPassWarning, EOFError):
        parser.exit(1, "Use an interactive terminal with hidden passphrase entry.\n")
    if password != confirmation:
        parser.exit(1, "The passphrases did not match.\n")
    try:
        info = Registration(full_name=arguments.name, email=arguments.email, password=password)
        InspectionStore(settings.database)
        user_id = AccountStore(settings.database).create(
            info, PASSWORDS.hash(password), uuid4().hex, role="administrator", status="active", bootstrap=True,
        )
    except ValidationError:
        parser.exit(1, "Enter a valid name, email, and a 15–128 character passphrase.\n")
    except (OSError, sqlite3.Error) as exc:
        parser.exit(1, f"Administrator setup stopped: {exc}\n")
    if not user_id:
        parser.exit(1, "An active administrator or the supplied account already exists.\n")
    print(f"Administrator created. Account ID {user_id}.")


if __name__ == "__main__":
    main()
