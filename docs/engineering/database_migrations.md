# Database migrations and legacy ownership

Schema version 2 adds account identity and ownership while preserving existing inspection IDs, timestamps, JSON and Markdown snapshots, and review values. Normal startup creates the schema for a fresh database. A populated schema-v0 or schema-v1 database requires an explicit backup and migration command. Version 1 is the earlier request-key and history-index migration. The CLI applies both steps transactionally for version 0.

| Table or change | Relationship and purpose |
| --- | --- |
| `users` | Unique normalized email, Argon2id hash, role, status, creation/update times, last login, and credential version. |
| `sessions` | Hashed token primary key, user foreign key, independent CSRF token, and absolute expiry. |
| `inspections.owner_id` | Nullable foreign key to users. New API records always have an owner. Existing records start unassigned. |
| `owned_inspection_requests` | Composite key for an engineer and idempotency key. Its foreign key to the report and owner prevents a key from referencing another engineer's report. |
| `inspection_reviews` | Append-only edits with inspection and actor foreign keys, resulting review status, notes and timestamp. The latest review remains on the inspection row. |
| `security_events` | Event timestamp, type, outcome, request ID, and optional actor, target account and legacy inspection references. |
| `inspection_requests` | Prior version-1 bindings remain for preservation. Authenticated replay uses the new owner-scoped table. |

SQLite foreign keys are enabled on runtime connections. Migration verifies foreign-key integrity before committing. User and inspection work use WAL and scoped connections. Password and role transactions, ownership assignment, and report/key persistence use write transactions. An in-flight inspection rechecks the engineer's role and credential version before inference and at commit.

## Back up and migrate

Stop the API cleanly so no new writes arrive between backup and migration. Use a new backup filename in a private directory. SQLite's backup API includes committed WAL content, checks the backup with `integrity_check`, and refuses to overwrite an existing backup.

```powershell
$env:BRIDGE_DB_PATH = 'outputs/backend/inspections.sqlite3'
.\.venv\Scripts\python.exe -m backend.admin_cli migrate --backup 'outputs/backend/backups/pre-phase11de.sqlite3'
```

Start with the resulting database and bootstrap the first administrator. The admin page **Unassigned records** lists IDs and timestamps only. Confirm ownership outside the tool. Then assign the chosen ID to the matching active engineer using the admin page or `POST /api/admin/legacy-inspections/{inspection_id}/assign` with `engineer_id`. The server records the assigning administrator and recipient. Unassigned records are unavailable through ordinary endpoints. Reassignment is outside the current workflow.

## Rollback

If a migration fails before commit, keep the verified backup and investigate the error. To roll back a completed migration, stop the API. Keep the migrated database and any sidecars together so post-migration reports remain recoverable. Copy the verified backup to a **new** filename in the same private storage area and point the earlier compatible application at that file. Do not place the copy beside WAL or SHM files associated with a different database of the same name. Review any writes made after migration before resuming access.

The new authenticated API requires version 2, so a pre-migration restore must be migrated again before it can serve protected requests. Keep database copies and exported reports in access-controlled local storage.
