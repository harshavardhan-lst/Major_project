# BridgeInspect Google sign-in on loopback

The local validation launcher uses `outputs/backend/inspections-test.sqlite3` unless `BRIDGE_DB_PATH` is set. The old default `outputs/backend/inspections.sqlite3` on the development machine contains legacy inspection records and lacks the account schema. Follow the existing backup and migration procedure if those records are needed. A valid session can open the dashboard while history and statistics are unavailable. [Database migrations](database_migrations.md)

1. Open Google Cloud Console, choose a project, and open **Google Auth Platform**. Set the app name to **BridgeInspect AI** and enter your support and developer contact emails.
2. In **Audience**, select **External** for personal Gmail accounts and keep the app in **Testing**. Add the intended Google account as a test user if the console requests it. For a workspace-only project, use **Internal** if available and appropriate.
3. In **Clients**, create an OAuth client of type **Web application** named **BridgeInspect Local**. Add `http://127.0.0.1:8000/api/auth/google/callback` as the authorized redirect URI with no trailing slash. The backend redirect flow leaves **Authorized JavaScript origins** blank. The only scopes used are `openid`, `email`, and `profile`. [Google web-server configuration](https://developers.google.com/identity/protocols/oauth2/web-server)
4. Stop the previous BridgeInspect launcher if it is running. From the project root, enter the client ID and secret in PowerShell and run the local site.

```powershell
$env:BRIDGE_DB_PATH = 'outputs/backend/inspections-test.sqlite3'
$env:BRIDGE_GOOGLE_CLIENT_ID = Read-Host 'Google OAuth client ID'
$googleSecret = Read-Host 'Google OAuth client secret' -AsSecureString
$env:BRIDGE_GOOGLE_CLIENT_SECRET = [System.Net.NetworkCredential]::new('', $googleSecret).Password
Remove-Variable googleSecret
.\.venv\Scripts\python.exe -m backend.local_validation
```

Open `http://127.0.0.1:8000` and choose **Continue with Google**. A first-time Google account appears as a pending engineer under **Administration → Accounts**. An administrator must approve it before the engineer can sign in. Use the original method for an existing account with the same email. Google sessions use the existing role checks and logout flow.

Keep real secrets in the backend process environment or a local secret manager. If running behind a proxy or with a different launcher, omit callback query strings from access logs. If moving to a production origin, register its exact HTTPS callback and use the existing HTTPS application security configuration. [Google OpenID Connect](https://developers.google.com/identity/openid-connect/openid-connect)
