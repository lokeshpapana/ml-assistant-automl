# Private cloud account and storage

This optional mode uses Supabase Auth for a verified owner account, Supabase
Postgres for project summaries/dataset receipts, and a private Storage bucket
for explicitly selected uploaded dataset bytes. Local mode, SQLite, DuckDB,
training, previous artifacts and Cloudflare owner Access remain unchanged.
This is one owner per AutoML server, not a public multi-tenant service: the
current singleton orchestrator and local database/working artifacts are shared.
Do not enable public signup or authorize a second identity on this process.
Separate per-tenant compute and data namespaces are required before doing so.

## Configure on a free test project

1. Use a dedicated Supabase Free project; confirm the organization is on Free.
   Create or invite the intended owner in Authentication > Users and confirm
   the email. Record the user's UUID (not the email as an authorization key).
   Disable public signups for the private deployment.
2. Run `infrastructure/supabase/001_private_backups.sql` once in that project's
   SQL editor. It creates two RLS tables and a nonpublic, owner-scoped bucket.
   It does not modify existing application tables. Do not apply it to a shared
   legacy schema without checking for existing table/bucket/policy names.
3. Set the three process environment variables in the host's secret/config
   manager: `AUTOML_SUPABASE_URL` (standard https project URL),
   `AUTOML_SUPABASE_PUBLISHABLE_KEY` (not a service-role/secret key),
   `AUTOML_SUPABASE_OWNER_ID` (the verified Auth user UUID).
   The process must restart for deployment configuration changes; never put
   credentials or account configuration in Git. Do not use an owner-password
   launcher check as a cloud authentication test. Start uvicorn on loopback
   as with the existing private deployment profile.
4. Visit the login page using the named HTTPS Cloudflare Access origin or
   local loopback. Sign in with the provisioned account. The app confirms
   identity with the Supabase Auth server and restricts the local workspace
   to that exact user UUID. Access tokens remain server-side; the browser
   receives an HttpOnly opaque session expiring no later than the provider
   token (maximum one hour). Logout invalidates the local session; the app
   does not retain refresh tokens.
5. Open **Cloud storage**. Choose a project or specific uploaded dataset,
   confirm the transfer and click Back up. Project summaries include names,
   descriptions, dataset metadata, and numeric run metrics only. Dataset
   backups include the original file bytes up to 10 MiB and SHA-256 receipt.
   Nothing is uploaded automatically on login, upload or training. All
   existing files stay local. Backups are verified through actual API response
   and dataset byte readback; lists are limited to 100 records per type.
   Cloud backups are not automatic full workspace restore or migration.
   A failed cloud write does not change local records; retry may verify an
   already-uploaded content-addressed object. No auto-delete of old versions.

For a separate dedicated private host, the existing SQLAlchemy
`DATABASE_URL` setting also supports PostgreSQL. A direct Supabase Postgres
connection for the operational database needs its own least-privilege
database credentials, schema initialization and migration/recovery validation.
That is separate from the explicit backups above; never point an existing
local database at cloud storage silently.

## Cloudflare's complementary role

- Keep the existing named Cloudflare Tunnel and verified Access identity
  gate for private HTTPS ingress; see CLOUDFLARE_OWNER_DEPLOYMENT.md. Use
  the same intended owner, not an Access Bypass policy. The origin stays
  loopback-only and validates a signed Access assertion.
- Optionally enable Turnstile for login abuse protection: create a widget
  restricted to the named hostname and configure
  `AUTOML_TURNSTILE_SITE_KEY`, `AUTOML_TURNSTILE_SECRET_KEY`,
  `AUTOML_TURNSTILE_HOSTNAME`. All three or none. The login form renders the
  widget; the server checks the token, expected hostname and action via
  Siteverify before contacting Supabase. A missing or invalid token fails
  closed. Keep the secret server-side. No challenge solving by the app.
- Configure an edge cache bypass for the private app; responses are
  no-store already. Never cache login, API results, files or WebSockets.
- Existing optional Cloudflare Workers AI remains separate from storage
  and training. Keep explicit provider consent and no paid fallback.
  Python training must stay on a capable always-running host.
- No paid upgrades, DNS/tunnel changes or real data transfers are performed
  by source installation. Check actual Free plan, quotas and live host.

Official documentation:
- https://supabase.com/docs/guides/auth/passwords
- https://supabase.com/docs/guides/auth/managing-user-data
- https://supabase.com/docs/guides/storage/security/access-control
- https://developers.cloudflare.com/turnstile/get-started/server-side-validation/
- https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/

Before declaring production readiness, test verified owner sign-in, wrong
account/anonymous denial, session expiry and logout, both RLS policies with
two disposable identities, upload/readback using synthetic data, actual
browser behavior, and protected ingress. The offline tests simulate the
Supabase interface; they do not prove a deployed Supabase project.

## Optional Google / GitHub verified social sign-in

This does not replace the working password path. The app uses a one-time,
server-side PKCE verifier and an HttpOnly Lax flow cookie; the callback exchanges
the code through Supabase, independently retrieves the verified user, checks the
exact existing owner UUID and selected provider identity, then issues the same
opaque local session. No Google/GitHub access tokens are retained, nor are
repository, Drive or other unrelated permissions requested.

Before enabling a provider:
- Create that provider's OAuth application (Google Auth Platform OAuth web
  client or a GitHub OAuth App) with the callback shown in **Supabase
  Authentication → Sign In / Providers**. Enter its client ID and secret in
  Supabase, not this source repository. Google may require consent-screen
  branding / test users. GitHub should provide a verified email matching the
  intended existing account. Do not enable arbitrary public signup or manual
  linking to make a different account work.
- Add the exact application callback, e.g.
  `http://127.0.0.1:8769/auth/oauth/callback` for local review, to Supabase's
  Redirect URLs. For deployment use the exact verified HTTPS Cloudflare origin
  and callback. No wildcard redirects. Keep site URL appropriate for the deployment.
- Set `AUTOML_SUPABASE_OAUTH_PROVIDERS=google,github` (only actually configured
  providers) and `AUTOML_SUPABASE_OAUTH_ORIGIN` to the precise loopback or HTTPS
  origin. Run a single process for the in-memory five-minute PKCE flow state.
  Do not log callback query strings (e.g. uvicorn `--no-access-log`).
- Verify each provider's live consent and return, exact owner UUID, expired or
  replayed code rejection, wrong account denial, logout, and a cloud storage
  receipt. Offline HTTP mocks are not evidence of live provider configuration.

References: [Google setup](https://supabase.com/docs/guides/auth/social-sign-in/auth-google),
[GitHub setup](https://supabase.com/docs/guides/auth/social-sign-in/auth-github),
[PKCE](https://supabase.com/docs/guides/auth/sessions/pkce-flow),
[redirect URLs](https://supabase.com/docs/guides/auth/redirect-urls).
