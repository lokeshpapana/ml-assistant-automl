# AutoML private owner login

This is a local, single-owner prototype, not a public web service or a multi-user system.
Hush is unchanged and remains account-free. AutoML does not need an external identity
provider, payment, new Python package, API credential or an LLM account for sign-in.

## First run (private cloud checkout)

Use an interactive terminal in this source directory. The existing environment must
already contain the project's dependencies as documented in CLOUD_HANDOFF.md.

    ./Run-Cloud-Demo.sh --check
    ./Run-Cloud-Demo.sh --setup-auth
    ./Run-Cloud-Demo.sh

Choose your own password of at least 12 characters. It is entered twice without echo
and is not put in browser storage, source control, commands or logs. Setup refuses
to replace any existing verifier. The launcher checks that a valid verifier exists
before bringing up the server. Then use the printed loopback URL in a browser. The
workspace requires login and has a visible Sign out button.

On Windows, use the project's Python directly in an interactive terminal:

    python -m backend.auth --setup
    python -m backend.auth --check
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8765

Then visit http://127.0.0.1:8765/static/workspace.html.

The verifier is stored by default in the account's home folder as
.automl-owner-auth.json. Optional AUTOML_AUTH_FILE specifies a separate owner verifier
for an instance. Keep this outside the repository and restrict OS access to the
owner. POSIX permissions must be owner-only (0600). On Windows rely on your account's
private file ACL; the POSIX permission test does not apply. To intentionally reset a
forgotten password, stop the server, separately back up or remove the owner verifier
under your control, run setup again, and restart. There is no default password,
public self-registration, reset-email service or remote login. Never share the
verifier or enter the password in chat.

## Security behavior

- The server stores only a random salt and an scrypt-derived verifier, never plaintext.
- Authentication produces an unguessable, server-side session (up to 8-hour
  absolute lifetime, maximum 16 outstanding sessions); it is carried in an HttpOnly,
  SameSite=Strict cookie. Logout revokes the session and an already-open WebSocket
  closes promptly. Restart invalidates every session.
- API endpoints, static workspace and documentation, dataset uploads, saved model
  download and prediction, and WebSocket handshakes require owner authentication.
  The only public loopback surfaces are login, a Boolean auth status and basic health.
- All network mutations and WebSocket handshakes require the exact same origin.
  Cross-origin CORS is removed. Remote peers and non-loopback Host values are denied.
  Five failed login attempts in a minute trigger an instance-level throttle.
- The in-process agent bridge propagates the current authenticated session through
  a private ASGI context (not an HTTP header or reusable external token). It refuses
  calls when no valid owner session exists. Invalid project/session context does not
  silently fall back to unscoped chat; an explicitly project-scoped socket refuses
  a mismatched project for chat/start. Exact saved-run prediction remains scoped to
  the matching project/session and never silently uses a different model.
- Scope: one local account has access to **all its projects**. This is not an
  authorization boundary between multiple users, and existing global orchestrator
  state and classic whole-workspace APIs are intentionally still owner-visible.
  Authentication does not cancel previously authorized background training simply
  because the owner signs out. No production TLS, deployment proxy, distributed
  rate-limit/session backend or cross-account isolation is implemented.
- The private launcher binds loopback only, uses one server worker and no proxy.
  Do not expose or reverse-proxy this prototype to the internet. Treat other local
  processes and OS users as outside the protection boundary; localhost cookies
  are not isolated by port. HTTPS cookies are marked Secure when HTTPS is used,
  but the supported loopback prototype is HTTP. Public exposure requires a
  substantially different deployment review.

## Reproducible, no-user-data checks

Use the existing project's venv and run from this source root:

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_owner_auth.py tests/test_main.py tests/test_action_first.py
    PYTHONPATH=. .venv/bin/python scripts/smoke_cloud_launcher.py
    PYTHONPATH=. .venv/bin/python scripts/smoke_action_ui.py

The live scripts create a disposable test password, verifier, SQLite database,
uploads, model outputs and loopback port, then stop the process. The browser test
additionally requires a real locally installed Chromium/Chrome or Edge plus
Playwright. No existing account/password/dataset/provider is read by the tests.
Historical browser acceptance documents and manifests in the source root describe
the earlier unauthenticated checkpoint only; the new owner login has its own
handoff manifest and verification record.

For a separately reviewed named Cloudflare Access deployment candidate, see CLOUDFLARE_OWNER_DEPLOYMENT.md. The default local launcher and its loopback-only security assumptions remain unchanged.
