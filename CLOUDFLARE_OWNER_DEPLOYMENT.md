# Cloudflare owner-only AutoML deployment

Status: candidate for an isolated private preview; not public or production-
ready. The existing application and data remain local and unchanged.

## Why a tunnel and not free Workers

This is a full Python FastAPI/SQLAlchemy/scikit-learn app with CPU-heavy model
training and persisted artifacts. Cloudflare Workers Free has 10 ms CPU per
request and 128 MB memory; Workers Python also has ephemeral storage.
Cloudflare Containers require Workers Paid. A named Cloudflare Tunnel can
front a separate always-on compute host at no tunnel fee; it does not supply
the host. Cloudflare Access can restrict a named app to a human owner's
sign-in. A domain already managed in Cloudflare and a reachable compute host
are required for stable publishing. No purchase or plan upgrade is authorized.

## Setup on a dedicated compute host

1. Use this source checkout and install the pinned demo dependencies in a
   dedicated venv. Bind the app only to localhost; keep a separate data directory
   with permissions 0700. Do not copy Windows datasets, keys, model artifacts
   or the existing password verifier. Do not expose a shared personal machine
   or workspace service.
2. In the owner's Cloudflare dashboard create a self-hosted **Access**
   application for the exact owned hostname. Create an Allow policy only for
   the owner's confirmed address, using a verified identity provider or email
   OTP. Do not create Bypass paths or allow everyone. Obtain the actual
   application AUD and team issuer from the dashboard.
3. On the isolated host securely provide these **configuration values**, not
   secrets, from the account:
   ```sh
   export AUTOML_CF_PUBLIC_ORIGIN=https://automl.yourdomain.example
   export AUTOML_CF_ACCESS_ISSUER=https://your-team.cloudflareaccess.com
   export AUTOML_CF_ACCESS_AUD=<actual-64-hex-application-aud>
   export AUTOML_CF_OWNER_EMAIL=<owner-confirmed-email>
   export AUTOML_CF_DATA_DIR=/absolute/private/automl-deploy-data
   ./Run-Cloudflare-Owner.sh --setup-auth
   ./Run-Cloudflare-Owner.sh --check
   ./Run-Cloudflare-Owner.sh
   ```
   The owner privately enters a new 12+ character password in the
   interactive setup. No remote setup, default password or reset route.
4. Create a **named** Tunnel in the same Cloudflare account and connect that
   exact hostname to http://127.0.0.1:8876. Enable Protect with Access on the
   route with the actual team and AUD; preserve the public Host header and
   select HTTPS-only for the browser. Retain the tunnel credential in the
   host's secret store, never in a source file. A catch-all rule must refuse
   all other hostnames. Do not enable public origin ports or direct IP access.
5. Verify unauthenticated and wrong-email HTTP/WS requests are rejected,
   exact owner identity and owner password are required, HTTPS Secure
   cookie, CSRF, logout, expiry, and persistence. Run synthetic classification
   and exact-model prediction; do not upload real user data until review.

The app independently verifies RS256 Access JWT signatures using keys from
the fixed team JWKS URL, exact issuer/audience, expiry, human app-token type,
nonempty subject and exact owner email. Every HTTP route and WebSocket needs
this assertion in named mode, including health/login. It then still requires
the existing owner-only app password/session. It accepts no arbitrary proxy
headers and rejects non-loopback connections. WebSockets close at signed
Access or local session expiry. Default local mode unchanged; partial or
invalid deployment config refuses access.

## Attempt and limitations

The official cloudflared 2026.12.2 binary was SHA256-checked; protected Quick
Tunnel capability was present. An inert fixture-only connection attempt
failed resolving api.trycloudflare.com due to the compute environment's
unreachable direct network. The temporary probe was stopped; no hostname,
real app, dataset or credential was exposed. Quick Tunnels are temporary
and not the named JWT-bound profile above. Do not bypass network restrictions.
Actual live Access, domain, host, provider quota, independent security review
and end-to-end acceptance are required before publication.

Official references:
- https://developers.cloudflare.com/workers/platform/limits/
- https://developers.cloudflare.com/containers/platform/pricing/
- https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/
- https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/
- https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/validating-json/

## Verified offline acceptance
21 tests passed across signed Cloudflare owner identity, loopback owner auth, main/API behavior, action-first workflows and research evidence. Tests used synthetic signing keys and no Cloudflare network. The dedicated launcher passed its configuration and verifier check and refused a Quick Tunnel origin.
