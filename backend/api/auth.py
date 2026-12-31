"""Owner login/logout UI with an optional verified Supabase account."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from backend.auth import COOKIE, SESSION_SECONDS, owner_auth
from backend.supabase_cloud import cloud_config
from backend import turnstile

router = APIRouter(include_in_schema=False)


def _login_page(error: str = "", status: int = 200) -> HTMLResponse:
    try:
        cloud = cloud_config() is not None
    except ValueError:
        cloud = True
    # Only constant messages are provided here, never untrusted input.
    page = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Sign in · AutoML</title>
<style>
body{font:16px system-ui;color:#e7e8ef;background:#11131c;min-height:100vh;display:grid;place-items:center;margin:0}
main{width:min(360px,85vw);background:#202433;border:1px solid #43485d;border-radius:12px;padding:28px}
label,input,button{display:block;width:100%;box-sizing:border-box}input,button{padding:12px;margin:8px 0 16px;border-radius:8px;font:inherit}
input{background:#11131c;color:#fff;border:1px solid #777}button{background:#7767f3;color:white;border:0;font-weight:bold}
p{color:#c5c8d3;line-height:1.5}.error{color:#ffb4a9}
</style></head><body><main><h1>AutoML Workspace</h1><p>Sign in to your private local workspace.</p>
<p class="error" role="alert">ERROR</p>
<form action="/auth/login" method="post">
<label for="password">Owner password</label><input id="password" name="password" type="password" autocomplete="current-password" required maxlength="512">
<button type="submit">Sign in</button></form><p>First-time setup is performed from the local launcher. No external account is required.</p>
</main></body></html>""".replace("ERROR", error)
    if cloud:
        page = page.replace("Sign in to your private local workspace.", "Sign in with your authorized Supabase account.")
        page = page.replace('<label for="password">Owner password</label>', '<label for="email">Email</label><input id="email" name="email" type="email" autocomplete="username" required maxlength="254"><label for="password">Password</label>')
        page = page.replace("First-time setup is performed from the local launcher. No external account is required.", "For this private workspace, only one verified account is authorized. Contact the workspace owner for access.")
    csp = "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    try:
        challenge = turnstile.config()
    except ValueError:
        challenge = None
        status = 503
        page = page.replace('</form>', '<p class="error">Login protection is misconfigured.</p></form>')
    if challenge:
        page = page.replace('</head>', '<script src="https://challenges.cloudflare.com/turnstile/v0/api.js" async defer></script></head>')
        page = page.replace('<button type="submit">', '<div class="cf-turnstile" data-sitekey="' + challenge.site_key + '" data-action="automl_login"></div><button type="submit">')
        csp += "; script-src https://challenges.cloudflare.com; frame-src https://challenges.cloudflare.com"
    return HTMLResponse(page, status_code=status, headers={"Content-Security-Policy": csp})


@router.get("/auth/login")
async def login_page(request: Request):
    if owner_auth.valid(request.cookies.get(COOKIE)):
        return RedirectResponse("/static/workspace.html", status_code=303)
    return _login_page("" if owner_auth.configured() else "Sign-in configuration is incomplete. Check workspace setup.")


@router.post("/auth/login")
async def login(request: Request):
    # Accept only the tiny form generated above. Bound memory before parsing.
    if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
        return _login_page("Invalid login request.", 400)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 8192:
            return _login_page("Invalid login request.", 400)
        body.extend(chunk)
    from urllib.parse import parse_qs
    try:
        fields = parse_qs(body.decode("utf-8"), max_num_fields=3, strict_parsing=True)
        values = fields.get("password", [])
        emails = fields.get("email", [])
        challenges = fields.get("cf-turnstile-response", [])
        if len(values) != 1 or len(values[0].encode("utf-8")) > 512 or len(emails) > 1 or len(challenges) > 1 or set(fields) - {"email", "password", "cf-turnstile-response"}:
            raise ValueError
    except (ValueError, UnicodeError):
        return _login_page("Invalid login request.", 400)
    try:
        challenge = turnstile.config()
    except ValueError:
        return _login_page("Login protection unavailable.", 503)
    if challenge and not await turnstile.verify(challenge, challenges[0] if challenges else ""):
        return _login_page("Verification failed. Please try again.", 403)
    token, code = await owner_auth.authenticate(values[0], emails[0] if emails else "")
    if not token:
        messages = {401: "Incorrect credentials or account not authorized.", 429: "Too many attempts. Try again in one minute.",
                    503: "Sign-in unavailable. Check the workspace configuration."}
        return _login_page(messages.get(code, "Unable to sign in."), code)
    owner_auth.revoke(request.cookies.get(COOKIE))
    response = RedirectResponse("/static/workspace.html", status_code=303)
    identity = owner_auth.cloud_identity(token)
    response.set_cookie(COOKIE, token, max_age=identity.expires_in if identity else SESSION_SECONDS, httponly=True, samesite="strict",
                        secure=request.url.scheme == "https", path="/")
    return response


@router.get("/auth/status")
async def status(request: Request):
    return JSONResponse({"authenticated": owner_auth.valid(request.cookies.get(COOKIE))})


@router.post("/auth/logout")
async def logout(request: Request):
    owner_auth.revoke(request.cookies.get(COOKIE))
    response = RedirectResponse("/auth/login", status_code=303)
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict",
                           secure=request.url.scheme == "https")
    return response
