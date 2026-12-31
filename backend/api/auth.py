"""Owner login/logout UI; no registration, cloud identity or password storage."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from backend.auth import COOKIE, SESSION_SECONDS, owner_auth

router = APIRouter(include_in_schema=False)


def _login_page(error: str = "", status: int = 200) -> HTMLResponse:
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
    return HTMLResponse(page, status_code=status, headers={
        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    })


@router.get("/auth/login")
async def login_page(request: Request):
    if owner_auth.valid(request.cookies.get(COOKIE)):
        return RedirectResponse("/static/workspace.html", status_code=303)
    return _login_page("" if owner_auth.configured() else "Owner setup is required. Run the local setup command first.")


@router.post("/auth/login")
async def login(request: Request):
    # Accept only the tiny form generated above. Bound memory before parsing.
    if request.headers.get("content-type", "").split(";")[0] != "application/x-www-form-urlencoded":
        return _login_page("Invalid login request.", 400)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            return _login_page("Invalid login request.", 400)
        body.extend(chunk)
    from urllib.parse import parse_qs
    try:
        fields = parse_qs(body.decode("utf-8"), max_num_fields=2, strict_parsing=True)
        values = fields.get("password", [])
        if len(values) != 1:
            raise ValueError
    except (ValueError, UnicodeError):
        return _login_page("Invalid login request.", 400)
    token, code = await owner_auth.authenticate(values[0])
    if not token:
        messages = {401: "Incorrect password.", 429: "Too many attempts. Try again in one minute.",
                    503: "Owner setup is required. Run the local setup command first."}
        return _login_page(messages.get(code, "Unable to sign in."), code)
    owner_auth.revoke(request.cookies.get(COOKIE))
    response = RedirectResponse("/static/workspace.html", status_code=303)
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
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
