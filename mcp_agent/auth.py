"""Bearer-token authentication for the agent, as one ASGI middleware with a path policy (default deny).

Scopes: "read" (status, config) and "control" (every change, and the MCP endpoint, whose tools can change
the engine). The control token also grants read. Tokens come from the environment (a Kubernetes Secret).
If a token is not configured, requests that need it are refused (fail closed), never allowed.
"""

import hmac
import json
import os
from typing import Optional

OPEN = {("GET", "/health"), ("GET", "/metrics/config")}
READ = {("GET", "/status"), ("GET", "/config"), ("GET", "/autonomic"), ("GET", "/autonomic/decisions")}


def required_scope(method: str, path: str) -> Optional[str]:
    if (method, path) in OPEN:
        return None
    if (method, path) in READ:
        return "read"
    return "control"  # everything else, including /mcp and unknown paths


class TokenAuth:
    def __init__(self, app, read_token: Optional[str] = None, control_token: Optional[str] = None):
        self.app = app
        self.tokens = {
            "read": read_token if read_token is not None else os.getenv("AGENT_READ_TOKEN", ""),
            "control": control_token if control_token is not None else os.getenv("AGENT_CONTROL_TOKEN", ""),
        }

    def _granted(self, presented: str, scope: str) -> bool:
        allowed = ["control"] if scope == "control" else ["read", "control"]
        ok = False
        for name in allowed:
            token = self.tokens[name]
            # compare every candidate (constant time per comparison, no early exit on match)
            ok |= bool(token) and hmac.compare_digest(presented.encode(), token.encode())
        return ok

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        need = required_scope(scope["method"], scope["path"])
        if need is None:
            return await self.app(scope, receive, send)
        header = dict(scope["headers"]).get(b"authorization", b"").decode("latin-1")
        presented = header[7:] if header.lower().startswith("bearer ") else ""
        if not presented:
            return await _deny(send, 401, "missing bearer token")
        if not self._granted(presented, need):
            return await _deny(send, 403, f"token does not grant '{need}'")
        return await self.app(scope, receive, send)


async def _deny(send, status: int, message: str):
    body = json.dumps({"error": message}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    if status == 401:
        headers.append((b"www-authenticate", b'Bearer realm="mcp-agent"'))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
