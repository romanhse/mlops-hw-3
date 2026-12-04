"""Private, authenticated HTTP service for authoritative NimbusDesk domain data."""

import hmac
import os

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

from .common import auth, db, scope
from .storage import LostWriteResponse, domain_call
from .tool_models import TOOLS

app = FastAPI(title="NimbusDesk domain tools", version="1.0")


@app.get("/health")
def health():
    with db("main") as conn:
        conn.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.post("/tools/{name}")
def invoke(name: str, request: Request, args: dict = Body(...)):
    expected = os.getenv("NIMBUS_SERVICE_KEY", "").encode()
    supplied = request.headers.get("x-service-key", "").encode()
    if not expected or not hmac.compare_digest(supplied, expected):
        raise HTTPException(403, "Service authentication required")
    identity = auth(request.headers.get("authorization"))
    ns = scope(request.headers)
    try:
        return domain_call(ns, identity, name, args, fault=request.headers.get("x-nimbus-fault"))
    except LostWriteResponse:
        # A real HTTP client receives an incomplete message and RemoteProtocolError after commit.
        # The isolated evaluator explicitly opts into this fault; a replay returns the persisted ticket.
        return StreamingResponse(iter([b"{"]), media_type="application/json", headers={"Content-Length": "128"})


@app.get("/schemas")
def schemas():
    return {name: {"arguments": arg.model_json_schema(), "result": result.model_json_schema()}
            for name, (arg, result) in TOOLS.items()}
