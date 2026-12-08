"""Общий контракт аутентификации, конфигураций и пространств одного проекта."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import psycopg
from fastapi import HTTPException
from psycopg import sql
from psycopg.rows import dict_row

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"[a-z][a-z0-9_]{0,48}\Z")
SERVICE_KEY = os.getenv("NIMBUS_SERVICE_KEY", "")


@lru_cache(maxsize=1)
def _identities():
    data = json.loads((ROOT / "data/service_state.json").read_text())
    return {entry["user_id"]: entry for entry in data["identities"]}


def auth(authorization: str | None) -> dict:
    header = (authorization or "").split(" ", 1)
    if len(header) != 2 or header[0].lower() != "bearer" or not header[1]:
        raise HTTPException(401, "Требуется Bearer-токен.")
    tokens = json.loads(os.getenv("NIMBUS_TOKENS", "{}"))
    for user, token in tokens.items():
        if user in _identities() and token and hmac.compare_digest(token.encode(), header[1].encode()):
            return dict(_identities()[user])
    raise HTTPException(401, "Неизвестный токен.")


def scope(headers) -> str:
    ns = headers.get("x-nimbus-namespace", "main")
    controls = any(headers.get(k) for k in ("x-nimbus-config", "x-nimbus-fault"))
    if ns != "main" or controls:
        expected = os.getenv("NIMBUS_EVAL_KEY", "")
        supplied = headers.get("x-eval-key", "")
        if not expected or not hmac.compare_digest(expected.encode(), supplied.encode()):
            raise HTTPException(403, "Требуется ключ оценочного стенда.")
        if ns == "main":
            raise HTTPException(400, "Оценочные настройки доступны в отдельном пространстве.")
    if not NAME.fullmatch(ns):
        raise HTTPException(400, "Некорректное имя пространства.")
    return ns


def configuration(name: str) -> dict:
    from . import CONFIGURATIONS
    if name not in CONFIGURATIONS:
        raise ValueError("Неизвестная конфигурация")
    return json.loads((ROOT / "config" / f"{name}.json").read_text())


@contextmanager
def db(ns: str):
    """Каждая транзакция работает в отдельной схеме только учебной базы."""
    if not NAME.fullmatch(ns):
        raise ValueError("Некорректное имя пространства")
    schema = f"nimbus_{ns}"
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row, connect_timeout=6) as conn:
        if not conn.execute("SELECT to_regnamespace(%s) IS NOT NULL AS ok", (schema,)).fetchone()["ok"]:
            key = int.from_bytes(hashlib.sha256(schema.encode()).digest()[:8], "big", signed=True)
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (key,))
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, nimbus_ext, pg_catalog").format(sql.Identifier(schema)))
        yield conn
