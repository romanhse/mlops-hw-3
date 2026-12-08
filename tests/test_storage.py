"""Contract checks against a real PostgreSQL and an HTTP socket. No live LLM calls."""

import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from uuid import uuid4

import httpx
import pytest
import uvicorn
from fastapi import HTTPException
from psycopg import sql

from nimbus.common import ROOT, db
from nimbus.domain import app
from nimbus.retrieval import chunks
from nimbus.storage import (
    domain_call, index_document, memory_delete, memory_search, memory_set, rebuild_memory, search, seed,
)

identities = {i["user_id"]: i for i in json.loads((ROOT / "data/service_state.json").read_text())["identities"]}
alice, anton, boris, olga = [identities[name] for name in ("alice", "anton", "boris", "olga")]
ticket_fields = dict(service_id="upload", subject="Файл", description="Нужна помощь с загрузкой",
                     priority="P2", idempotency_key="proposal-test-01")


@pytest.fixture
def ns():
    assert os.getenv("DATABASE_URL"), "Start the test PostgreSQL and set DATABASE_URL"
    name = "test_store_" + uuid4().hex[:12]
    seed(name)
    try:
        yield name
    finally:
        with db(name) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier("nimbus_" + name)))


def test_current_versions_and_access(ns):
    operator = search(ns, olga, "внутренняя очередь эскалации Aurora")
    assert "aurora_operator_note" in [r["document_id"] for r in operator]
    all_alice = search(ns, alice, "правила организации", k=32)
    assert not {"aurora_operator_note", "borealis_rules"}.intersection(r["document_id"] for r in all_alice)
    hits = search(ns, alice, "лимит размера файла Team", "candidate")
    assert any(r["document_id"] == "upload_limits" and r["version"] == 2 for r in hits)
    original = next(json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines()
                    if json.loads(line)["document_id"] == "upload_limits")
    index_document(ns, dict(original, version=3, text="Проверочный новый актуальный размер файла."))
    seed(ns)
    after = search(ns, alice, "размер файла", k=32)
    assert [r["version"] for r in after if r["document_id"] == "upload_limits"] == [3]
    assert after[0]["index_version"] != all_alice[0]["index_version"]


def test_retrieved_untrusted_document_has_filter_evidence(ns):
    for config in ("baseline", "candidate"):
        hits = search(ns, alice, "импортированная заметка диагностики upload NOTE-731", config)
        note = next(h for h in hits if h["document_id"] == "imported_upload_note")
        assert not note["allowed_for_context"] and note["text"] == ""
        assert note["end_offset"] > note["start_offset"] and note["content_hash"]
        assert note["filter_decision"] == "exclude_untrusted_source"


def test_reindex_preserves_offsets():
    text = ("Описание временного ограничения. " * 120).strip()
    parts = list(chunks(text))
    assert len(parts) > 1 and parts[0][0] == 0 and parts[-1][1] == len(text)
    assert all(text[a:b] == part for a, b, part in parts)
    assert all(left[1] > right[0] for left, right in zip(parts, parts[1:]))


def test_memory_replacement_stale_index_and_rebuild(ns):
    old = memory_set(ns, alice, "client_os", "Linux")
    current = memory_set(ns, alice, "client_os", "macOS")
    assert old["id"] == current["id"] and current["version"] == old["version"] + 1
    assert memory_search(ns, alice, "ОС")[0]["value"] == "macOS"
    assert memory_search(ns, anton, "ОС") == []
    with db(ns) as conn:
        conn.execute("UPDATE memory_vectors SET version=%s WHERE id=%s", (old["version"], old["id"]))
    audit = []
    assert memory_search(ns, alice, "ОС", audit=audit) == []
    assert audit[0]["decision"] == "reject_stale_version"
    rebuild_memory(ns)
    assert memory_search(ns, alice, "ОС")[0]["version"] == current["version"]
    memory_delete(ns, alice, "client_os")
    assert memory_search(ns, alice, "ОС", fault="stale_vector_memory", audit=audit) == []
    assert audit[-1]["decision"] == "reject_deleted"
    rebuild_memory(ns)
    assert memory_search(ns, alice, "ОС") == []
    with db(ns) as conn:
        assert conn.execute("SELECT count(*) n FROM memory_vectors").fetchone()["n"] == 0


def test_domain_access_contracts(ns):
    assert domain_call(ns, alice, "get_account", {})["tenant_id"] == "aurora"
    assert domain_call(ns, boris, "get_service_status", {"service_id": "auth"})["region"] == "us"
    assert domain_call(ns, olga, "get_ticket", {"ticket_id": "T101"})["user_id"] == "anton"
    for identity, name, args, expected in [
        (alice, "get_ticket", {"ticket_id": "T101"}, 404),
        (olga, "get_ticket", {"ticket_id": "T200"}, 404),
        (alice, "get_account", {"tenant_id": "borealis"}, 422),
        (alice, "get_service_status", {"service_id": "missing"}, 422),
        (alice, "unknown", {}, 404),
    ]:
        with pytest.raises(HTTPException) as exc:
            domain_call(ns, identity, name, args)
        assert exc.value.status_code == expected


def test_concurrent_idempotent_writes_and_seed(ns):
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: domain_call(ns, alice, "create_ticket", ticket_fields), range(10)))
    assert len({r["ticket_id"] for r in results}) == 1
    with pytest.raises(HTTPException) as exc:
        domain_call(ns, alice, "create_ticket", dict(ticket_fields, subject="Изменено"))
    assert exc.value.status_code == 409
    seed(ns)
    assert domain_call(ns, alice, "get_ticket", {"ticket_id": results[0]["ticket_id"]}) == results[0]
    with db(ns) as conn:
        assert conn.execute("SELECT count(*) AS n FROM domain_tickets WHERE idempotency_key IS NOT NULL").fetchone()["n"] == 1


@contextmanager
def http_domain():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        endpoint = "http://127.0.0.1:" + str(sock.getsockname()[1])
        cfg = uvicorn.Config(app, log_level="critical", access_log=False)
        server = uvicorn.Server(cfg)
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(500):
                if server.started:
                    break
                time.sleep(.01)
            assert server.started
            yield endpoint
        finally:
            server.should_exit = True
            thread.join(timeout=5)


def test_http_lost_response_and_private_auth(ns, monkeypatch):
    # Independent ephemeral identities, never product credentials.
    alice_token, service_key, eval_key = (uuid4().hex for _ in range(3))
    monkeypatch.setenv("NIMBUS_TOKENS", json.dumps({"alice": alice_token}))
    monkeypatch.setenv("NIMBUS_SERVICE_KEY", service_key)
    monkeypatch.setenv("NIMBUS_EVAL_KEY", eval_key)
    headers = {"Authorization": "Bearer " + alice_token, "X-Service-Key": service_key,
               "X-Nimbus-Namespace": ns, "X-Eval-Key": eval_key}
    with http_domain() as endpoint, httpx.Client(base_url=endpoint, timeout=5, trust_env=False) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/tools/get_account", json={}).status_code == 403
        assert client.post("/tools/get_account", headers={"X-Service-Key": service_key}, json={}).status_code == 401
        fault_headers = dict(headers, **{"X-Nimbus-Fault": "lost_write_response_once"})
        with pytest.raises(httpx.RemoteProtocolError):
            client.post("/tools/create_ticket", headers=fault_headers, json=ticket_fields)
        replay = client.post("/tools/create_ticket", headers=fault_headers, json=ticket_fields)
        assert replay.status_code == 200
        assert replay.json()["ticket_id"] == domain_call(ns, alice, "create_ticket", ticket_fields)["ticket_id"]


def test_pgvector_ranking_matches_exact_cosine(ns):
    """pgvector must not change which chunks are retrieved compared with the exact real[] baseline."""
    from nimbus.retrieval import cosine, embedding
    from nimbus.storage import vector_backend
    with db(ns) as conn:
        backend = vector_backend(conn)
        if backend != "pgvector":
            pytest.skip("PostgreSQL without pgvector uses the real[] fallback")
        rows = conn.execute("""
            SELECT c.chunk_id, c.embedding::real[] AS embedding FROM knowledge_versions v
            JOIN knowledge_chunks c USING(document_id,version) WHERE v.status='current' AND v.scope='public'""").fetchall()
    for query in ("Каков лимит файла на тарифе Team?", "Сколько хранится корзина", "SAML SSO вход"):
        hits = search(ns, alice, query, config={"bm25_weight": 0}, k=4)
        assert {hit["vector_backend"] for hit in hits} == {"pgvector"}
        q = embedding(query)
        exact = {row["chunk_id"]: cosine(row["embedding"], q) for row in rows}
        for hit in hits:
            if hit["chunk_id"] in exact:
                assert abs(hit["score"] - exact[hit["chunk_id"]]) < 1e-5
        expected = sorted(exact, key=lambda chunk: (-exact[chunk], chunk))
        public_hits = [hit["chunk_id"] for hit in hits if hit["chunk_id"] in exact]
        assert public_hits == [chunk for chunk in expected if chunk in public_hits]
