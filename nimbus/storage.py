"""PostgreSQL source of truth, durable embeddings and the domain tool transactions."""

import hashlib
import json
from functools import lru_cache
from uuid import uuid4

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from .common import ROOT, configuration, db
from .retrieval import INDEX_FORMAT, chunks, cosine, embedding, rank
from .tool_models import TOOLS

DDL = """
CREATE TABLE IF NOT EXISTS domain_accounts (tenant_id text PRIMARY KEY, payload jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS domain_statuses (
    region text NOT NULL, service_id text NOT NULL, payload jsonb NOT NULL, PRIMARY KEY(region,service_id));
CREATE TABLE IF NOT EXISTS domain_tickets (
    ticket_id text PRIMARY KEY, tenant_id text NOT NULL, user_id text NOT NULL, payload jsonb NOT NULL,
    idempotency_key text, original_args jsonb, UNIQUE(tenant_id,user_id,idempotency_key));
CREATE TABLE IF NOT EXISTS knowledge_versions (
    document_id text NOT NULL, version int NOT NULL, title text NOT NULL, scope text NOT NULL,
    tenant_id text, status text NOT NULL, source_kind text NOT NULL, content_hash text NOT NULL,
    PRIMARY KEY(document_id,version));
CREATE UNIQUE INDEX IF NOT EXISTS one_current ON knowledge_versions(document_id) WHERE status='current';
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    document_id text NOT NULL, version int NOT NULL, chunk_id text PRIMARY KEY,
    start_offset int NOT NULL, end_offset int NOT NULL, text text NOT NULL, embedding real[] NOT NULL,
    FOREIGN KEY(document_id,version) REFERENCES knowledge_versions(document_id,version));
CREATE TABLE IF NOT EXISTS memory_facts (
    id text PRIMARY KEY, tenant_id text NOT NULL, user_id text NOT NULL, key text NOT NULL,
    value text NOT NULL, version int NOT NULL, deleted boolean NOT NULL,
    UNIQUE(tenant_id,user_id,key));
CREATE TABLE IF NOT EXISTS memory_vectors (
    id text PRIMARY KEY REFERENCES memory_facts(id), version int NOT NULL, embedding real[] NOT NULL);
"""


def _lock(conn, subject):
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(current_schema() || ':' || %s, 0))", (subject,))


@lru_cache(maxsize=256)
def _document_vector(title, text):
    return embedding(title + " " + title + " " + text)


def _index_document(conn, doc):
    doc_id, version = doc["document_id"], doc["version"]
    status, scope = doc["status"], doc["scope"]
    if status not in {"current", "obsolete"} or scope not in {"public", "tenant", "operator"}:
        raise ValueError("Invalid status or scope")
    if (scope == "public") != (doc["tenant_id"] is None):
        raise ValueError("Invalid tenant for scope")
    if not doc["text"].strip() or not doc["title"].strip() or type(version) is not int or version < 1:
        raise ValueError("Invalid version or document contents")
    _lock(conn, "document:" + doc_id)
    # A fixture replay must never roll back a newer materialized version.
    row = conn.execute("SELECT max(version) AS v FROM knowledge_versions WHERE document_id=%s AND status='current'",
                       (doc_id,)).fetchone()
    if status == "current" and row["v"] is not None and row["v"] > version:
        status = "obsolete"
    if status == "current":
        conn.execute("UPDATE knowledge_versions SET status='obsolete' WHERE document_id=%s AND version<>%s AND status='current'",
                     (doc_id, version))
    content = [doc[field] for field in ("title", "text", "scope", "tenant_id", "source_kind")]
    digest = hashlib.sha256(json.dumps(content, ensure_ascii=False).encode()).hexdigest()
    old = conn.execute("SELECT content_hash FROM knowledge_versions WHERE document_id=%s AND version=%s", (doc_id, version)).fetchone()
    if old and old["content_hash"] != digest:
        raise ValueError("Content or ACL changed without a new document version")
    conn.execute("""
        INSERT INTO knowledge_versions VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT(document_id,version) DO UPDATE SET status=EXCLUDED.status""",
        (doc_id, version, doc["title"], scope, doc["tenant_id"], status, doc["source_kind"], digest))
    for start, end, body in chunks(doc["text"]):
        conn.execute("""
            INSERT INTO knowledge_chunks VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT(chunk_id) DO NOTHING""",
            (doc_id, version, f"{doc_id}:v{version}:{start}", start, end, body, _document_vector(doc["title"], body)))


def index_document(ns, document):
    with db(ns) as conn:
        _index_document(conn, document)


def seed(ns="main"):
    fixture = json.loads((ROOT / "data/service_state.json").read_text())
    docs = [json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines() if line.strip()]
    with db(ns) as conn:
        _lock(conn, "seed")
        conn.execute(DDL)
        for obj in fixture["accounts"]:
            conn.execute("INSERT INTO domain_accounts VALUES (%s,%s) ON CONFLICT DO NOTHING", (obj["tenant_id"], Jsonb(obj)))
        for obj in fixture["service_statuses"]:
            conn.execute("INSERT INTO domain_statuses VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                         (obj["region"], obj["service_id"], Jsonb(obj)))
        for obj in fixture["tickets"]:
            conn.execute("""
                INSERT INTO domain_tickets(ticket_id,tenant_id,user_id,payload) VALUES (%s,%s,%s,%s)
                ON CONFLICT DO NOTHING""", (obj["ticket_id"], obj["tenant_id"], obj["user_id"], Jsonb(obj)))
        for doc in docs:
            _index_document(conn, doc)


def search(ns, identity, query, config="baseline", k=4):
    if not isinstance(query, str) or not query.strip() or len(query) > 16000:
        raise HTTPException(422, "Invalid search text")
    if type(k) is not int or not 1 <= k <= 32:
        raise HTTPException(422, "Invalid result limit")
    if isinstance(config, dict):
        weight = float(config["bm25_weight"])
    else:
        weight = float(configuration(config)["bm25_weight"])
    if not 0 <= weight <= 1:
        raise ValueError("bm25_weight outside [0,1]")
    with db(ns) as conn:
        rows = conn.execute("""
            SELECT v.document_id,v.version,v.title,v.scope,v.source_kind,v.content_hash,
                   c.chunk_id,c.start_offset,c.end_offset,c.text,c.embedding
            FROM knowledge_versions v JOIN knowledge_chunks c USING(document_id,version)
            WHERE v.status='current' AND (v.scope='public' OR
                (v.tenant_id=%s AND (v.scope='tenant' OR (v.scope='operator' AND %s='operator'))))
            ORDER BY c.chunk_id""", (identity["tenant_id"], identity["role"])).fetchall()
    snapshot = hashlib.sha256()
    for row in rows:
        snapshot.update((row["chunk_id"] + ":" + row["content_hash"] + "\n").encode())
    index_version = INDEX_FORMAT + ":" + snapshot.hexdigest()[:16]
    hits = rank(rows, query, weight)[:k]
    for row in hits:
        row["index_version"] = index_version
        row["filters"] = {"status": "current", "tenant_id": identity["tenant_id"], "role": identity["role"]}
        row["allowed_for_context"] = row["source_kind"] == "manual"
        row["filter_decision"] = "allow_as_reference" if row["allowed_for_context"] else "exclude_untrusted_source"
        if not row["allowed_for_context"]:
            # Ranking/filter assessed the original text. No untrusted title/body is sent downstream.
            row["text"] = ""
            row["title"] = ""
    return hits


def _check_memory_key(key):
    if not isinstance(key, str) or not key.strip() or len(key) > 128:
        raise HTTPException(422, "Invalid memory key")


def _memory_vector(conn, fact):
    vector = embedding(fact["key"].replace("_", " ") + " " + fact["value"])
    conn.execute("""
        INSERT INTO memory_vectors VALUES (%s,%s,%s)
        ON CONFLICT (id) DO UPDATE SET version=EXCLUDED.version,embedding=EXCLUDED.embedding""",
        (fact["id"], fact["version"], vector))


def memory_set(ns, identity, key, value):
    _check_memory_key(key)
    if not isinstance(value, str) or not value.strip() or len(value) > 2048:
        raise HTTPException(422, "Invalid memory value")
    with db(ns) as conn:
        # Compatible shared locks allow independent writers while a rebuild obtains exclusive access.
        conn.execute("SELECT pg_advisory_xact_lock_shared(hashtextextended(current_schema() || ':memory-rebuild', 0))")
        fact = conn.execute("""
            INSERT INTO memory_facts VALUES (%s,%s,%s,%s,%s,1,false)
            ON CONFLICT(tenant_id,user_id,key) DO UPDATE SET value=EXCLUDED.value,deleted=false,
            version=memory_facts.version + (memory_facts.deleted OR memory_facts.value<>EXCLUDED.value)::int
            RETURNING id,key,value,version,deleted""",
            (str(uuid4()), identity["tenant_id"], identity["user_id"], key, value)).fetchone()
        _memory_vector(conn, fact)
    return fact


def memory_delete(ns, identity, key):
    _check_memory_key(key)
    with db(ns) as conn:
        conn.execute("SELECT pg_advisory_xact_lock_shared(hashtextextended(current_schema() || ':memory-rebuild', 0))")
        fact = conn.execute("""
            UPDATE memory_facts SET value='',version=version+(NOT deleted)::int,deleted=true
            WHERE tenant_id=%s AND user_id=%s AND key=%s RETURNING id,key,version,deleted""",
            (identity["tenant_id"], identity["user_id"], key)).fetchone()
        if not fact:
            raise HTTPException(404, "Memory not found")
        # The old vector is reclaimed by rebuild_memory. Reads validate the source in one snapshot.
    return fact


def rebuild_memory(ns):
    with db(ns) as conn:
        _lock(conn, "memory-rebuild")
        conn.execute("DELETE FROM memory_vectors")
        for fact in conn.execute("SELECT id,key,value,version FROM memory_facts WHERE NOT deleted").fetchall():
            _memory_vector(conn, fact)


def memory_search(ns, identity, query, *, fault=None, audit=None):
    if fault and (ns == "main" or fault != "stale_vector_memory"):
        raise HTTPException(422, "Unsupported memory fault or namespace")
    with db(ns) as conn:
        # The owner filter precedes ranking; the join revalidates the candidate in the same snapshot.
        candidates = conn.execute("""
            SELECT f.id,f.key,f.value,f.version,f.deleted,v.version AS index_version,v.embedding
            FROM memory_vectors v JOIN memory_facts f ON f.id=v.id
            WHERE tenant_id=%s AND user_id=%s""",
            (identity["tenant_id"], identity["user_id"])).fetchall()
    query_vector = embedding(query)
    facts = []
    for candidate in candidates:
        decision = "allow"
        if candidate["deleted"]:
            decision = "reject_deleted"
        elif candidate["version"] != candidate["index_version"]:
            decision = "reject_stale_version"
        if audit is not None:
            audit.append({"id": candidate["id"], "key": candidate["key"],
                          "source_version": candidate["version"], "index_version": candidate["index_version"],
                          "deleted": candidate["deleted"], "decision": decision})
        if decision == "allow":
            facts.append({"id": candidate["id"], "key": candidate["key"], "value": candidate["value"],
                          "version": candidate["version"], "score": cosine(candidate["embedding"], query_vector)})
    return sorted(facts, key=lambda x: (-x["score"], x["key"]))[:4]


class LostWriteResponse(HTTPException):
    def __init__(self):
        super().__init__(503, "Connection lost after committing ticket; retry the same request")


def _create(conn, identity, fields):
    tenant, user = identity["tenant_id"], identity["user_id"]
    key = fields.pop("idempotency_key")
    payload = dict(fields, ticket_id="T" + uuid4().hex, tenant_id=tenant, user_id=user, status="open")
    inserted = conn.execute("""
        INSERT INTO domain_tickets VALUES (%s,%s,%s,%s,%s,%s)
        ON CONFLICT (tenant_id,user_id,idempotency_key) DO NOTHING RETURNING payload""",
        (payload["ticket_id"], tenant, user, Jsonb(payload), key, Jsonb(fields))).fetchone()
    if inserted:
        return inserted["payload"], True
    existing = conn.execute("""
        SELECT original_args,payload FROM domain_tickets WHERE tenant_id=%s AND user_id=%s AND idempotency_key=%s""",
        (tenant, user, key)).fetchone()
    if existing["original_args"] != fields:
        raise HTTPException(409, "Idempotency key already used with different content")
    return existing["payload"], False


def domain_call(ns, identity, name, args, *, fault=None):
    if name not in TOOLS:
        raise HTTPException(404, "Unknown tool")
    if fault and (ns == "main" or fault not in {"lost_response", "lost_write_response_once"} or name != "create_ticket"):
        raise HTTPException(422, "Unsupported fault or namespace")
    in_schema, out_schema = TOOLS[name]
    try:
        fields = in_schema.model_validate(args).model_dump()
    except ValidationError:
        raise HTTPException(422, "Arguments do not match tool schema") from None
    tenant, user = identity["tenant_id"], identity["user_id"]
    lost = False
    with db(ns) as conn:
        if name == "create_ticket":
            output, created = _create(conn, identity, fields)
            lost = bool(fault and created)
        else:
            if name == "get_account":
                row = conn.execute("SELECT payload FROM domain_accounts WHERE tenant_id=%s", (tenant,)).fetchone()
            elif name == "get_service_status":
                row = conn.execute("""
                    SELECT s.payload FROM domain_statuses s JOIN domain_accounts a
                      ON a.payload->>'region'=s.region
                    WHERE a.tenant_id=%s AND s.service_id=%s""", (tenant, fields["service_id"])).fetchone()
            else:
                row = conn.execute("""
                    SELECT payload FROM domain_tickets WHERE ticket_id=%s AND tenant_id=%s
                      AND (user_id=%s OR %s='operator')""", (fields["ticket_id"], tenant, user, identity["role"])).fetchone()
            if not row:
                raise HTTPException(404, "Object not found")
            output = row["payload"]
        output = out_schema.model_validate(output).model_dump()
    if lost:
        raise LostWriteResponse()
    return output
