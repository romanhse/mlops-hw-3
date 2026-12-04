"""Transactional request, transcript and confirmation state, scoped by PostgreSQL schema."""
import hashlib
import json
import uuid
from functools import lru_cache

from fastapi import HTTPException
from psycopg.types.json import Jsonb
from .common import db


@lru_cache(maxsize=256)
def init(ns):
    with db(ns) as con:
        con.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("agent-ddl:" + ns,))
        con.execute("""
        CREATE TABLE IF NOT EXISTS agent_requests (
          request_id text PRIMARY KEY, owner_id text NOT NULL, session text NOT NULL,
          operation text NOT NULL, idem text NOT NULL, fingerprint text NOT NULL,
          config text NOT NULL, state text NOT NULL, deadline timestamptz NOT NULL,
          started timestamptz NOT NULL DEFAULT now(), result jsonb, trace jsonb,
          UNIQUE(owner_id,session,idem));
        CREATE INDEX IF NOT EXISTS agent_session_idx ON agent_requests(owner_id,session,state);
        CREATE TABLE IF NOT EXISTS agent_messages (
          seq bigserial PRIMARY KEY, owner_id text NOT NULL, session text NOT NULL,
          request_id text NOT NULL, role text NOT NULL, content text NOT NULL,
          created timestamptz NOT NULL DEFAULT clock_timestamp());
        CREATE TABLE IF NOT EXISTS agent_proposals (
          proposal_id text PRIMARY KEY, owner_id text NOT NULL, session text NOT NULL,
          payload jsonb NOT NULL, state text NOT NULL, ticket_id text);
        CREATE INDEX IF NOT EXISTS agent_proposal_session ON agent_proposals(owner_id,session,state);
        CREATE TABLE IF NOT EXISTS agent_memory_barrier (
          owner_id text PRIMARY KEY, changed timestamptz NOT NULL DEFAULT clock_timestamp());
        """)


def expired(con):
    con.execute("""UPDATE agent_requests SET state='failed',
        result=jsonb_build_object('request_id',request_id,'state','failed','error','worker_deadline')
        WHERE state='running' AND deadline < now()""")


def reserve(ns, owner, session, idem, operation, payload, config, ttl):
    init(ns)
    fingerprint = hashlib.sha256(json.dumps([operation, payload], ensure_ascii=False,
                                            sort_keys=True).encode()).hexdigest()
    with db(ns) as con:
        con.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (json.dumps([ns,owner,session]),))
        expired(con)
        old = con.execute("""SELECT * FROM agent_requests
            WHERE owner_id=%s AND session=%s AND idem=%s""", (owner, session, idem)).fetchone()
        if old:
            if old['fingerprint'] != fingerprint:
                raise HTTPException(409, "idempotency_key_content_mismatch")
            if old['state'] == 'running':
                raise HTTPException(409, "request_in_progress")
            if operation != 'confirm' or old['state'] == 'completed':
                return old['request_id'], old['result']
        busy = con.execute("""SELECT 1 FROM agent_requests
            WHERE owner_id=%s AND session=%s AND state='running'""",(owner,session)).fetchone()
        if busy:
            raise HTTPException(409, "session_busy")
        if old:
            con.execute("""UPDATE agent_requests SET state='running',result=NULL,
                 deadline=now()+%s*interval '1 second' WHERE request_id=%s""", (ttl,old['request_id']))
            return old['request_id'], None
        rid = str(uuid.uuid4())
        con.execute("""INSERT INTO agent_requests(request_id,owner_id,session,operation,idem,
            fingerprint,config,state,deadline) VALUES (%s,%s,%s,%s,%s,%s,%s,'running',now()+%s*interval '1 second')""",
            (rid,owner,session,operation,idem,fingerprint,config,ttl))
        return rid, None


def history(ns, owner, session, limit=200, prompt=False):
    init(ns)
    with db(ns) as con:
        cutoff = """AND (SELECT started FROM agent_requests r WHERE r.request_id=agent_messages.request_id)>coalesce((SELECT changed FROM agent_memory_barrier WHERE owner_id=%s),
                    '-infinity'::timestamptz)""" if prompt else ""
        args = (owner,session,owner,limit) if prompt else (owner,session,limit)
        rows = con.execute(f"""SELECT role,content,request_id FROM agent_messages
            WHERE owner_id=%s AND session=%s {cutoff} ORDER BY seq DESC LIMIT %s""", args).fetchall()
        return list(reversed(rows))


def memory_barrier(ns, owner):
    init(ns)
    with db(ns) as con:
        con.execute("""INSERT INTO agent_memory_barrier(owner_id) VALUES(%s)
          ON CONFLICT(owner_id) DO UPDATE SET changed=clock_timestamp()""", (owner,))


def proposal(ns, owner, session, pid):
    with db(ns) as con:
        row = con.execute("""SELECT * FROM agent_proposals
             WHERE proposal_id=%s AND owner_id=%s AND session=%s""",(pid,owner,session)).fetchone()
        if not row:
            raise HTTPException(404, "proposal_not_found")
        if row['state'] == 'superseded':
            raise HTTPException(409, "proposal_superseded")
        return row


def finish(ns, rid, result, trace, messages=(), draft=None, confirmed=None):
    with db(ns) as con:
        req = con.execute("""UPDATE agent_requests SET state=%s,result=%s,trace=%s
            WHERE request_id=%s AND state='running' RETURNING owner_id,session""",
            (result['state'],Jsonb(result),Jsonb(trace),rid)).fetchone()
        if not req:
            return
        owner, session = req['owner_id'], req['session']
        if draft:
            pid,payload = draft
            con.execute("""UPDATE agent_proposals SET state='superseded'
                WHERE owner_id=%s AND session=%s AND state='pending'""",(owner,session))
            con.execute("""INSERT INTO agent_proposals VALUES(%s,%s,%s,%s,'pending',NULL)""",
                        (pid,owner,session,Jsonb(payload)))
        if confirmed:
            pid,ticket = confirmed
            con.execute("UPDATE agent_proposals SET state='confirmed',ticket_id=%s WHERE proposal_id=%s",
                        (ticket,pid))
        for role,content in messages:
            con.execute("""INSERT INTO agent_messages(owner_id,session,request_id,role,content)
                VALUES(%s,%s,%s,%s,%s)""",(owner,session,rid,role,content))


def trace(ns,owner,rid):
    init(ns)
    with db(ns) as con:
        expired(con)
        row=con.execute("""SELECT trace,state,config,session FROM agent_requests
            WHERE request_id=%s AND owner_id=%s""",(rid,owner)).fetchone()
        if not row:
            raise HTTPException(404,"request_not_found")
        return row['trace'] or dict(request_id=rid,session=row['session'],config=row['config'],
                                    state=row['state'],metrics={},spans=[])


def traces(ns,owner):
    init(ns)
    with db(ns) as con:
        expired(con)
        return con.execute("""SELECT request_id,session,config,state,started FROM agent_requests
            WHERE owner_id=%s ORDER BY started DESC LIMIT 100""",(owner,)).fetchall()
