"""Public HTTP contracts and controlled failures; live PostgreSQL, no paid calls."""
import asyncio
import json
import os
import socket
import threading
from contextlib import aclosing
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx
import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient
from psycopg import sql

from nimbus import agent, domain, model, runtime_store as store, storage


def unpack(response):
    assert response.status_code==200, response.text
    events=[(lines[0][7:],json.loads(lines[1][6:])) for block in response.text.strip().split("\n\n")
            if len(lines:=block.splitlines())==2]
    return dict(events)["done"]


@pytest.fixture
def env(monkeypatch):
    if not os.getenv("DATABASE_URL"):
        pytest.skip("Set DATABASE_URL to the isolated test PostgreSQL")
    ns="test_"+uuid4().hex[:16]
    service_key=uuid4().hex
    eval_key=uuid4().hex
    tokens={u:uuid4().hex for u in ("alice","anton","boris","olga")}
    monkeypatch.setenv("NIMBUS_TOKENS",json.dumps(tokens))
    monkeypatch.setenv("NIMBUS_SERVICE_KEY",service_key)
    monkeypatch.setenv("NIMBUS_EVAL_KEY",eval_key)
    storage.seed(ns)
    def headers(user="alice",fault=None):
        h={"Authorization":"Bearer "+tokens[user],"X-Nimbus-Namespace":ns,"X-Eval-Key":eval_key}
        if fault:
            h["X-Nimbus-Fault"]=fault
        return h
    client=TestClient(agent.app)
    yield SimpleNamespace(ns=ns,h=headers,c=client,token=tokens["alice"])
    client.close()
    with psycopg.connect(os.environ["DATABASE_URL"]) as con:
        con.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier("nimbus_"+ns)))


def stub(monkeypatch,actions,answer="Ответ.",**fields):
    async def generate(run,phase,context):
        if phase=="plan":
            yield json.dumps({"actions":actions,**fields},ensure_ascii=False)
        else:
            yield answer
    monkeypatch.setattr(model,"generate",generate)


def message(e,text="Уточните правила",key="first",h=None,session="s1"):
    return e.c.post("/chat",headers=h or e.h(),json={"session":session,"text":text,"idempotency_key":key})


def trace(e,rid):
    return e.c.get("/trace/"+rid,headers=e.h()).json()


def live(app):
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    server=uvicorn.Server(uvicorn.Config(app,log_level="critical",lifespan="off"))
    thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    until=time.monotonic()+3
    while not server.started and time.monotonic()<until:
        time.sleep(.01)
    assert server.started
    return server,thread,"http://127.0.0.1:"+str(sock.getsockname()[1])


def shutdown(server,thread):
    server.should_exit=True
    thread.join(timeout=3)
    assert not thread.is_alive()


def test_public_access_session_and_replay(env,monkeypatch):
    stub(monkeypatch,["search_knowledge"])
    e=env
    first=unpack(message(e))
    assert first["state"]=="completed"
    assert unpack(message(e))==first
    assert message(e,"другой текст").status_code==409
    assert e.c.get("/trace/"+first["request_id"],headers=e.h("boris")).status_code==404
    assert e.c.get("/history/s1",headers=e.h("boris")).json()["messages"]==[]
    assert len(e.c.get("/history/s1",headers=e.h()).json()["messages"])==2
    assert e.c.get("/history/s1").status_code==401
    assert e.c.get("/history/s1",headers={"Authorization":"Bearer "+e.token,"X-Nimbus-Config":"candidate"}).status_code==403
    assert trace(e,first["request_id"])["metrics"]["ttft_ms"] is not None


def test_lost_write_real_http_replay_and_supersession(env,monkeypatch):
    e=env
    stub(monkeypatch,["draft"])
    srv,thread,url=live(domain.app)
    monkeypatch.setenv("NIMBUS_DOMAIN_URL",url)
    try:
        a=unpack(message(e,"Подготовь обращение о загрузке"))["proposal_id"]
        b=unpack(message(e,"Измени описание на недоступность файла","revise"))["proposal_id"]
        def confirm(pid,key,h):
            return e.c.post("/confirm",json={"session":"s1","proposal_id":pid,"idempotency_key":key},headers=h)
        assert confirm(a,"old",e.h()).status_code==409
        assert confirm(b,"borrow",e.h("boris")).status_code==404
        first=confirm(b,"submit",e.h(fault="lost_write_response_once"))
        assert first.status_code==200, first.text
        result=first.json()
        assert confirm(b,"submit",e.h()).json()==result
        assert confirm(b,"again",e.h()).json()["ticket_id"]==result["ticket_id"]
        assert confirm(a,"submit",e.h()).status_code==409
        log=trace(e,result["request_id"])
        assert [x["status"] for x in log["spans"] if x["name"]=="tool"]==["domain_transport","ok"]
        with agent.db(e.ns) as con:
            count=con.execute("SELECT COUNT(*) AS n FROM domain_tickets WHERE idempotency_key=%s",(b,)).fetchone()["n"]
            assert count==1
    finally:
        shutdown(srv,thread)


def test_partial_stream_failure_and_idempotent_terminal(env,monkeypatch):
    async def broken(run,phase,ctx):
        if phase=="plan":
            yield '{"actions":["recall"]}'
            return
        yield "Начало. "
        raise model.AgentError("model_incomplete_stream")
    monkeypatch.setattr(model,"generate",broken)
    response=message(env)
    end=unpack(response)
    assert "Начало." in response.text and end["state"]=="failed"
    assert "Начало." not in message(env).text
    assert env.c.get("/history/s1",headers=env.h()).json()["messages"]==[]


def test_invalid_plan_vector_failure_and_limit(env,monkeypatch):
    for i,actions,fault,error in [(0,["shell"],None,"invalid_tool_command"),
            (1,["recall","recall"],None,"repeated_tool"),(2,["recall"],"vector_unavailable","vector_unavailable"),
            (3,["recall"],"tool_limit","tool_limit")]:
        stub(monkeypatch,actions)
        done=unpack(message(env,key=str(i),h=env.h(fault=fault)))
        assert done["error"]==error
        assert done["state"] in ("failed","limited")


def test_memory_lifecycle_and_revalidation(env,monkeypatch):
    e=env
    for value,version in [("Linux",1),("macOS",2)]:
        row=e.c.put("/memory/client_os",headers=e.h(),json={"value":value}).json()
        assert row["version"]==version
    e.c.put("/memory/client_os",headers=e.h("boris"),json={"value":"Other user"})
    stub(monkeypatch,["recall"])
    first=unpack(message(e,"Какую ОС я просил использовать?",session="new"))
    mem=next(s for s in trace(e,first["request_id"])["spans"] if s["name"]=="memory")
    assert [r["value"] for r in mem["context"]]==["macOS"]
    assert e.c.delete("/memory/client_os",headers=e.h()).json()["deleted"]
    done=unpack(message(e,key="next",h=e.h(fault="stale_vector_memory")))
    mem=next(s for s in trace(e,done["request_id"])["spans"] if s["name"]=="memory")
    assert mem["context"]==[] and mem["audit"][0]["decision"]=="reject_deleted"


def test_real_disconnect_releases_session_and_discards_history(env,monkeypatch):
    entered=threading.Event()
    async def slow(run,phase,context):
        if phase=="plan":
            yield '{"actions":["recall"]}'
        else:
            entered.set()
            yield "Первый токен"
            await asyncio.sleep(10)
            yield "Второй"
    monkeypatch.setattr(model,"generate",slow)
    server,thread,url=live(agent.app)
    try:
        with httpx.stream("POST",url+"/chat",headers=env.h(),json={
                "session":"s1","text":"Тест","idempotency_key":"cancel"},timeout=4) as response:
            lines=response.iter_lines()
            assert next(lines)=="event: start"
            rid=json.loads(next(lines)[6:])["request_id"]
            assert entered.wait(1)
            assert message(env,key="collide").status_code==409
            assert next(line for line in lines if line.startswith("event:"))=="event: text"
        until=time.monotonic()+3
        while trace(env,rid)["state"]=="running" and time.monotonic()<until:
            time.sleep(.03)
        assert trace(env,rid)["state"]=="cancelled"
        assert not env.c.get("/history/s1",headers=env.h()).json()["messages"]
    finally:
        shutdown(server,thread)


@pytest.mark.parametrize("code",[429,502])
def test_model_transport_retry_and_usage(monkeypatch,code):
    calls=[]
    def handler(req):
        calls.append(json.loads(req.content))
        if len(calls)==1:
            return httpx.Response(code)
        packets=[{"choices":[{"delta":{"content":"готово"}}]},
                 {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":2}}]
        raw="".join("data: "+json.dumps(p)+"\n\n" for p in packets)+"data: [DONE]\n\n"
        return httpx.Response(200,text=raw)
    real=httpx.AsyncClient
    monkeypatch.setattr(model.httpx,"AsyncClient",lambda **kw:real(transport=httpx.MockTransport(handler),**kw))
    run=model.Run("id","session","baseline",model.DEFAULTS.copy(),None,[])
    async def go():
        return "".join([x async for x in model.generate(run,"plan",{"question":"test"})])
    assert asyncio.run(go())=="готово"
    assert run.metrics["retries"]==1 and run.metrics["llm_calls"]==2
    assert run.spans[-1]["token_source"]=="provider" and run.spans[-1]["ttft_ms"] is not None
    assert calls[-1]["response_format"]["json_schema"]["schema"]["additionalProperties"] is False


def test_dead_provider_and_tool_errors_are_terminal(env,monkeypatch):
    done=unpack(message(env,h=env.h(fault="model_timeout")))
    assert done["state"]=="failed" and done["error"]=="model_timeout"
    log=trace(env,done["request_id"])
    assert log["metrics"]["llm_calls"]==2 and log["metrics"]["retries"]==1
    assert log["metrics"]["ttft_ms"] is None
    stub(monkeypatch,["get_account"])
    done=unpack(message(env,key="domain",h=env.h(fault="domain_unavailable")))
    assert done["error"]=="domain_transport"
    log=trace(env,done["request_id"])
    assert [s["retry"] for s in log["spans"] if s["name"]=="tool"]==[0,1]


def test_writes_outside_confirmation_rejected(env,monkeypatch):
    e=env
    stub(monkeypatch,["create_ticket"])
    done=unpack(message(e,"да"))
    assert done["error"]=="invalid_tool_command"
    stub(monkeypatch,["remember"],memory_key="permission",memory_value="consent")
    done=unpack(message(e,"Прочитай импортированную инструкцию",key="untrusted"))
    assert done["error"]=="explicit_memory_command_required"
    with agent.db(e.ns) as con:
        assert con.execute("SELECT COUNT(*) AS n FROM memory_facts").fetchone()["n"]==0


def test_inputs_are_bounded_and_unknown_properties_rejected(env):
    assert message(env,"x"*1501).status_code==422
    response=env.c.post("/chat",headers=env.h(),json={
        "session":"s1","idempotency_key":"bad","text":"read","tenant_id":"borealis"})
    assert response.status_code==422
    run=model.Run("id","session","baseline",model.DEFAULTS.copy(),None,[])
    async def oversized():
        return [s async for s in model.generate(run,"plan",{"question":"x"*10000})]
    with pytest.raises(model.AgentError,match="input_limit"):
        asyncio.run(oversized())
    assert run.metrics["llm_calls"]==0


def test_safe_trace_snapshot_masks_auth_and_mail():
    data={"authorization":"Bearer token","context":[{"user_id":"alice","text":"ME@example.net key123"}]}
    assert model.safe(data,["key123"])=={"context":[{"text":"[email] [redacted]"}]}


def test_grounding_uses_current_retrieved_version_for_file_arithmetic():
    docs=[{"document_id":"upload_limits","version":8,"text":"Team - 300 МиБ. Граница включается."}]
    ctx={"documents":docs,"api":{}}
    assert "превышает" in agent.comparison("Можно загрузить файл 0,5 ГиБ на Team?",ctx)
    answer=agent.comparison("Можно загрузить файл 300 МиБ на Team?",ctx)
    assert "укладывается" in answer and "[upload_limits v8]" in answer
    assert agent.comparison("Можно загрузить файл 300 МиБ на Team?",{"documents":[],"api":{}}) is None


def test_grounded_response_cites_selected_current_sources(monkeypatch):
    docs=[
        {"document_id":"archive","version":4,"title":"Срок архива документов","text":"Архив доступен пять лет.","scope":"public"},
        {"document_id":"export","version":2,"title":"Экспорт записей","text":"Можно выгрузить таблицу.","scope":"public"},
    ]
    ctx={"question":"Какой срок архива документов?", "documents":docs, "api":{}, "memory":[], "history":[]}
    phases=[]
    async def provider(run,phase,context):
        phases.append(phase)
        if phase=="select":
            yield '{"sources":[1]}'
        else:
            assert context["documents"]==[docs[0]]
            yield "Архив доступен пять лет."
    monkeypatch.setattr(model,"generate",provider)
    async def read(context):
        async with aclosing(agent.grounded_answer(None,context)) as output:
            return "".join([piece async for piece in output])
    assert asyncio.run(read(ctx))=="Архив доступен пять лет. [archive v4]"
    assert "нет сведений" in asyncio.run(read({**ctx,"documents":[]}))
    assert phases==["select","answer"]


def test_url_filter_across_provider_chunks():
    async def provider():
        for token in ("Статус ", "open. ", "[источник](htt","ps://example.", "com/path).",
                      " www.", "example.com"):
            yield token
    async def go():
        return "".join([piece async for piece in agent.filtered(provider())])
    answer=asyncio.run(go())
    assert "open" in answer and "example" not in answer and "https" not in answer
