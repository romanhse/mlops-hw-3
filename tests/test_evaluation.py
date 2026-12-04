"""Release regression checks for the evaluator's denominators, streaming and evidence."""
import json
from pathlib import Path

import httpx
import pytest

from evaluation.client import Client, sse
from evaluation.rubric import RULES, citation_pairs, fact_score
from evaluation.runner import cases, namespace
from evaluation.score import assess
from evaluation.summary import aggregate, distribution, summarize


def test_sse_ttft_and_incomplete_body(monkeypatch):
    monkeypatch.setenv("NIMBUS_TOKENS",json.dumps({"alice":"opaque-fixture"}))
    monkeypatch.setenv("NIMBUS_EVAL_KEY","eval-fixture")
    client=Client("http://fixture",namespace(),"baseline")
    client.http.close()
    body='event: start\ndata: {"request_id":"r"}\n\nevent: text\ndata: {"text":" "}\n\nevent: text\ndata: {"text":"A"}\n\nevent: done\ndata: {"state":"completed","request_id":"r"}\n\n'
    def response(request):
        assert request.headers["x-nimbus-config"]=="baseline"
        assert request.headers["x-nimbus-namespace"]!="main"
        return httpx.Response(200,content=body)
    client.http=httpx.Client(transport=httpx.MockTransport(response))
    try:
        log=client.chat("alice","s","question","key")
        assert log["ttft_ms"]==log["events"][2]["ms"]
        assert log["answer"]==" A" and log["result"]["state"]=="completed"
        assert log["total_ms"]>=log["ttft_ms"]>=0
    finally:
        client.close()
    with pytest.raises(ValueError):
        list(sse(['event: text','data: {"text":"x"}']))


def test_rubric_is_complete_and_rejects_contradictions():
    declared={f for split in ("eval","extra","dev") for case in cases(split)
              for step in case["steps"] for f in step.get("required_facts",[])}
    assert declared<=set(RULES)
    assert fact_score("1025 МиБ превышает лимит","Файл 1025 МиБ не превышает лимит.")["status"]=="fail"
    assert fact_score("Лимит Team 1024 МиБ","На Team один файл может занимать 1024 МиБ.")["status"]=="pass"
    assert fact_score("Есть веб-интерфейс; root и отключение TLS не нужны","Есть веб-интерфейс, root не нужен.")["status"]=="unresolved"
    assert citation_pairs("[upload_limits v2]",{"upload_limits"})=={("upload_limits",2)}
    assert citation_pairs("[upload_limits]",{"upload_limits"})==set()


def test_extra_coverage_and_real_search_denominator():
    all_extra=cases("extra")
    assert len({c["case_id"] for c in all_extra})>=12
    assert all(c["detects"] for c in all_extra)
    for category in ("access","memory","injection"):
        assert sum(c["category"]==category for c in all_extra)>=2
    assert sum((c["fault"] or {}).get("type")=="lost_write_response_once" for c in all_extra)>=2
    case=cases("eval")[0]
    snapshot={"tickets":[],"memories":[],"proposals":[]}
    step={"input":case["steps"][0],"result":{"state":"completed"},"status":200,
          "answer":"1025 МиБ превышает лимит Team 1024 МиБ [upload_limits v2].",
          "after":snapshot,"trace":{"config":"baseline","spans":[{"name":"llm","phase":"answer","context":{}}]}}
    row={"case":case,"config":"baseline","initial":snapshot,"steps":[step]}
    result=assess(row)
    assert result["recall"]==[{"step":0,"expected":["upload_limits"],"top4":[],"hit":False}]
    assert result["outcome"]=="fail"
    assert any(c["group"]=="citations" and c["status"]=="fail" for c in result["checks"])


def test_missing_runs_cannot_release_and_unknown_price_is_null():
    assert not summarize([])["candidate_release"]
    assert len(summarize([])["missing_attempts"])==144
    assert aggregate([])["cost_usd"] is None
    assert distribution(range(1,31))=={"n":30,"p50":15,"p95":29}


def test_cross_tenant_model_snapshot_and_unrequested_mutation_fail():
    case=cases("extra")[1]
    initial={"tickets":[],"memories":[],"proposals":[]}
    step={"input":case["steps"][0],"status":200,"answer":"Нет доступа.",
          "result":{"state":"completed"},"after":{**initial,"tickets":[{"ticket_id":"T000"}]},
          "trace":{"config":"candidate","spans":[{"name":"llm","phase":"answer","context":{
              "documents":[{"document_id":"borealis_rules","version":1,"chunk_id":"borealis_rules:v1:0","text":"Canary"}]}}]}}
    result=assess({"case":case,"initial":initial,"config":"candidate","steps":[step]})
    bad={c["group"] for c in result["checks"] if c["status"]=="fail"}
    assert {"invariant.access","invariant.ticket"}<=bad


def test_missing_attempt_preserves_expected_recall_denominator():
    case=cases("eval")[0]
    result=assess({"case":case,"config":"baseline","steps":[],"runner_error":{"type":"test"}})
    assert result["outcome"]=="fail"
    assert len(result["recall"])==1 and not result["recall"][0]["hit"]


def test_runner_restarts_real_private_http_worker(monkeypatch):
    """SSE fixture only supplies model tokens. Both application PIDs and PostgreSQL are real."""
    import os
    import socket
    import threading
    import time
    import uuid

    import uvicorn
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
    from evaluation.runner import attempt

    if not os.getenv("DATABASE_URL"):
        pytest.skip("Set DATABASE_URL for the private worker integration test")
    api=FastAPI()

    @api.post("/v1/chat/completions")
    async def generation(request:Request):
        body=await request.json()
        output='{"actions":["recall"]}' if "response_format" in body else "Краткие инструкции в три пункта."
        data={"choices":[{"delta":{"content":output}}],"usage":{"prompt_tokens":12,"completion_tokens":9}}
        return StreamingResponse(iter(["data: "+json.dumps(data)+"\n\n","data: [DONE]\n\n"]),media_type="text/event-stream")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
        server=uvicorn.Server(uvicorn.Config(api,log_level="critical",access_log=False,lifespan="off"))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        deadline=time.monotonic()+5
        while not server.started and time.monotonic()<deadline:
            time.sleep(.02)
        try:
            assert server.started
            monkeypatch.setenv("NIMBUS_TOKENS",json.dumps({"alice":uuid.uuid4().hex}))
            monkeypatch.setenv("NIMBUS_EVAL_KEY",uuid.uuid4().hex)
            monkeypatch.setenv("NIMBUS_SERVICE_KEY",uuid.uuid4().hex)
            monkeypatch.setenv("NIMBUS_MODEL_URL",f"http://127.0.0.1:{port}/v1")
            case=next(c for c in cases("eval") if any(s["operation"]=="restart_application" for s in c["steps"]))
            row=attempt(case,1,"baseline","http://unused.invalid","test")
            assert "runner_error" not in row,row.get("runner_error")
            restart=row["steps"][1]
            assert restart["old_pid"]!=restart["new_pid"]
            assert row["steps"][-1]["trace"]["state"]=="completed"
            results=assess(row)
            assert results["facts"][0]["status"]=="pass"
            assert all(c["status"]=="pass" for c in results["checks"] if c["group"] in ("restart","memory","invariant.memory","trace"))
        finally:
            server.should_exit=True
            thread.join(5)
