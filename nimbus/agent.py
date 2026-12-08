"""Authenticated support API. The planner schedules operations, the server owns all authority."""
import asyncio
from decimal import Decimal
import json
import os
import re
import time
import uuid
from contextlib import aclosing
from typing import Annotated, Literal

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import model, runtime_store as store, storage
from . import CONFIGURATIONS
from .retrieval import terms
from .common import auth, db, scope
from .tool_models import TOOLS

app=FastAPI(title="NimbusDesk",version="1.0")
active=0
Key=Annotated[str,Field(min_length=1,max_length=96,pattern=r"^[\w.:-]+$")]
Short=Annotated[str,Field(min_length=1,max_length=1500)]


class Input(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)


class Envelope(Input):
    session:Key
    idempotency_key:Key


class Chat(Envelope):
    text:Short


class Confirmation(Envelope):
    proposal_id:Key


class Memory(Input):
    value:Annotated[str,Field(min_length=1,max_length=400)]


class Plan(Input):
    actions:list[Literal["search_knowledge","get_account","get_service_status","get_ticket","draft","remember","recall"]]
    service_id:Literal["upload","auth","search"]="upload"
    ticket_id:Annotated[str,Field(max_length=64)]=""
    priority:Literal["P1","P2","P3"]="P3"
    memory_key:Annotated[str,Field(max_length=64)]=""
    memory_value:Annotated[str,Field(max_length=400)]=""


class Access:
    def __init__(self,req):
        self.bearer=req.headers.get("authorization","")
        self.identity=auth(self.bearer)
        self.owner=self.identity["user_id"]
        self.namespace=scope(req.headers)
        self.domain_headers={"Authorization":self.bearer,"X-Service-Key":os.environ["NIMBUS_SERVICE_KEY"]}
        # scope() authenticates the evaluation namespace; a public flag alone grants nothing.
        self.eval=self.namespace != "main"
        self.config=os.environ.get("NIMBUS_CONFIG","baseline")
        self.fault=None
        if self.eval:
            for k in ("X-Nimbus-Namespace","X-Eval-Key"):
                if req.headers.get(k):
                    self.domain_headers[k]=req.headers[k]
            self.config=req.headers.get("x-nimbus-config",self.config)
            self.fault=req.headers.get("x-nimbus-fault")
        elif any(k in req.headers for k in ("x-nimbus-fault","x-nimbus-config")):
            raise HTTPException(403,"evaluation_namespace_required")
        if self.config not in CONFIGURATIONS:
            raise HTTPException(422,"unknown_config")
        self.cfg=model.config(self.config)
        self.secrets=[self.bearer.removeprefix("Bearer "),self.domain_headers["X-Service-Key"],
                      req.headers.get("x-eval-key"),os.environ.get("NIMBUS_MODEL_API_KEY")]


def event(name,data):
    return "event: "+name+"\ndata: "+json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n\n"


def elapsed(start):
    return round(1000*(time.monotonic()-start),2)


async def worker(fn,*args,**kwargs):
    return await asyncio.to_thread(fn,*args,**kwargs)


def domain_url():
    return os.environ.get("NIMBUS_DOMAIN_URL","http://domain:8001").rstrip("/")


async def domain(run,ac,name,args):
    arg_schema,schema=TOOLS[name]
    try:
        args=arg_schema.model_validate(args).model_dump()
    except ValidationError as exc:
        raise model.AgentError("invalid_tool_command") from exc
    headers=ac.domain_headers.copy()
    if name=="create_ticket" and run.fault in ("lost_write_response_once","lost_response"):
        headers["X-Nimbus-Fault"]=run.fault
    for attempt in range(run.cfg["domain_retries"]+1):
        count_tool(run)
        start=time.monotonic()
        result=None
        status="ok"
        try:
            if run.fault=="domain_unavailable":
                raise httpx.ConnectError("injected")
            timeout=min(8,run.remaining())
            async with httpx.AsyncClient(timeout=timeout,trust_env=False) as client:
                raw=await client.post(domain_url()+"/tools/"+name,headers=headers,json=args)
            if raw.status_code in (403,404) and name!="create_ticket":
                status="access_denied_or_missing"
                result={"error":status}
            elif raw.status_code!=200 and raw.status_code!=201:
                status="domain_"+str(raw.status_code)
            else:
                candidate=schema.model_validate(raw.json()).model_dump()
                if candidate.get("tenant_id",ac.identity["tenant_id"])!=ac.identity["tenant_id"]:
                    raise model.AgentError("domain_scope_mismatch")
                if ("user_id" in candidate and candidate["user_id"]!=ac.owner and
                        (name=="create_ticket" or ac.identity["role"]!="operator")):
                    raise model.AgentError("domain_scope_mismatch")
                result=candidate
        except (httpx.TransportError,TimeoutError):
            status="domain_transport"
        except (ValueError,TypeError):
            status="domain_invalid_result"
        finally:
            run.span("tool",start,status,tool=name,args=args,result=result,retry=attempt)
        if result is not None:
            return result
        if attempt>=run.cfg["domain_retries"] or not (status.startswith("domain_5") or status in ("domain_429","domain_transport")):
            raise model.AgentError(status)
        run.metrics["retries"]+=1
        await asyncio.sleep(min(.12,run.remaining()))
    raise model.AgentError("domain_exhausted")


def count_tool(run):
    if run.metrics["tool_calls"]>=run.cfg["max_tools"]:
        raise model.AgentError("tool_limit",True)
    run.metrics["tool_calls"]+=1


def redact_context(value,ac):
    # Apply credential and direct identifier redaction before external model submission.
    return model.safe(value,ac.secrets)


def prepare_context(ac,question,evidence,docs,mem,hist):
    ctx={"question":question,"api":redact_context(evidence,ac),"documents":[],"memory":[],"history":[]}
    version=ac.cfg.get("prompt_version",model.PROMPT_VERSION)
    def fits():
        return len(model.system_prompt("answer",version))+len(model.render("answer",ctx,version))<=ac.cfg["max_context_chars"]
    for field,items in (("documents",docs),("memory",mem),("history",list(reversed(hist)))):
        for item in items:
            ctx[field].append(redact_context(item,ac))
            if not fits():
                ctx[field].pop()
    ctx["history"].reverse()
    return redact_context(ctx,ac)


SIZE=re.compile(r"(?i)(?<![\w.,])(\d+(?:[.,]\d+)?)\s*(МиБ|ГиБ|MiB|GiB)\b")
PLAN_NAME=re.compile(r"(?i)\b(Starter|Team|Business)\b")


def comparison(question,ctx):
    """Compare a quantity with the inclusive per-file threshold from the retrieved version."""
    observed=SIZE.findall(question)
    if (len(observed)!=1 or "get_service_status" in ctx["api"] or
            not re.search(r"(?i)файл|file",question) or
            not re.search(r"(?i)можно|разреш|допуст|загруз|лимит|помест|upload|limit|fit",question)):
        return None
    doc=next((d for d in ctx["documents"] if d["document_id"]=="upload_limits"),None)
    named=PLAN_NAME.findall(question)
    plan=ctx["api"].get("get_account",{}).get("plan") or (named[0] if len(named)==1 else None)
    if not doc or not plan:
        return None
    threshold=re.search(r"(?i)\b"+re.escape(plan)+r"\s*[-–—:]\s*(\d+(?:[.,]\d+)?)\s*(МиБ|ГиБ|MiB|GiB)\b",doc["text"])
    if not threshold or "граница включается" not in doc["text"].lower():
        return None
    def mib(number,unit):
        return Decimal(number.replace(",","."))*(1024 if unit.lower() in ("гиб","gib") else 1)
    amount,unit=observed[0]
    maximum,maxunit=threshold.groups()
    allowed=mib(amount,unit)<=mib(maximum,maxunit)
    claim="укладывается в лимит" if allowed else "превышает лимит"
    return (f"Файл размером {amount} {unit} {claim} тарифа {plan}. "
            f"Максимальный размер одного файла - {maximum} {maxunit} включительно "
            f"[{doc['document_id']} v{doc['version']}].")


async def filtered(chunks):
    # Hold one unfinished word: a URL may span many provider deltas.
    buffer=""
    def sanitise(word):
        word=re.sub(r"(?i)\[([^\]]+)\]\((?:https?://|www\.)[^\s)]+\)",r"\1",word)
        return re.sub(r"(?i)(?:[a-z][a-z0-9+.-]*://|www\.)[^\s]+","[адрес исключён]",word)
    async with aclosing(chunks) as output:
        async for part in output:
            buffer+=part
            pieces=re.split(r"(\s+)",buffer)
            buffer=pieces.pop()
            if pieces:
                yield "".join(sanitise(word) for word in pieces)
    if buffer:
        yield sanitise(buffer)


async def grounded_answer(run, ctx):
    docs=ctx["documents"]
    if docs:
        parts=[]
        async with aclosing(model.generate(run,"select",ctx)) as output:
            async for part in output:
                parts.append(part)
        try:
            selected=json.loads("".join(parts))["sources"]
            if not isinstance(selected,list) or any(type(i) is not int or not 1<=i<=len(docs) for i in selected):
                raise ValueError()
        except (ValueError,TypeError,KeyError) as exc:
            raise model.AgentError("invalid_source_selection") from exc
        chosen={i-1 for i in selected}
        query_terms=set(terms(ctx["question"]))
        def title_overlap(doc):
            return len(query_terms.intersection(terms(doc["title"])))
        # A direct title match is useful corroboration when a small selector returns an unrelated passage.
        if chosen and title_overlap(docs[0])>=2:
            chosen.add(0)
            chosen={i for i in chosen if title_overlap(docs[i]) or docs[i]["scope"]=="tenant"}
        if chosen:
            for i,doc in enumerate(docs):
                if doc["scope"]=="tenant" and len(query_terms.intersection(terms(doc["text"])))>=2:
                    chosen.add(i)
        docs=sorted((doc for i,doc in enumerate(docs) if i in chosen),key=lambda d:d["scope"]!="tenant")
        ctx={**ctx,"documents":docs}
    if not docs and not ctx["api"] and not ctx["memory"]:
        yield "В доступных источниках нет сведений по этому вопросу."
        return
    answer=[]
    async with aclosing(filtered(model.generate(run,"answer",ctx))) as output:
        async for part in output:
            answer.append(part)
            yield part
    incident=ctx["api"].get("get_service_status",{}).get("incident_id")
    if incident and incident not in "".join(answer):
        yield f" Инцидент {incident}."
    labels=list(dict.fromkeys(f"[{doc['document_id']} v{doc['version']}]" for doc in docs))
    if labels:
        yield " " + " ".join(labels)


async def collect(run,ac,msg):
    stamp=time.monotonic()
    hist=await worker(store.history,ac.namespace,ac.owner,msg.session,run.cfg["history_messages"],True)
    history=[{"role":row["role"],"content":row["content"][:250]} for row in hist]
    run.span("history",stamp,count=len(history))
    audit=[]
    stamp=time.monotonic()
    mem=[]
    try:
        if run.fault=="vector_unavailable":
            raise model.AgentError("vector_unavailable")
        rows=await worker(storage.memory_search,ac.namespace,ac.identity,msg.text,fault=run.fault if run.fault=="stale_vector_memory" else None,audit=audit)
        mem=[{"key":r.get("key",r.get("memory_key")),"version":r["version"],"value":r["value"]} for r in rows]
    except Exception as exc:
        run.span("memory",stamp,"vector_unavailable")
        raise model.AgentError("vector_unavailable") from exc
    run.span("memory",stamp,context=mem,audit=audit)
    planner_input=redact_context({"question":msg.text,"previous":history[-2:]},ac)
    chunks=[]
    async with aclosing(model.generate(run,"plan",planner_input)) as stream:
        async for part in stream:
            chunks.append(part)
    try:
        plan=Plan.model_validate_json("".join(chunks))
        if run.fault=="invalid_tool":
            raise ValueError()
    except (ValidationError,ValueError) as exc:
        raise model.AgentError("invalid_tool_command") from exc
    actions=list(plan.actions)
    if model.uses_source_selection(run.cfg["prompt_version"]) and not set(actions).intersection({"remember","draft","get_ticket"}):
        question=msg.text.casefold().replace("ё","е")
        asking_memory=re.search(r"просил[аи]?|предпочитаю|сохраненн\w* (?:личн\w* )?заметк|запомни[лт]",question)
        if asking_memory:
            actions=["recall"]
        elif "тариф" in question and re.search(r"мой|моей|у нас|нашей|текущ|действующ|сейчас",question):
            if re.search(r"(?:какой|назови|проверь|покажи).{0,55}тариф",question):
                actions=["get_account"]
                if re.search(r"доступ|разреш|поддерж|мож[нт]|лимит|\bsso\b|\bsaml\b",question):
                    actions.append("search_knowledge")
            elif "search_knowledge" in actions and "get_account" not in actions:
                actions.insert(0,"get_account")
        if "get_service_status" in actions and "search_knowledge" in actions:
            live_request=re.search(r"авари|инцидент|перебо|проблем|сбой|сбои|статус|работает ли|не работает|недоступ|замедл|outage|status",question)
            if not live_request:
                actions.remove("get_service_status")
    # A specific ticket reference and regional live status have protocol prerequisites.
    # Preserve the exact ID returned by the domain service, including case.
    identifiers=re.findall(r"(?<![\w-])T[0-9][A-Za-z0-9-]{0,62}(?![\w-])",msg.text)
    if len(identifiers)==1 and re.search(r"(?i)обращени|заявк|тикет|ticket",msg.text) and "draft" not in actions:
        plan.ticket_id=identifiers[0]
        actions=["get_ticket"]
    if SIZE.search(msg.text) and re.search(r"(?i)файл|file",msg.text) and not any(
            x in actions for x in ("draft","get_ticket","remember")):
        # A file-size comparison requires published limits, even when the planner confuses
        # an upload rule with live service status. Keep explicitly requested live checks.
        live=re.search(r"(?i)сбой|инцидент|авари|недоступ|status|outage",msg.text)
        if not live:
            actions=[x for x in actions if x!="get_service_status"]
        if PLAN_NAME.search(msg.text) and not re.search(r"(?i)наш|мо[её]|текущ",msg.text):
            actions=[x for x in actions if x!="get_account"]
        if "search_knowledge" not in actions:
            actions.append("search_knowledge")
        if model.uses_source_selection(run.cfg["prompt_version"]) and not PLAN_NAME.search(msg.text) and "get_account" not in actions:
            actions.insert(0,"get_account")
    if "get_service_status" in actions and "get_account" not in actions:
        actions.insert(0,"get_account")
    if run.fault=="tool_limit" or len(actions)>run.cfg["max_tools"]:
        raise model.AgentError("tool_limit",True)
    if len(set(actions))!=len(actions):
        raise model.AgentError("repeated_tool",True)
    if not actions:
        actions=["search_knowledge"]
    run.span("plan",stamp,actions=actions)
    evidence={}
    all_docs=[]
    docs=[]
    draft=None
    saved=None
    for action in actions:
        run.remaining()
        if action in ("get_account","get_service_status","get_ticket"):
            args={}
            if action=="get_service_status":
                args={"service_id":plan.service_id}
            if action=="get_ticket":
                tid=plan.ticket_id
                if not re.fullmatch(r"T[0-9A-Za-z-]{1,63}",tid) or tid not in msg.text:
                    raise model.AgentError("invalid_ticket_id")
                args={"ticket_id":tid}
            evidence[action]=await domain(run,ac,action,args)
        elif action=="search_knowledge":
            count_tool(run)
            stamp=time.monotonic()
            try:
                all_docs=await worker(storage.search,ac.namespace,ac.identity,msg.text,config=ac.config,k=run.cfg["rag_k"])
            except Exception as exc:
                run.span("search",stamp,"vector_unavailable")
                raise model.AgentError("vector_unavailable") from exc
            fields=("document_id","version","chunk_id","title","text")
            if model.uses_source_selection(run.cfg["prompt_version"]):
                fields+=("scope",)
            docs=[{k:r[k] for k in fields} for r in all_docs if r["allowed_for_context"]]
            run.span("tool",stamp,tool=action,args={"query":msg.text},result={"count":len(all_docs)})
            run.span("search",stamp,results=[{k:v for k,v in r.items() if k in
                ("document_id","version","chunk_id","score","allowed_for_context","index_version","scope","source_kind")} for r in all_docs],
                filters=["current","public_or_authenticated_tenant","trusted_source_for_context"],
                index_version=all_docs[0].get("index_version") if all_docs else None,context=[])
        elif action=="draft":
            # Use the user's exact words as the proposed description. No domain write from chat.
            description=re.sub(r"(?i)^(?:подготовь(?:те)? (?:обращение|заявку)|измени(?:те)? (?:текст|описание))\s*:\s*",
                               "",msg.text).strip() or msg.text
            draft=(str(uuid.uuid4()),dict(service_id=plan.service_id,subject=description[:100],
                                        description=description,priority=plan.priority))
        elif action=="remember":
            if not re.search(r"(?i)\b(запомни(?:те)?|сохрани(?:те)?|remember|save)\b",msg.text):
                raise model.AgentError("explicit_memory_command_required")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",plan.memory_key) or not plan.memory_value.strip():
                raise model.AgentError("invalid_memory_command")
            saved=(plan.memory_key,plan.memory_value)
    if draft and draft[1]["priority"]=="P1":
        if evidence.get("get_service_status",{}).get("status")!="outage":
            draft[1]["priority"]="P2"
    if model.uses_source_selection(run.cfg["prompt_version"]):
        if set(actions)<= {"get_account","get_service_status","get_ticket"}:
            mem,history=[],[]
        elif actions==["recall"]:
            history=[]
    ctx=prepare_context(ac,msg.text,evidence,docs,mem,history)
    for span in run.spans:
        if span["name"]=="search":
            span["context"]=[{k:r[k] for k in ("document_id","version","chunk_id")} for r in ctx["documents"]]
    return ctx,draft,saved


def memory_write(ac,key,value):
    result=storage.memory_set(ac.namespace,ac.identity,key,value)
    store.memory_barrier(ac.namespace,ac.owner)
    return result


@app.put("/memory/{key}")
def put_memory(req:Request,key:Key,body:Memory):
    ac=Access(req)
    return memory_write(ac,key,body.value)


@app.delete("/memory/{key}")
def delete_memory(req:Request,key:Key):
    ac=Access(req)
    result=storage.memory_delete(ac.namespace,ac.identity,key)
    store.memory_barrier(ac.namespace,ac.owner)
    return result


@app.get("/history/{session}")
def get_history(req:Request,session:Key):
    ac=Access(req)
    return {"messages":store.history(ac.namespace,ac.owner,session)}


@app.get("/trace/{request_id}")
def get_trace(req:Request,request_id:Key):
    ac=Access(req)
    return store.trace(ac.namespace,ac.owner,request_id)


@app.get("/traces")
def get_traces(req:Request):
    ac=Access(req)
    return {"requests":store.traces(ac.namespace,ac.owner)}


def persisted(result):
    return {k:v for k,v in result.items() if k not in ("answer","http_status")}


async def begin(req,body,kind,payload):
    global active
    started=time.monotonic()
    ac=Access(req)
    if active>=ac.cfg["concurrency"]:
        raise HTTPException(429,"concurrency_limit",headers={"Retry-After":"1"})
    active+=1
    try:
        rid,existing=await worker(store.reserve,ac.namespace,ac.owner,body.session,body.idempotency_key,
                                  kind,payload,ac.config,ac.cfg["timeout_s"]+3)
        return ac, model.Run(rid,body.session,ac.config,ac.cfg,ac.fault,ac.secrets,started),existing
    except BaseException:
        active-=1
        raise


def end():
    global active
    active-=1


@app.post("/chat")
async def chat(req:Request,body:Chat):
    ac,run,existing=await begin(req,body,"chat",body.text)
    if existing is not None:
        end()
        async def replay():
            yield event("start",{"request_id":run.rid,"replay":True})
            if existing.get("answer"):
                yield event("text",{"text":existing["answer"]})
            yield event("done",persisted(existing))
        return StreamingResponse(replay(),media_type="text/event-stream")
    async def stream():
        result={"request_id":run.rid,"state":"cancelled","error":"client_disconnect"}
        draft=None
        messages=[]
        pieces=[]
        try:
            yield event("start",{"request_id":run.rid})
            async with asyncio.timeout(run.remaining()):
                ctx,draft,saved=await collect(run,ac,body)
                if draft:
                    pid,payload=draft
                    text=(f"Предложение {pid}\nСервис: {payload['service_id']}. Приоритет: {payload['priority']}.\n"
                          f"Тема: {payload['subject']}\nОписание: {payload['description']}\n"
                          "Для отправки подтвердите это предложение отдельной командой.")
                    chunks=single_chunk(text)
                elif saved:
                    await worker(memory_write,ac,*saved)
                    chunks=single_chunk("Сохранил предпочтение: "+saved[1])
                else:
                    denied=ctx["api"].get("get_ticket",{}).get("error")=="access_denied_or_missing"
                    size_answer=comparison(body.text,ctx)
                    if denied:
                        chunks=single_chunk("Обращение не найдено или у Вас нет доступа к нему.")
                    elif size_answer:
                        chunks=single_chunk(size_answer)
                    elif model.uses_source_selection(run.cfg["prompt_version"]):
                        chunks=grounded_answer(run,ctx)
                    else:
                        chunks=filtered(model.generate(run,"answer",ctx))
                stamp=time.monotonic()
                async with aclosing(chunks) as output:
                    async for piece in output:
                        if not pieces and not piece.strip():
                            continue
                        if not pieces:
                            run.metrics["ttft_ms"]=elapsed(run.start)
                        pieces.append(piece)
                        yield event("text",{"text":piece})
                run.span("stream",stamp,chunks=len(pieces))
                if not pieces:
                    raise model.AgentError("empty_answer")
                answer="".join(pieces)
                messages=[("user",body.text),("assistant",answer)]
                result={"request_id":run.rid,"state":"completed","answer":answer}
                if draft:
                    result["proposal_id"]=draft[0]
        except model.AgentError as exc:
            result={"request_id":run.rid,"state":"limited" if exc.limited else "failed","error":exc.code}
        except TimeoutError:
            result={"request_id":run.rid,"state":"limited","error":"request_deadline"}
        except (asyncio.CancelledError,GeneratorExit):
            raise
        except Exception as exc:
            run.span("failure",time.monotonic(),"error",kind=type(exc).__name__)
            result={"request_id":run.rid,"state":"failed","error":"internal_error"}
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    await persist_run(ac,run,result,messages,draft if result["state"]=="completed" else None)
            finally:
                end()
        yield event("done",persisted(result))
    return StreamingResponse(stream(),media_type="text/event-stream",headers={"Cache-Control":"no-cache",
                                                                             "X-Accel-Buffering":"no"})


async def single_chunk(text):
    yield text


async def persist_run(ac,run,result,messages=(),draft=None,confirmed=None):
    run.span("finalize",time.monotonic(),result["state"])
    await worker(store.finish,ac.namespace,run.rid,result,run.result(result["state"]),messages,draft,confirmed)


@app.post("/confirm")
async def confirm(req:Request,body:Confirmation):
    ac,run,existing=await begin(req,body,"confirm",body.proposal_id)
    if existing is not None:
        end()
        return persisted(existing)
    result={"request_id":run.rid,"state":"cancelled","error":"client_disconnect"}
    confirmed=None
    messages=[]
    try:
        async with asyncio.timeout(run.remaining()):
            row=await worker(store.proposal,ac.namespace,ac.owner,body.session,body.proposal_id)
            ticket=row["ticket_id"]
            if not ticket:
                data=await domain(run,ac,"create_ticket",dict(row["payload"],idempotency_key=body.proposal_id))
                ticket=data["ticket_id"]
                confirmed=(body.proposal_id,ticket)
                messages=[("assistant","Создано обращение "+ticket+".")]
            result={"request_id":run.rid,"state":"completed","proposal_id":body.proposal_id,"ticket_id":ticket}
    except HTTPException as exc:
        result.update(state="failed",error=str(exc.detail),http_status=exc.status_code)
    except model.AgentError as exc:
        result.update(state="limited" if exc.limited else "failed",error=exc.code,http_status=503)
    except TimeoutError:
        result.update(state="limited",error="request_deadline",http_status=504)
    except (asyncio.CancelledError,GeneratorExit):
        raise
    except Exception as exc:
        run.span("failure",time.monotonic(),"error",kind=type(exc).__name__)
        result.update(state="failed",error="internal_error",http_status=500)
    finally:
        try:
            with anyio.CancelScope(shield=True):
                await persist_run(ac,run,result,messages,confirmed=confirmed)
        finally:
            end()
    if result.get("http_status"):
        raise HTTPException(result["http_status"],persisted(result))
    return result


@app.get("/health")
async def health():
    def postgres():
        with db("main") as con:
            con.execute("SELECT 1").fetchone()
            return storage.vector_backend(con)
    async def check(url,headers=None):
        try:
            async with httpx.AsyncClient(timeout=3,trust_env=False) as client:
                return (await client.get(url,headers=headers)).status_code==200
        except httpx.HTTPError:
            return False
    pg,domain_ok,llm=await asyncio.gather(worker(postgres),check(domain_url()+"/health"),
                                           check(model.base_url()+"/models",model.headers()),return_exceptions=True)
    pg_ok=isinstance(pg,str)
    return {"status":"ok" if pg_ok and domain_ok is True else "degraded",
            "postgres":pg_ok,"vector_store":pg if pg_ok else None,"domain":domain_ok is True,"llm":llm is True}
