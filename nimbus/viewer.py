"""Локальный просмотр запросов и этапов агента по токену владельца."""
import os
from uuid import UUID

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response

app = FastAPI(docs_url=None, redoc_url=None)
PAGE = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Трассы NimbusDesk</title>
<style>body{font:16px/1.5 system-ui;color:#17233a;max-width:76rem;margin:auto;padding:2rem}input,button,select{font:inherit;padding:.45rem;margin:.25rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f8;padding:1rem}button,select{cursor:pointer}label{display:block}</style>
<h1>Трассы NimbusDesk</h1><form id="login"><label>Токен пользователя <input id="token" type="password" autocomplete="off" required></label><button>Загрузить запросы</button></form>
<p id="status" role="status"></p><label hidden id="choose">Запрос <select id="requests"></select></label><pre id="details" hidden></pre>
<script>
const byId=id=>document.getElementById(id);
async function read(path){const r=await fetch(path,{headers:{Authorization:'Bearer '+byId('token').value}});if(!r.ok)throw Error('HTTP '+r.status); return r.json()}
async function show(){byId('details').textContent=JSON.stringify(await read('/api/traces/'+byId('requests').value),null,2);byId('details').hidden=false}
byId('login').onsubmit=async e=>{e.preventDefault();byId('choose').hidden=true;byId('details').hidden=true;byId('requests').replaceChildren();try{const data=await read('/api/traces');for(const r of data.requests){byId('requests').add(new Option([r.started,r.session,r.config,r.state].join(' · '),r.request_id))}byId('status').textContent='Запросов: '+data.requests.length;if(data.requests.length){byId('choose').hidden=false;await show()}}catch(e){byId('status').textContent=e.message}};
byId('requests').onchange=()=>show().catch(e=>byId('status').textContent=e.message);
</script></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok"}


async def proxy(path, authorization):
    if not authorization:
        raise HTTPException(401, "Требуется токен владельца")
    try:
        async with httpx.AsyncClient(timeout=8) as client:
            response = await client.get(os.environ["NIMBUS_AGENT_URL"] + path, headers={"Authorization": authorization})
    except httpx.HTTPError:
        raise HTTPException(503, "Агент недоступен")
    return Response(content=response.content, status_code=response.status_code, media_type="application/json",
                    headers={"Cache-Control": "no-store"})


@app.get("/api/traces")
async def traces(authorization: str = Header(default="")):
    return await proxy("/traces", authorization)


@app.get("/api/traces/{request_id}")
async def trace(request_id: UUID, authorization: str = Header(default="")):
    return await proxy("/trace/" + str(request_id), authorization)
