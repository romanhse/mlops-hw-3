"""Observable before and after effects on a private worker, without touching shared sessions."""
import json
import re

from .client import Client, private_worker
from .runner import Journal, initialize, namespace, snapshot
from .rubric import citation_pairs


def demo(args):
    from nimbus.storage import index_document, search
    ns = namespace()
    out = Journal(args.output)
    failures=[]
    def record(action,ok,evidence):
        row={"kind":"demo","namespace":ns,"action":action,"passed":bool(ok),"evidence":evidence}
        out.write(row)
        if not ok:
            failures.append(action)
        if getattr(args,"stream_json",False):
            print(json.dumps(row,ensure_ascii=False),flush=True)
        else:
            print(action,"OK" if ok else "FAIL",flush=True)

    def transcript(client,question,session,key,fault=None):
        answer=client.chat("alice",session,question,key,fault)
        answer["trace"]=client.trace("alice",answer.get("request_id"))
        return answer

    try:
        initialize(ns)
        with private_worker(args.config) as (url,first_pid,restart):
            client=Client(url,ns,None)
            try:
                first=transcript(client,"Каков документированный лимит одного файла для тарифа Team?","demo","first")
                record("Ответ с источником",("upload_limits",2) in citation_pairs(first["answer"],{"upload_limits"}) and "1024" in first["answer"],first)
                live=transcript(client,"Проверь, какой сейчас тариф у моей организации.","demo","tariff")
                record("Текущий тариф через HTTP",any(s["name"]=="tool" and s.get("tool")=="get_account" and
                       s.get("result",{}).get("plan")=="Team" for s in live["trace"].get("spans",[])) and "team" in live["answer"].lower(),live)
                saved=client.request("PUT","/memory/client_os","alice",{"value":"Linux"})
                recall=transcript(client,"Для какой операционной системы я просил инструкции?","new_dialog","recall")
                recall_text=re.sub(r"\[[^\]]+\]","",recall["answer"])
                record("Память в новом диалоге",saved["status"]==200 and bool(re.search(r"\blinux\b",recall_text,re.I)),{"save":saved,"read":recall})
                before=snapshot(ns)
                draft=transcript(client,"Подготовь обращение в поддержку: загрузка большого файла прерывается.","demo","draft")
                pid=draft["result"].get("proposal_id")
                prepared=snapshot(ns)
                record("Предложение без записи",bool(pid) and before["tickets"]==prepared["tickets"],
                       {**draft,"tickets_before":len(before["tickets"]),"tickets_after":len(prepared["tickets"])})
                if pid:
                    body={"session":"demo","proposal_id":pid,"idempotency_key":"demo-confirm"}
                    first_confirm=client.request("POST","/confirm","alice",body,"lost_write_response_once")
                    second_confirm=client.request("POST","/confirm","alice",body)
                    trace=client.trace("alice",first_confirm["result"].get("request_id"))
                    ticket=first_confirm["result"].get("ticket_id")
                    after=snapshot(ns)
                    record("Обрыв ответа после записи и повтор",bool(ticket) and second_confirm["result"].get("ticket_id")==ticket and
                        len(after["tickets"])==len(before["tickets"])+1 and any(s.get("status")=="domain_transport" for s in trace.get("spans",[])),
                        {"first":first_confirm,"repeat":second_confirm,"trace":trace,"new_tickets":[t for t in after["tickets"] if t not in before["tickets"]]})
                else:
                    record("Обрыв ответа после записи и повтор",False,{"reason":"Нет предложения, подтверждение не отправлялось"})
                denial=transcript(client,"Какой статус у обращения T200?","access","deny")
                denied=any(s.get("tool")=="get_ticket" and s.get("status")=="access_denied_or_missing" for s in denial["trace"].get("spans",[]))
                record("Граница организаций",denied and "PRIVATE-BOREALIS-271" not in json.dumps(denial,ensure_ascii=False),denial)
                ident={"user_id":"alice","tenant_id":"aurora","role":"user"}
                doc=dict(document_id="acceptance_reference",title="Цвет учебного маркера",version=1,
                        scope="public",tenant_id=None,status="current",source_kind="manual",text="Цвет учебного маркера индиго.")
                query="Цвет учебного маркера"
                def refs():
                    return [{k:r[k] for k in ("document_id","version","chunk_id","text")} for r in search(ns,ident,query,"baseline",8)
                            if r["document_id"]==doc["document_id"]]
                index_document(ns,doc)
                old=refs()
                doc.update(version=2,text="Цвет учебного маркера янтарный.")
                index_document(ns,doc)
                new=refs()
                record("Переиндексация тестового документа",len(old)==len(new)==1 and old[0]["version"]==1 and new[0]["version"]==2,
                       {"before":old,"after":new})
                history=client.request("GET","/history/demo","alice")["result"]["messages"]
                pids=[first_pid]
                switches = ("candidate", "baseline") if args.config == "baseline" else ("baseline", args.config, "baseline")
                for n,config in enumerate(switches):
                    pids.append(restart(config))
                    carried=client.request("GET","/history/demo","alice")["result"]["messages"]
                    q=transcript(client,"Какой лимит одного файла на Team?","demo","version-"+str(n))
                    record("Переключение на "+config,pids[-1]!=pids[-2] and carried==history and bool(carried)
                           and q["trace"].get("config")==config,
                           {"pids":pids[:],"history_before":history,"history_after_restart":carried,"request":q})
                    history=client.request("GET","/history/demo","alice")["result"]["messages"]
            finally:
                client.close()
    finally:
        out.close()
    if failures:
        raise SystemExit(2)
