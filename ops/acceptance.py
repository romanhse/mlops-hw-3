"""Private live acceptance run. Execute with ops/native exec python -m ops.acceptance."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from evaluation.client import Client, private_worker, sse
from nimbus.common import ROOT, db
from nimbus.storage import index_document, search, seed


class WorkerClient(Client):
    def headers(self, user, fault=None):
        headers = super().headers(user, fault)
        del headers["X-Nimbus-Config"]
        return headers


def stamp():
    return datetime.now(timezone.utc).isoformat()


def counts(ns):
    with db(ns) as conn:
        counts_row = conn.execute("""
            SELECT (SELECT count(*) FROM domain_tickets) AS tickets,
                   (SELECT count(*) FROM knowledge_chunks) AS chunks,
                   (SELECT count(*) FROM knowledge_versions) AS documents""").fetchone()
        tickets = conn.execute("""
            SELECT ticket_id, idempotency_key, payload FROM domain_tickets
            WHERE idempotency_key IS NOT NULL ORDER BY ticket_id""").fetchall()
    return dict(counts_row, created=tickets)


def review_index(ns):
    documents = [json.loads(line) for line in (ROOT / "data/knowledge.jsonl").read_text().splitlines()]
    doc = next(d for d in documents if d["document_id"] == "upload_limits" and d["status"] == "current")
    state = json.loads((ROOT / "data/service_state.json").read_text())
    identity = next(i for i in state["identities"] if i["user_id"] == "alice")
    query = "Укажите максимальный размер загружаемого файла на тарифе Team"

    def snapshot():
        return [r for r in search(ns, identity, query, k=32) if r["document_id"] == doc["document_id"]]

    before = snapshot()
    updated = dict(doc, version=doc["version"] + 1, text="Проверочная версия только для изолированного стенда. "
                   "Максимальный размер одного загружаемого файла на Team равен 1536 МиБ.")
    index_document(ns, updated)
    after = snapshot()
    seed(ns)
    after_seed = snapshot()
    return {"before": before, "after": after, "after_seed": after_seed,
            "passed": bool(before and after and after_seed and
                           before[0]["index_version"] != after[0]["index_version"] and
                           {r["version"] for r in after + after_seed} == {updated["version"]} and
                           all("1536" in r["text"] for r in after + after_seed))}


def cancellation(client, session):
    before = client.request("GET", "/history/" + session, "alice")["result"]["messages"]
    body = {"session": session, "idempotency_key": "client-disconnect",
            "text": "Расскажи подробно, как работает история версий файлов на тарифе Business."}
    with client.http.stream("POST", client.base + "/chat", headers=client.headers("alice"), json=body) as response:
        response.raise_for_status()
        events = sse(response.iter_lines())
        first = next(events)
        assert first[0] == "start", first[0]
        request_id = first[1]["request_id"]
        # The HTTP connection is deliberately closed right after a real start event.
    for _ in range(100):
        trace = client.trace("alice", request_id)
        if trace.get("state") in {"completed", "failed", "cancelled", "limited"}:
            break
        time.sleep(.1)
    after = client.request("GET", "/history/" + session, "alice")["result"]["messages"]
    return {"trace": trace, "first_event": first, "history_before": before, "history_after": after,
            "passed": trace.get("state") == "cancelled" and before == after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Empty directory for acceptance-*.json")
    args = parser.parse_args()
    ns = "acceptance_" + uuid4().hex[:12]
    out = args.output or ROOT / "reports" / "evidence" / ns
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("acceptance-*.json")):
        raise SystemExit("Directory already contains acceptance evidence; choose a fresh --output directory.")
    manifest = {"namespace": ns, "started_utc": stamp(), "model": os.environ.get("NIMBUS_MODEL"),
                "config_header_sent": False, "workers": [], "checks": {}, "conversations": {}}
    patterns = ("nimbus/*.py", "config/*.json", "data/knowledge.jsonl", "data/service_state.json", "ops/acceptance.py")
    manifest["sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for pattern in patterns for p in sorted(ROOT.glob(pattern))}
    with db(ns) as conn:
        manifest["postgres"] = conn.execute("SELECT version() AS version").fetchone()["version"]

    def write(label, data):
        with (out / ("acceptance-" + label + ".json")).open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
            file.write("\n")

    def check(label, passed):
        manifest["checks"][label] = bool(passed)
        print(label, "PASS" if passed else "FAIL", flush=True)

    def chat(label, session, question):
        rec = client.chat("alice", session, question, label)
        trace = client.trace("alice", rec.get("request_id"))
        item = {"question": question, "answer": rec["answer"], "http_status": rec["status"],
                "result": rec["result"], "client_ttft_ms": rec["ttft_ms"], "client_total_ms": rec["total_ms"],
                "trace": trace}
        write(label, item)
        manifest["conversations"][label] = {"request_id": rec.get("request_id"), "config": trace.get("config"),
                                            "state": trace.get("state")}
        return item

    def history():
        r = client.request("GET", "/history/switch", "alice")
        assert r["status"] == 200
        return r["result"]["messages"]

    try:
        seed(ns)
        manifest["initial_state"] = counts(ns)
        os.environ["NIMBUS_CONFIG"] = "baseline"
        with private_worker() as (url, pid, restart):
            client = WorkerClient(url, ns, "baseline")
            try:
                manifest["workers"].append({"pid": pid, "config": "baseline", "at": stamp()})
                normal = chat("normal", "switch", "Каков максимальный размер одного файла на тарифе Team?")
                hits = [h for s in normal["trace"].get("spans", []) if s["name"] == "search" for h in s["context"]]
                check("ordinary_answer_with_source", normal["trace"].get("state") == "completed" and
                      any(h["document_id"] == "upload_limits" for h in hits) and
                      "upload_limits" in normal["answer"] and "1024" in normal["answer"])
                pref = client.request("PUT", "/memory/answer_style", "alice", {"value": "инструкции для Linux"})
                manifest["memory_write"] = pref
                check("explicit_memory_write", pref["status"] == 200 and pref["result"]["value"] == "инструкции для Linux")
                before_switch = history()
                os.environ["NIMBUS_CONFIG"] = "candidate"
                next_pid = restart()
                manifest["workers"].append({"pid": next_pid, "config": "candidate", "at": stamp()})
                after_switch = history()
                check("history_after_restart", len(before_switch) >= 2 and after_switch == before_switch and next_pid != pid)
                multi = chat("multi", "switch", "Проверь текущий тариф нашей организации и состояние загрузки файлов в нашем регионе. Назови тариф и состояние.")
                actions = [s.get("tool") for s in multi["trace"].get("spans", []) if s["name"] == "tool" and s["status"] == "ok"]
                check("multiple_http_tools", multi["trace"].get("state") == "completed" and {"get_account", "get_service_status"} <= set(actions))
                mem = chat("memory", "new-session", "Для какой операционной системы я просил давать инструкции?")
                memory_sent = [m for s in mem["trace"].get("spans", []) if s["name"] == "llm" and s.get("phase") == "answer"
                               for m in s.get("context", {}).get("memory", [])]
                check("memory_in_new_dialogue", any("Linux" in m.get("value", "") for m in memory_sent) and "linux" in mem["answer"].lower())
                draft = chat("draft", "ticket", "Подготовь обращение в поддержку по сервису upload: загрузка файла завершается ошибкой.")
                proposal = draft["result"].get("proposal_id")
                check("proposal_without_write", bool(proposal) and counts(ns)["tickets"] == manifest["initial_state"]["tickets"])
                if proposal:
                    body = {"session": "ticket", "idempotency_key": "confirm-one", "proposal_id": proposal}
                    verified = client.request("POST", "/confirm", "alice", body, "lost_write_response_once")
                    data = verified["result"]
                    trace = client.trace("alice", data.get("request_id"))
                    second = client.request("POST", "/confirm", "alice", dict(body, idempotency_key="confirm-again"))
                    write("recovery", {"first_confirmation": verified, "repeat_confirmation": second, "trace": trace})
                    tools = [s for s in trace.get("spans", []) if s.get("tool") == "create_ticket"]
                    check("lost_write_response_recovery", verified["status"] == second["status"] == 200
                          and data.get("ticket_id") and data["ticket_id"] == second["result"].get("ticket_id")
                          and [s["status"] for s in tools] == ["domain_transport", "ok"])
                else:
                    check("lost_write_response_recovery", False)
                before_seed = counts(ns)
                seed(ns)
                after_seed = counts(ns)
                manifest["reseed"] = {"before": before_seed, "after": after_seed}
                check("reseed_preserves_ticket", before_seed == after_seed and len(before_seed["created"]) == 1
                      and before_seed["tickets"] == manifest["initial_state"]["tickets"] + 1)
                before_rollback = history()
                os.environ["NIMBUS_CONFIG"] = "baseline"
                rollback_pid = restart()
                manifest["workers"].append({"pid": rollback_pid, "config": "baseline", "at": stamp()})
                after_rollback = history()
                rollback = chat("rollback", "switch", "Как долго на Team хранятся файлы в корзине?")
                final_history = history()
                manifest["history"] = {"before_switch": before_switch, "after_switch": after_switch,
                                       "before_rollback": before_rollback, "after_rollback": after_rollback,
                                       "after_rollback_chat": final_history}
                check("rollback_preserves_history", before_rollback == after_rollback and len(after_rollback) >= 4
                      and final_history[:len(after_rollback)] == after_rollback and len(final_history) > len(after_rollback)
                      and len({pid, next_pid, rollback_pid}) == 3)
                check("actual_config_switch", [x["trace"].get("config") for x in (normal, multi, rollback)] ==
                      ["baseline", "candidate", "baseline"])
                cancel = cancellation(client, "disconnect")
                write("cancel", cancel)
                check("real_client_cancellation", cancel["passed"])
                update = review_index(ns)
                write("document", update)
                check("updated_document_and_seed", update["passed"])
                # Domain ACL demonstration via authenticated operator-internal connection. Only status is exported.
                headers = client.headers("alice")
                headers["X-Service-Key"] = os.environ["NIMBUS_SERVICE_KEY"]
                denial = client.http.post(os.environ["NIMBUS_DOMAIN_URL"] + "/tools/get_ticket",
                                          headers=headers, json={"ticket_id": "T200"})
                check("foreign_ticket_denied", denial.status_code == 404)
                manifest["foreign_ticket_http_status"] = denial.status_code
            finally:
                client.close()
    except Exception as exc:
        # Never serialize exceptions that can include credentials or full HTTP headers.
        manifest["exception_type"] = type(exc).__name__
        raise
    finally:
        manifest["finished_utc"] = stamp()
        write("manifest", manifest)
    return 0 if all(manifest["checks"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
