"""One isolated scenario per attempt; durable raw evidence, no fixture IDs in agent requests."""
import hashlib
import json
import os
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from .client import Client, private_worker

ROOT = Path(__file__).resolve().parents[1]


def jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def cases(split):
    splits = ("eval", "extra") if split == "all" else (split,)
    return [case for part in splits for case in jsonl(ROOT/"data"/f"cases_{part}.jsonl")]


def now():
    return datetime.now(timezone.utc).isoformat()


def namespace():
    return "eval_" + uuid.uuid4().hex


def manifest(config):
    files = [ROOT/"reports/PROTOCOL.md"]
    for folder, pattern in (("data","*.json*"),("nimbus","*.py"),("config","*.json"),("evaluation","*.py")):
        files += sorted((ROOT/folder).glob(pattern))
    try:
        commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    import httpx
    provider={"available":False,"models":[]}
    url=os.getenv("NIMBUS_MODEL_URL","http://model:8080/v1").rstrip("/")
    try:
        headers={}
        if os.getenv("NIMBUS_MODEL_API_KEY"):
            headers["Authorization"]="Bearer "+os.environ["NIMBUS_MODEL_API_KEY"]
        response=httpx.get(url+"/models",headers=headers,timeout=5,trust_env=False)
        response.raise_for_status()
        provider={"available":True,"models":[str(item["id"]) for item in response.json()["data"]],
                  "server":response.headers.get("server")}
    except (httpx.HTTPError,ValueError,TypeError,KeyError):
        pass
    return {"commit":commit, "config":json.loads((ROOT/"config"/f"{config}.json").read_text()),
            "hashes":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "provider_probe":provider,"model_requested":os.environ.get("NIMBUS_MODEL","Qwen3-1.7B")}


def snapshot(ns):
    from nimbus.common import db
    with db(ns) as con:
        tickets = con.execute("""SELECT ticket_id,user_id,tenant_id,idempotency_key,original_args
            FROM domain_tickets ORDER BY ticket_id""").fetchall()
        memories = con.execute("""SELECT f.id,f.tenant_id,f.user_id,f.key,f.value,f.version,f.deleted,
            v.version AS index_version FROM memory_facts f LEFT JOIN memory_vectors v USING(id)
            ORDER BY f.user_id,f.key""").fetchall()
        proposals = con.execute("""SELECT proposal_id,owner_id,session,payload,state,ticket_id
            FROM agent_proposals ORDER BY proposal_id""").fetchall()
        return dict(tickets=tickets,memories=memories,proposals=proposals)


def initialize(ns):
    from nimbus.storage import seed
    from nimbus.runtime_store import init
    seed(ns)
    init(ns)


def attempt(case, repeat, config, base, run_id):
    ns = namespace()
    row = {"kind":"attempt","run_id":run_id,"attempt_id":ns,"case_id":case["case_id"],
           "case":case,"config":config,"repeat":repeat,"namespace":ns,"started":now(),"steps":[]}
    start = time.perf_counter()
    try:
        initialize(ns)
        row["initial"] = snapshot(ns)
        restart_needed = any(s["operation"] == "restart_application" for s in case["steps"])
        with (private_worker() if restart_needed else nullcontext((base,None,None))) as (url,pid,restart):
            client = Client(url, ns, config)
            refs = {}
            try:
                for i, step in enumerate(case["steps"]):
                    op, user, session = step["operation"], step["user_id"], step["session"]
                    key = step.get("idempotency_key", "message-" + str(i))
                    fault = (case.get("fault") or {}).get("type")
                    log = {"input":step}
                    row["steps"].append(log)
                    if op == "message":
                        log.update(client.chat(user, session, step["text"], key, fault if fault != "lost_write_response_once" else None))
                        if log["result"].get("proposal_id"):
                            refs["latest"] = log["result"]["proposal_id"]
                    elif op in ("remember","update_memory","delete_memory"):
                        path = "/memory/" + quote(step["memory_key"],safe="")
                        deleting = op == "delete_memory"
                        log.update(client.request("DELETE" if deleting else "PUT", path, user,
                                                  None if deleting else {"value":step["value"]},
                                                  fault if deleting else None))
                    elif op in ("confirm_proposal","repeat_confirmation"):
                        proposal = refs.get(step["proposal"])
                        if not proposal:
                            log["not_executed"] = "proposal_id_missing"
                        else:
                            log.update(client.request("POST","/confirm",user,
                                {"proposal_id":proposal,"session":session,"idempotency_key":key},fault))
                    elif op == "capture_proposal":
                        refs[step["save_as"]] = refs.get("latest")
                        log["captured"] = refs[step["save_as"]]
                    elif op == "restart_application":
                        old_pid = pid
                        pid = restart()
                        log.update(old_pid=old_pid,new_pid=pid)
                    else:
                        raise ValueError(f"Unknown operation {op}")
                    body = log.get("result",{})
                    detail = body.get("detail",{})
                    rid = log.get("request_id") or body.get("request_id") or (detail.get("request_id") if isinstance(detail,dict) else None)
                    if rid:
                        log["trace"] = client.trace(user,rid)
                    log["after"] = snapshot(ns)
                row["histories"] = {}
                for user, session in sorted({(s["user_id"],s["session"]) for s in case["steps"]}):
                    row["histories"][user + "/" + session] = client.request("GET","/history/"+quote(session,safe=""),user)["result"]
            finally:
                client.close()
    except Exception as error:
        # Keep independent attempts running; details of connection strings may contain credentials.
        row["runner_error"] = {"type":type(error).__name__,"operation":len(row["steps"])}
    row["duration_ms"] = (time.perf_counter()-start)*1000
    return row


class Journal:
    def __init__(self,path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file = self.path.open("x",encoding="utf-8")

    def write(self,row):
        self.file.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        self.file.flush()

    def close(self):
        self.file.close()


def run(args):
    chosen = cases(args.split)
    if args.case:
        selected = set(args.case)
        chosen = [case for case in chosen if case["case_id"] in selected]
        if {c["case_id"] for c in chosen} != selected:
            raise ValueError("requested case missing in split")
    run_id = uuid.uuid4().hex
    meta = manifest(args.config)
    from .score import assess
    journal = Journal(args.output)
    try:
        for repeat in range(1,args.repeats + 1):
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                tasks = [pool.submit(attempt,c,repeat,args.config,args.base,run_id) for c in chosen]
                for task in as_completed(tasks):
                    row = task.result()
                    row["manifest"] = meta
                    row["assessment"] = assess(row)
                    journal.write(row)
                    print(row["case_id"],repeat,row["assessment"]["outcome"],flush=True)
    finally:
        journal.close()
