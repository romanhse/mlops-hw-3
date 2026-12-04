"""CLI демонстрации агента. Токен берётся из окружения процесса."""
import argparse
import json
import os
import uuid

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="alice")
    parser.add_argument("--session", default="demo")
    parser.add_argument("--key", default=None, help="Стабильный ключ повтора запроса")
    action = parser.add_subparsers(dest="action", required=True)
    for name in ("chat", "confirm", "delete", "trace"):
        entry = action.add_parser(name)
        entry.add_argument("value")
    mem = action.add_parser("remember")
    mem.add_argument("name")
    mem.add_argument("value")
    action.add_parser("history")
    action.add_parser("traces")
    args = parser.parse_args()
    base = os.environ.get("NIMBUS_AGENT_URL", "http://127.0.0.1:8000")
    token = os.environ.get("NIMBUS_CLIENT_TOKEN") or json.loads(os.environ["NIMBUS_TOKENS"])[args.user]
    headers = {"Authorization": "Bearer " + token}
    key = args.key or uuid.uuid4().hex
    with httpx.Client(base_url=base, headers=headers, timeout=120) as c:
        if args.action == "chat":
            with c.stream("POST", "/chat", json={"session": args.session, "text": args.value, "idempotency_key": key}) as r:
                if r.is_error: raise SystemExit(f"HTTP {r.status_code}: {r.read().decode()}")
                event = ""
                for line in r.iter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        raw = json.loads(line[5:])
                        if event == "text": print(raw["text"], end="", flush=True)
                        elif event == "done": print("\n" + json.dumps(raw, ensure_ascii=False))
            return
        if args.action == "confirm":
            r = c.post("/confirm",json={"session":args.session,"proposal_id":args.value,"idempotency_key":key})
        elif args.action == "remember":
            r = c.put("/memory/" + args.name, json={"value":args.value})
        elif args.action == "delete":
            r = c.delete("/memory/" + args.value)
        elif args.action == "history":
            r = c.get("/history/" + args.session)
        elif args.action == "traces":
            r = c.get("/traces")
        else:
            r = c.get("/trace/" + args.value)
        print(json.dumps(r.json(),ensure_ascii=False,indent=2))
        r.raise_for_status()


if __name__ == "__main__":
    main()
