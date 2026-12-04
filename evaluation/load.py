"""Real client-side timing, with seed and trace I/O outside the timed cohort."""
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from .client import Client
from .runner import Journal, initialize, manifest, namespace, now
from .summary import distribution

MIX = (
    "Каков максимальный размер одного файла на тарифе Team?",
    "Какой тариф сейчас подключён у нашей организации?",
    "Как сейчас работает загрузка для нашей организации?",
)


def load(args):
    config, width = args.config, args.concurrency
    run_id = uuid.uuid4().hex
    meta = manifest(config)
    journal = Journal(args.output)
    try:
        for phase, count in (("warmup",3),("measured",30)):
            clients = []
            try:
                for _ in range(count):
                    ns = namespace()
                    initialize(ns)
                    clients.append(Client(args.base, ns, config))
                # Start all available lanes together. Each worker stays backlogged.
                lanes = min(width,count)
                barrier = Barrier(lanes+1)
                def lane(i):
                    barrier.wait()
                    rows = []
                    for j in range(i,count,lanes):
                        start = time.perf_counter()
                        res = clients[j].chat("alice","load",MIX[j % len(MIX)],"load")
                        end = time.perf_counter()
                        rows.append(dict(kind="load",run_id=run_id,phase=phase,index=j,concurrency=width,
                                         config=config,namespace=clients[j].namespace,request=MIX[j % len(MIX)],
                                         sent_at=start,ended_at=end,**res))
                    return rows

                with ThreadPoolExecutor(max_workers=lanes) as pool:
                    jobs = [pool.submit(lane,i) for i in range(lanes)]
                    started = now()
                    barrier.wait()
                    rows = sorted([row for job in jobs for row in job.result()],key=lambda row:row["index"])
                first = min(row["sent_at"] for row in rows)
                duration = max(row["ended_at"] for row in rows)-first
                for row in rows:
                    row["sent_offset_ms"] = (row.pop("sent_at")-first)*1000
                    row["end_offset_ms"] = (row.pop("ended_at")-first)*1000
                    try:
                        row["trace"] = clients[row["index"]].trace("alice",row.get("request_id"))
                    except Exception as error:
                        row["trace"] = {"trace_error":type(error).__name__}
                    row["manifest"] = meta
                    row["started"] = started
                    row["success"] = row["result"].get("state") == "completed" and row["ttft_ms"] is not None
                    journal.write(row)
                print(phase, count, "success",sum(r["success"] for r in rows),"r/s",round(count/duration,3),
                      "TTFT ms",distribution([r["ttft_ms"] for r in rows]),"total ms",
                      distribution([r["total_ms"] for r in rows]),flush=True)
            finally:
                for client in clients:
                    client.close()
    finally:
        journal.close()
