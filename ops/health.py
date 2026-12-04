import os
import sys
import httpx

base = os.environ.get("NIMBUS_AGENT_URL", "http://127.0.0.1:8000")
viewer = os.environ.get("NIMBUS_VIEWER_URL", "http://viewer:8002")
with httpx.Client(timeout=8, trust_env=False) as client:
    agent = client.get(base + "/health")
    agent.raise_for_status()
    state = agent.json()
    traces = client.get(viewer + "/health")
    print("Agent:", state, "Trace viewer:", traces.status_code)
    if state["status"] != "ok" or traces.status_code != 200: sys.exit(1)
    if not state["llm"]: print("LLM недоступна. Настройте NIMBUS_MODEL_URL перед оценкой.")
