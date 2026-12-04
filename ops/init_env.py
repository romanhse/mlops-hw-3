"""Сгенерировать приватные реквизиты только при первом запуске."""
import json
import os
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / ".env"
def generate():
    return secrets.token_hex(24)
tokens = {name: generate() for name in ("alice", "anton", "olga", "boris")}
try:
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    pass
else:
    with os.fdopen(fd, "w") as f:
        print("NIMBUS_TOKENS='" + json.dumps(tokens, separators=(",", ":")) + "'", file=f)
        print("NIMBUS_SERVICE_KEY=" + generate(), file=f)
        print("NIMBUS_EVAL_KEY=" + generate(), file=f)
        print("POSTGRES_PASSWORD=" + generate(), file=f)
