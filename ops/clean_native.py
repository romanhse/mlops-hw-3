"""Удаление одного кластера, доступное только через явную команду make clean."""
import os
import shutil
from pathlib import Path
from urllib.parse import parse_qs, urlparse

run = Path(parse_qs(urlparse(os.environ["DATABASE_URL"]).query)["host"][0]).resolve().parent
pg = run / "pg"
if run.name != "run" or not pg.joinpath("PG_VERSION").is_file() or pg.is_symlink():
    raise SystemExit("Отказ: ожидаемый учебный кластер не найден.")
if pg.joinpath("postmaster.pid").exists():
    raise SystemExit("Остановите этот кластер перед удалением.")
shutil.rmtree(pg)
