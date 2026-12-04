CONFIG ?= baseline
CONCURRENCY ?= 4
WORKERS ?= 4
STAMP := $(shell date -u +%Y%m%dT%H%M%SZ)
RUNMODE ?= $(if $(wildcard ../packages/pgdist/pgserver/pginstall/bin/pg_ctl),native,compose)
ifeq ($(RUNMODE),native)
EXEC := ops/native exec
else
EXEC := docker compose exec -T agent
endif
export CONFIG

.PHONY: up init health seed test eval load down clean release-test
init:
	python3 ops/init_env.py
up: init
ifeq ($(RUNMODE),native)
	NIMBUS_CONFIG=$(CONFIG) ops/native up
else
	docker compose up --build -d
	$(MAKE) seed
endif
health:
	$(EXEC) python ops/health.py
seed:
	$(EXEC) python -c 'from nimbus.storage import seed; seed("main")'
test:
	$(EXEC) python -m pytest -q
eval:
	$(EXEC) python -m evaluation run --config $(CONFIG) --workers $(WORKERS) --output reports/results/eval-$(CONFIG)-$(STAMP).jsonl
load:
	$(EXEC) python -m evaluation load --config $(CONFIG) --concurrency $(CONCURRENCY) --output reports/results/load-$(CONFIG)-$(CONCURRENCY)-$(STAMP).jsonl
release-test: test
	$(EXEC) python tools/validate_data.py
down:
ifeq ($(RUNMODE),native)
	ops/native down
else
	docker compose down
endif
clean:
ifeq ($(RUNMODE),native)
	ops/native down
	ops/native exec python ops/clean_native.py
else
	docker compose down --volumes
endif
