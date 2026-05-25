.PHONY: setup dev test lint format setup-neo4j ingest build-index docker-up docker-down train-finsage backtest clean

# ── Setup ────────────────────────────────────────────────────────────────
setup:
	pip install -r requirements.txt
	cp -n .env.example .env 2>/dev/null || true
	mkdir -p data/faiss_index data/raw checkpoints reports logs

# ── Development ──────────────────────────────────────────────────────────
dev:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

# ── Testing ──────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term-missing

test-fast:
	pytest tests/ -v -x --timeout=30

# ── Code Quality ─────────────────────────────────────────────────────────
lint:
	ruff check src/ tests/
	black --check src/ tests/

format:
	black src/ tests/
	ruff check --fix src/ tests/

typecheck:
	mypy src/ --ignore-missing-imports

# ── Data Pipeline ────────────────────────────────────────────────────────
setup-neo4j:
	python scripts/setup_neo4j.py

ingest:
	python scripts/ingest_nifty50.py

build-index:
	python scripts/build_faiss_index.py

# ── Training ─────────────────────────────────────────────────────────────
train-finsage:
	python scripts/train_finsage.py

# ── Backtesting ──────────────────────────────────────────────────────────
backtest:
	python scripts/run_backtest.py

# ── Docker ───────────────────────────────────────────────────────────────
docker-up:
	docker compose up --build -d

docker-down:
	docker compose down -v

docker-logs:
	docker compose logs -f quantacore-api

# ── Clean ────────────────────────────────────────────────────────────────
clean:
	rm -rf __pycache__ .pytest_cache htmlcov .coverage .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
