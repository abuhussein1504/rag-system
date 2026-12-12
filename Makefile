.PHONY: check lint types test dirs qdrant up down logs

check: lint types test

lint:
	uv run ruff check .

types:
	uv run mypy src

test:
	uv run pytest -q

dirs:
	mkdir -p data eval

qdrant: dirs
	docker compose up -d qdrant

up: dirs
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api
