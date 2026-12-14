.PHONY: lock test build up down

lock:
	uv lock

test:
	uv run pytest

build:
	docker compose build

up:
	docker compose up --build

down:
	docker compose down
