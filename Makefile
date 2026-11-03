.PHONY: install install-dev lint format typecheck test test-cov load-test up down logs clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install

lint:
	ruff check .

format:
	black .
	ruff check --fix .

typecheck:
	mypy gateway registry eval

test:
	pytest tests/

test-cov:
	pytest tests/ --cov=gateway --cov=registry --cov=eval --cov-report=term-missing

load-test:
	locust -f tests/load_test.py --host http://localhost:8000 \
		--headless --users 50 --spawn-rate 10 --run-time 2m

up:
	docker compose -f infra/docker-compose.yml up -d

down:
	docker compose -f infra/docker-compose.yml down

logs:
	docker compose -f infra/docker-compose.yml logs -f gateway eval-worker drift-detector

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist *.egg-info
