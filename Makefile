PYTHON ?= python3

.PHONY: install install-dev lint test

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src

test:
	env PYTHONPATH=src $(PYTHON) -m pytest -q
