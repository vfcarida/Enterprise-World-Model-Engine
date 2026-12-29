# Enterprise World Model Engine (EWM Engine)
# Canonical Makefile for developer workflows, CI verification, and artifact reproduction.

.PHONY: help verify reproduce test lint format typecheck docs clean

help:
	@echo "Available make targets:"
	@echo "  verify      - Run full local CI parity check (lint, format, mypy, lockfile, tests, release truth)"
	@echo "  reproduce   - Regenerate proof-hero benchmark graphics and scientific benchmark results"
	@echo "  test        - Run unit, contract, security, and architecture test suites"
	@echo "  lint        - Run ruff linter and formatting checks"
	@echo "  format      - Auto-format codebase using ruff"
	@echo "  typecheck   - Run mypy strict type checker across full CI scope"
	@echo "  docs        - Build documentation site with strict link checking"
	@echo "  clean       - Remove build artifacts, caches, and temporary files"

verify: lint typecheck
	uv lock --check
	pytest tests/unit/ tests/contract/ tests/security/ tests/architecture/ tests/property/ -n auto -q
	python scripts/check_release_truth.py
	python scripts/check_doc_links.py
	python scripts/check_adr_links.py
	python scripts/check_action_pins.py

reproduce:
	python scripts/generate_hero_proof.py
	python scripts/reproduce.py

test:
	pytest tests/unit/ tests/contract/ tests/security/ tests/architecture/ -n auto

lint:
	ruff check src tests examples benchmarks scripts
	ruff format --check src tests examples benchmarks scripts

format:
	ruff format src tests examples benchmarks scripts
	ruff check --fix src tests examples benchmarks scripts

typecheck:
	mypy src tests examples benchmarks

docs:
	mkdocs build --strict

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache site/
