.PHONY: setup lint lint-fix test test-cov test-integration clean generate-docstrings

setup:
	@PDM_IGNORE_ACTIVE_VENV=1 pdm install --frozen-lockfile --dev -G test -G lint

lint:
	@pdm run flake8 src tests
	@pdm run mypy src tests
	@pdm run black --check src tests
	@pdm run pydocstyle src tests

lint-fix:
	@pdm run black src tests

# Unit tests. Tests that need Postgres, GCP or LLM credentials skip
# automatically when those are not configured.
test:
	@pdm run pytest tests -m "not integration"

test-cov:
	@pdm run pytest --cov=src --cov-report=html tests -m "not integration"

# Integration tests against live services (Vertex AI Search, Gemini,
# Salesforce, Marketo). Each skips when its credentials are absent.
test-integration:
	@pdm run pytest tests -m integration --vertex-search --llm -v

clean:
	rm -rf .venv htmlcov
	find . -type f -name '*.pyc' -delete
	find . -type d \( -name '__pycache__' -o -name '.mypy_cache' -o -name '.pytest_cache' \) -prune -exec rm -rf {} +

generate-docstrings:
	@pdm run python -c "from common_core.tools.tool_docstring_utilities import generate_docstrings_file; generate_docstrings_file('docs/tools_docstrings.md')"
