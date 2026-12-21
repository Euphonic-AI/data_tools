"""Config file for pytest."""

import os
from pathlib import Path

import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: marks tests as integration tests requiring external services",
    )


def pytest_addoption(parser):
    """Add options to the pytest command."""
    parser.addoption("--argo", action="store_true", help="run argo tests")
    parser.addoption("--llm", action="store_true", help="run llm tests")
    parser.addoption("--nats", action="store_true", help="run nats tests")
    parser.addoption("--salesforce", action="store_true", help="run salesforce tests")
    parser.addoption("--marketo", action="store_true", help="run marketo tests")
    parser.addoption(
        "--vertex-search",
        action="store_true",
        help="run vertex AI search integration tests",
    )


@pytest.fixture()
def temp_local_data(tmp_path_factory):
    """Create a temporary directory for local data."""
    data_dir = tmp_path_factory.mktemp("local_data")
    yield str(data_dir)


def pytest_collection_modifyitems(config, items):
    """Skip tests marked ``llm`` (real LLM API calls) when no API key is configured."""
    if os.getenv("LLM_API_KEY") or os.getenv("VERTEX_API_KEY"):
        return
    skip_llm = pytest.mark.skip(
        reason="Calls a real LLM API; set LLM_API_KEY (or VERTEX_API_KEY) to run."
    )
    for item in items:
        if item.get_closest_marker("llm"):
            item.add_marker(skip_llm)
