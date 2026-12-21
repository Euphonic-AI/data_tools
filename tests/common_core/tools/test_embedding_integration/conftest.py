"""Session-scoped fixtures shared by the embedding-tool integration tests.

Two integration test modules consume these fixtures:

* ``test_calculate_embeddings_integration.py``    -- exercises the embedding
  call path (Vertex AI auth, batching, error handling).
* ``test_find_relevant_data_objects_integration.py`` -- exercises the
  pgvector cosine search against a populated test table.

Naming convention: the fixtures live in this dedicated module rather than the
tools-wide ``conftest.py`` so they're imported explicitly via ``pytest_plugins``
in each integration module, keeping the session-scoped Vertex call out of the
default unit-test run.
"""

# standard library
import base64
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Iterator

# third party
import pandas as pd
import psycopg2  # type: ignore[import-not-found]
import pytest

# local
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)

TEST_SCHEMA = "knowledge_store"
TEST_TABLE = "test_data_map"
TEST_FULLY_QUALIFIED = f"{TEST_SCHEMA}.{TEST_TABLE}"

# 10 phrases spanning a few topical clusters so retrieval tests have
# something to retrieve. Mirrors the data_map row shape: each "example" is a
# (record_type, table_name, column_name, llm_summary) tuple that the embedder
# turns into a single passage.
_EXAMPLES: list[dict] = [
    # CRM / sales (cluster 1)
    {
        "connection_id": "TEST_SF",
        "record_type": "column",
        "schema_name": "Salesforce",
        "table_name": "Account",
        "column_name": "BillingCountry",
        "column_data_type": "VARCHAR",
        "llm_summary": "Country portion of the account's billing address.",
    },
    {
        "connection_id": "TEST_SF",
        "record_type": "column",
        "schema_name": "Salesforce",
        "table_name": "Account",
        "column_name": "AnnualRevenue",
        "column_data_type": "DECIMAL",
        "llm_summary": "Yearly revenue figure for the customer account.",
    },
    {
        "connection_id": "TEST_SF",
        "record_type": "column",
        "schema_name": "Salesforce",
        "table_name": "Opportunity",
        "column_name": "CloseDate",
        "column_data_type": "DATE",
        "llm_summary": "Date the sales opportunity was won, lost, or otherwise closed.",
    },
    # Marketing (cluster 2)
    {
        "connection_id": "TEST_MK",
        "record_type": "column",
        "schema_name": "Marketo",
        "table_name": "Lead",
        "column_name": "EmailOptOut",
        "column_data_type": "BOOLEAN",
        "llm_summary": "Whether the lead has opted out of receiving marketing email.",
    },
    {
        "connection_id": "TEST_MK",
        "record_type": "column",
        "schema_name": "Marketo",
        "table_name": "Campaign",
        "column_name": "Channel",
        "column_data_type": "VARCHAR",
        "llm_summary": "Marketing channel that the campaign was delivered through.",
    },
    # Product / engagement (cluster 3)
    {
        "connection_id": "TEST_PROD",
        "record_type": "column",
        "schema_name": "Product",
        "table_name": "Session",
        "column_name": "DurationSeconds",
        "column_data_type": "INTEGER",
        "llm_summary": "Length in seconds of a single user session in the product.",
    },
    {
        "connection_id": "TEST_PROD",
        "record_type": "column",
        "schema_name": "Product",
        "table_name": "FeatureUsage",
        "column_name": "EventName",
        "column_data_type": "VARCHAR",
        "llm_summary": "Name of the product feature event that fired.",
    },
    # Tables (mixed)
    {
        "connection_id": "TEST_SF",
        "record_type": "table",
        "schema_name": "Salesforce",
        "table_name": "Account",
        "column_name": "",
        "column_data_type": None,
        "llm_summary": "Salesforce account records representing customer organizations.",
    },
    {
        "connection_id": "TEST_SF",
        "record_type": "table",
        "schema_name": "Salesforce",
        "table_name": "Opportunity",
        "column_name": "",
        "column_data_type": None,
        "llm_summary": "Salesforce sales opportunities tracking pipeline deals.",
    },
    {
        "connection_id": "TEST_MK",
        "record_type": "table",
        "schema_name": "Marketo",
        "table_name": "Lead",
        "column_name": "",
        "column_data_type": None,
        "llm_summary": "Marketo lead records capturing prospect contact + engagement data.",
    },
]


def _build_passage(row: dict) -> str:
    """Build the embedding passage for a row, mirroring embed_data_map.py."""
    conn = row["connection_id"]
    schema = row["schema_name"]
    table = row["table_name"]
    column = row["column_name"]
    if row["record_type"] == "column":
        type_tag = (
            f" ({row['column_data_type']})" if row.get("column_data_type") else ""
        )
        identity = f"{conn}.{schema}.{table}.{column}{type_tag}"
    else:
        identity = f"{conn}.{schema}.{table}"
    return f"{identity}: {row['llm_summary']}"


def _local_postgres_creds() -> dict:
    """Construct local-postgres creds from POSTGRES_* env vars with defaults."""
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", "postgres"),
        "database": os.getenv("POSTGRES_DB", "default"),
    }


@pytest.fixture(autouse=True)
def _override_parent_llm_use_vertex_autouse(monkeypatch, vertex_env):
    """Re-enable Vertex mode for each test in this package.

    The parent ``tests/common_core/tools/conftest.py`` has a function-scoped
    autouse fixture ``default_llm_to_api_key_mode`` that forces
    ``LLM_USE_VERTEX=false`` for every tool test (so the unit tests' mocks
    apply). That overrides the session-scoped ``vertex_env`` setting *during
    test bodies*, which would silently route per-test embed calls through
    the public Gemini API while ``embed_example_set`` (session-scoped) used
    Vertex Express. Undo the parent override here so every test in this
    package consistently uses the Vertex Express path that ``vertex_env``
    set up.
    """
    monkeypatch.setenv("LLM_USE_VERTEX", "true")


@pytest.fixture(scope="session")
def vertex_env() -> Iterator[None]:
    """Configure the embedding tool's auth for this session via Vertex Express mode.

    When ``LLM_USE_VERTEX=true`` (the production default) AND
    ``VERTEX_API_KEY`` is set, ``calculate_embeddings`` constructs a
    ``GeminiProvider`` in Vertex Express mode -- API-key auth against the
    Vertex AI endpoint, not the public ``generativelanguage.googleapis.com``
    endpoint (which the org's Vertex-scoped key correctly rejects). The
    org provides ``VERTEX_API_KEY`` as a GH secret for CI; local devs can
    also set it to run these tests without ADC.

    The unit-test autouse fixture ``default_llm_to_api_key_mode`` sets
    ``LLM_USE_VERTEX=false`` for tool tests; we override that here.

    Skip cleanly when ``VERTEX_API_KEY`` isn't set -- common case in local
    dev or any CI env that doesn't have the secret wired up.
    """
    vertex_key = os.getenv("VERTEX_API_KEY")
    if not vertex_key:
        pytest.skip(
            "VERTEX_API_KEY not set; embedding integration tests require it. "
            "Set VERTEX_API_KEY in your env (CI provides it via secrets)."
        )
    old = {k: os.environ.get(k) for k in ("LLM_USE_VERTEX", "SECRET_SOURCE")}
    os.environ["LLM_USE_VERTEX"] = "true"
    # secret_fetcher needs to read POSTGRES from env for the find tool.
    os.environ["SECRET_SOURCE"] = "local"
    yield
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


@pytest.fixture(scope="session")
def postgres_secret_env(vertex_env) -> Iterator[None]:
    """Session-scoped POSTGRES secret env var (base64 JSON), for the find tool."""
    creds = _local_postgres_creds()
    creds_json = json.dumps(creds)
    encoded = base64.b64encode(creds_json.encode("utf-8")).decode("utf-8")
    old = os.environ.get("POSTGRES")
    os.environ["POSTGRES"] = encoded
    yield
    if old is None:
        os.environ.pop("POSTGRES", None)
    else:
        os.environ["POSTGRES"] = old


@pytest.fixture(scope="session")
def create_test_tables(postgres_secret_env) -> Iterator[str]:
    """Create the test_data_map table with the same shape as production.

    Drops + recreates at session start so prior runs don't pollute results.
    Returns the fully-qualified table name.
    """
    creds = _local_postgres_creds()
    conn = psycopg2.connect(
        host=creds["host"],
        port=creds["port"],
        user=creds["user"],
        password=creds["password"],
        dbname=creds["database"],
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TEST_FULLY_QUALIFIED}")
        cur.execute(
            f"""
            CREATE TABLE {TEST_FULLY_QUALIFIED} (
                id              BIGSERIAL PRIMARY KEY,
                connection_id   TEXT NOT NULL,
                record_type     TEXT NOT NULL,
                schema_name     TEXT NOT NULL DEFAULT '',
                table_name      TEXT NOT NULL DEFAULT '',
                column_name     TEXT NOT NULL DEFAULT '',
                column_data_type TEXT,
                object_summary  TEXT NOT NULL DEFAULT '',
                llm_summary     TEXT,
                embedding       VECTOR(768)
            )
            """
        )
    conn.close()
    yield TEST_FULLY_QUALIFIED
    # Session teardown: drop the test table so a fresh next run is clean.
    conn = psycopg2.connect(
        host=creds["host"],
        port=creds["port"],
        user=creds["user"],
        password=creds["password"],
        dbname=creds["database"],
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TEST_FULLY_QUALIFIED}")
    conn.close()


@pytest.fixture(scope="session")
def example_set() -> pd.DataFrame:
    """Return the 10 example data_map-shaped rows as a DataFrame.

    Each row has a ``passage`` column ready for the embedder, and the
    metadata fields (connection_id, record_type, schema/table/column) that
    will be written alongside the embedding into the test table.
    """
    rows = []
    for ex in _EXAMPLES:
        rows.append({**ex, "passage": _build_passage(ex)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def embed_example_set(
    create_test_tables: str, example_set: pd.DataFrame
) -> pd.DataFrame:
    """Embed every example_set row via calculate_embeddings, persist in Postgres.

    Returns the DataFrame post-embedding (with an ``embedding`` column of
    768-dim lists). Persists each row into the test table so the find tool
    has something to search against.
    """
    import asyncio

    from common_core.tools.calculate_embeddings import calculate_embeddings

    df = example_set.copy()
    msg = ServiceMessage(
        data={"input": ServiceData(uri="example_set", dataframe=df)},
        metadata={"global": {}},
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_text_column_name": "passage",
            "dataframe_embedding_column_name": "embedding",
            "embedding_model_name": "gemini-embedding-001",
            "output_dimensionality": 768,
            "task_type": "RETRIEVAL_DOCUMENT",
            "batch_size": 10,
        },
    )
    result = asyncio.run(calculate_embeddings(msg=msg, config=config))
    embedded = result.data["output"].dataframe

    # Persist to the test table.
    creds = _local_postgres_creds()
    conn = psycopg2.connect(
        host=creds["host"],
        port=creds["port"],
        user=creds["user"],
        password=creds["password"],
        dbname=creds["database"],
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        for _, r in embedded.iterrows():
            vec = r["embedding"]
            vec_literal = "[" + ",".join(f"{v:.8f}" for v in vec) + "]"
            cur.execute(
                f"""
                INSERT INTO {create_test_tables} (
                    connection_id, record_type, schema_name, table_name,
                    column_name, column_data_type, object_summary,
                    llm_summary, embedding
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
                """,
                (
                    r["connection_id"],
                    r["record_type"],
                    r["schema_name"],
                    r["table_name"],
                    r["column_name"],
                    r["column_data_type"],
                    r["llm_summary"],
                    r["llm_summary"],
                    vec_literal,
                ),
            )
    conn.close()
    return embedded
