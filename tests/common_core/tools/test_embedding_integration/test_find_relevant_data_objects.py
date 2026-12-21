"""Integration tests for ``common_core.tools.find_relevant_data_objects``.

Uses the session ``embed_example_set`` fixture to pre-populate a test table
with embeddings, then exercises the cosine-search path. Skipped when
``GOOGLE_PROJECT`` isn't set (handled by ``vertex_env`` in conftest).
"""

# standard library
import asyncio

# third party
import pandas as pd
import psycopg2  # type: ignore[import-not-found]
import pytest

# local
from common_core.data_classes.base_classes import ServiceConfig, ServiceMessage
from common_core.tools.find_relevant_data_objects import find_relevant_data_objects

from .conftest import _local_postgres_creds  # type: ignore[import-not-found]


def _call_tool(query_text: str, table: str, **param_overrides) -> pd.DataFrame:
    """Run find_relevant_data_objects synchronously and return the output DataFrame."""
    msg = ServiceMessage(metadata={"global": {}})
    base_params: dict = {
        "query_text": query_text,
        "database_connection_name": "POSTGRES",
        "data_map_table": table,
        "top_k": 5,
    }
    base_params.update(param_overrides)
    config = ServiceConfig(parameters=base_params)
    result = asyncio.run(find_relevant_data_objects(msg=msg, config=config))
    return result.data["output"].dataframe


@pytest.mark.integration
def test_returns_relevant_billing_country(
    vertex_env, embed_example_set: pd.DataFrame, create_test_tables: str
):
    """Positive: a query about billing country surfaces the BillingCountry row first."""
    out = _call_tool("country in the billing address", table=create_test_tables)
    assert not out.empty
    assert out.iloc[0]["column_name"] == "BillingCountry"
    # similarity is in [-1, 1] -- correctness is asserted by docstring; we
    # only require monotonic decreasing here.
    sims = out["similarity"].tolist()
    assert sims == sorted(sims, reverse=True)


@pytest.mark.integration
def test_top_k_caps_results(
    vertex_env, embed_example_set: pd.DataFrame, create_test_tables: str
):
    """Positive: top_k=3 returns 3 results even when more are available."""
    out = _call_tool("marketing channel", table=create_test_tables, top_k=3)
    assert len(out) == 3


@pytest.mark.integration
def test_record_type_filter_table_only(
    vertex_env, embed_example_set: pd.DataFrame, create_test_tables: str
):
    """Positive: record_type_filter='table' returns only table-grain rows."""
    out = _call_tool(
        "tables that hold opportunity information",
        table=create_test_tables,
        record_type_filter="table",
        top_k=5,
    )
    assert not out.empty
    assert set(out["record_type"].unique()) == {"table"}


@pytest.mark.integration
def test_record_type_filter_column_only(
    vertex_env, embed_example_set: pd.DataFrame, create_test_tables: str
):
    """Positive: record_type_filter='column' returns only column-grain rows."""
    out = _call_tool(
        "session duration",
        table=create_test_tables,
        record_type_filter="column",
        top_k=5,
    )
    assert not out.empty
    assert set(out["record_type"].unique()) == {"column"}


@pytest.mark.integration
def test_connection_id_filter_narrows_to_one(
    vertex_env, embed_example_set: pd.DataFrame, create_test_tables: str
):
    """Positive: connection_id filter restricts to a single connection."""
    out = _call_tool(
        "customer record",
        table=create_test_tables,
        connection_id="TEST_MK",
        top_k=5,
    )
    assert not out.empty
    assert set(out["connection_id"].unique()) == {"TEST_MK"}


@pytest.mark.integration
def test_empty_table_returns_empty_not_error(
    vertex_env, postgres_secret_env, create_test_tables: str
):
    """Negative-but-valid: searching an empty table yields an empty DataFrame, not an error.

    Empty results are a valid search outcome ("no matches"); reserving errors
    for misconfiguration keeps agent-side handling simple.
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
        # Use a fresh empty table; don't truncate create_test_tables since
        # embed_example_set is session-scoped and other tests still need it.
        cur.execute("DROP TABLE IF EXISTS knowledge_store.test_data_map_empty")
        cur.execute(
            """
            CREATE TABLE knowledge_store.test_data_map_empty (
                id BIGSERIAL PRIMARY KEY,
                connection_id TEXT NOT NULL,
                record_type TEXT NOT NULL,
                schema_name TEXT NOT NULL DEFAULT '',
                table_name TEXT NOT NULL DEFAULT '',
                column_name TEXT NOT NULL DEFAULT '',
                column_data_type TEXT,
                object_summary TEXT NOT NULL DEFAULT '',
                llm_summary TEXT,
                embedding VECTOR(768)
            )
            """
        )
    try:
        out = _call_tool(
            "anything at all",
            table="knowledge_store.test_data_map_empty",
        )
        assert out.empty
    finally:
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS knowledge_store.test_data_map_empty")
        conn.close()


@pytest.mark.integration
def test_top_k_zero_raises(vertex_env, postgres_secret_env, create_test_tables: str):
    """Negative: top_k=0 fails validation up front."""
    with pytest.raises(ValueError, match="top_k must be >= 1"):
        _call_tool("anything", table=create_test_tables, top_k=0)


@pytest.mark.integration
def test_blank_query_text_raises(
    vertex_env, postgres_secret_env, create_test_tables: str
):
    """Negative: empty / whitespace query rejected before any embedding call."""
    with pytest.raises(ValueError, match="query_text"):
        _call_tool("   ", table=create_test_tables)


@pytest.mark.integration
def test_nonexistent_table_raises(vertex_env, postgres_secret_env):
    """Negative: pointing at a table that doesn't exist surfaces the DB error.

    This is a true misconfiguration (vs. an empty matching set), so an error
    is the correct outcome.
    """
    with pytest.raises(psycopg2.errors.UndefinedTable):
        _call_tool(
            "anything",
            table="knowledge_store.this_table_does_not_exist_at_all",
        )


@pytest.mark.integration
def test_invalid_data_map_table_name_raises(
    vertex_env, postgres_secret_env, create_test_tables: str
):
    """Negative: a table name with disallowed chars is rejected before SQL is built.

    Identifiers can't be parameterized in libpq, so the tool guards the
    character set upfront. This is the SQL-injection safety net.
    """
    with pytest.raises(ValueError, match="data_map_table"):
        _call_tool(
            "anything",
            table="knowledge_store.data_map; DROP TABLE x;",
        )
