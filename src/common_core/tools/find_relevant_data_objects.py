"""Find the rows of ``knowledge_store.data_map`` most relevant to a natural-language query.

**This tool performs vector-embedding retrieval.** It embeds the query string
with ``gemini-embedding-001`` (``task_type="RETRIEVAL_QUERY"`` -- asymmetric
to the corpus's ``RETRIEVAL_DOCUMENT``), then runs a pgvector cosine-distance
ANN search over the ``embedding`` column populated by ``embed_data_map.py``.

Used by the data agent to discover which tables / columns across registered
data sources are most relevant to a user question, prior to deciding how to
query them.
"""

# standard libraries
import asyncio
import json
from logging import Logger

# third-party libraries
import pandas as pd
import psycopg2  # type: ignore[import-not-found]
from psycopg2.extras import RealDictCursor  # type: ignore[import-not-found]
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

# local libraries
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import (
    get_logger,
    secret_fetcher_base64decode,
)

# Allowed values for the record_type_filter parameter.
_RECORD_TYPE_FILTERS = ("any", "table", "column")


@define_tool(
    required_input_sources=[],
    required_parameters=["query_text", "database_connection_name"],
    optional_parameters=[
        "top_k",
        "record_type_filter",
        "connection_id",
        "embedding_model_name",
        "output_dimensionality",
        "data_map_table",
    ],
    category="retrieve",
    display_name="Find Relevant Data Objects",
    parameter_types={
        "query_text": "str",
        "top_k": "int",
        "record_type_filter": "str",
        "connection_id": "str",
        "database_connection_name": "str",
        "embedding_model_name": "str",
        "output_dimensionality": "int",
        "data_map_table": "str",
    },
    parameter_enums={
        "record_type_filter": list(_RECORD_TYPE_FILTERS),
    },
    internal=True,
)
async def find_relevant_data_objects(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("find_relevant_data_objects"),
) -> ServiceMessage:
    r"""Vector-embedding retrieval over ``knowledge_store.data_map``.

    ## Function Description
    Embeds the natural-language ``query_text`` with Gemini
    (``task_type="RETRIEVAL_QUERY"``), then performs a cosine-distance nearest-
    neighbour search over the pre-populated ``embedding`` column in the
    Postgres table ``knowledge_store.data_map``. Returns the top-K rows with their
    similarity score, ordered nearest-first.

    The corpus is populated by:
      * ``scripts/data/build_data_map.py`` -- catalog enumeration
      * ``scripts/data/generate_data_map_summaries.py`` -- LLM summaries
      * ``scripts/data/embed_data_map.py`` -- per-row embeddings
      * ``scripts/data/copy_data_map_to_postgres.py`` -- mirror to Postgres

    ### Required Parameters:
    - **query_text**: The natural-language query to search for. Embedded once
      with the same model that built the corpus.
    - **database_connection_name**: Name of the secret holding Postgres
      credentials (e.g. ``"POSTGRES"``).
      Required because the same retrieval tool may be invoked against
      different Postgres targets depending on which corpus the agent wants
      to search.

    ### Optional Parameters:
    - **top_k**: Number of matches to return. Default ``10``. Must be ``>= 1``.
    - **record_type_filter**: Pre-filter the corpus before retrieval. One of:
        * ``"any"`` (default) -- search every row regardless of grain
        * ``"table"`` -- only ``record_type='table'`` rows (no column-level hits)
        * ``"column"`` -- only ``record_type='column'`` rows
      Extend by adding new values to the ``_RECORD_TYPE_FILTERS`` allow-list.
    - **connection_id**: Restrict the search to a single ``connection_id``
      value in ``data_map`` (e.g. ``"SALESFORCE"``). ``data_map`` carries
      indexed rows from every indexed data source
      (Salesforce, Marketo, HubSpot, etc.), so an agent asking "which
      Salesforce columns mention churn" wants ``connection_id="SALESFORCE"``,
      whereas "which columns anywhere mention churn" wants the default
      (search all). Distinct from ``database_connection_name`` above, which
      selects the Postgres host the search runs against, not the row filter.
    - **embedding_model_name**: Embedding model id for the query. Must match
      the model used to populate ``embedding``. Default
      ``"gemini-embedding-001"``.
    - **output_dimensionality**: Matryoshka truncation. Must match the
      VECTOR(N) column dim and the corpus build. Default ``768``.
    - **data_map_table**: Fully-qualified table to search. Default
      ``"knowledge_store.data_map"``. Mostly useful for tests; production
      callers should leave the default. The table must have the same column
      shape as ``knowledge_store.data_map`` (id, connection_id, record_type,
      schema_name, table_name, column_name, column_data_type, object_summary,
      llm_summary, embedding).

    ### Returns:
        ServiceMessage with a DataFrame in ``output`` containing one row per
        match, ordered by similarity descending. Columns:

        - ``id``, ``connection_id``, ``record_type``, ``schema_name``,
          ``table_name``, ``column_name``, ``column_data_type``
        - ``object_summary``, ``llm_summary``
        - ``distance`` (float, pgvector cosine distance from the ``<=>``
          operator; range ``[0, 2]`` where ``0`` = identical, ``1`` =
          orthogonal, ``2`` = anti-parallel)
        - ``similarity`` (float, ``1 - distance``; range ``[-1, 1]`` where
          ``1`` = identical, ``0`` = orthogonal, ``-1`` = anti-parallel --
          standard cosine similarity)

    ## Node Usage Example:
    ```json
    {
        "input_sources": {},
        "parameters": {
            "query_text": "customer churn signals",
            "top_k": 20,
            "record_type_filter": "column",
            "connection_id": "SALESFORCE"
        }
    }
    ```
    """
    query_text: str = config.parameters["query_text"]
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("query_text must be a non-empty string.")
    db_connection_name: str = config.parameters["database_connection_name"]
    if not isinstance(db_connection_name, str) or not db_connection_name.strip():
        raise ValueError("database_connection_name must be a non-empty string.")
    top_k: int = int(config.parameters.get("top_k", 10))
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    record_type_filter: str = config.parameters.get("record_type_filter", "any")
    if record_type_filter not in _RECORD_TYPE_FILTERS:
        raise ValueError(
            f"record_type_filter={record_type_filter!r} not in {_RECORD_TYPE_FILTERS}."
        )
    connection_id_filter: str | None = config.parameters.get("connection_id")
    model_name: str = config.parameters.get(
        "embedding_model_name", "gemini-embedding-001"
    )
    output_dim: int = int(config.parameters.get("output_dimensionality", 768))
    data_map_table: str = config.parameters.get(
        "data_map_table", "knowledge_store.data_map"
    )
    # Defence against SQL injection via the override -- schema/table names
    # are quoted by name elsewhere (psycopg2 doesn't parameterize identifiers)
    # so we restrict to a conservative character set.
    if not all(c.isalnum() or c in "_." for c in data_map_table):
        raise ValueError(
            f"data_map_table={data_map_table!r} must contain only alphanumerics, "
            "underscores, and dots."
        )

    # --- Embed the query once via the same provider as the corpus. ---
    # We call calculate_embeddings rather than provider.embed_async directly so
    # the auth/retry/rate-limit logic stays in exactly one place.
    from common_core.tools.calculate_embeddings import calculate_embeddings

    query_df = pd.DataFrame({"query": [query_text]})
    query_msg = ServiceMessage(
        data={"input": ServiceData(uri="query", dataframe=query_df)},
        metadata={"global": {}},
    )
    query_cfg = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_text_column_name": "query",
            "dataframe_embedding_column_name": "embedding",
            "embedding_model_name": model_name,
            "output_dimensionality": output_dim,
            "task_type": "RETRIEVAL_QUERY",
            "batch_size": 1,
            "max_concurrent_requests": 1,
        },
    )
    embed_result = await calculate_embeddings(msg=query_msg, config=query_cfg)
    query_vec = embed_result.data["output"].dataframe["embedding"].iloc[0]
    if query_vec is None:
        raise RuntimeError("Failed to embed query_text (got None).")

    # --- pgvector cosine search. ---
    creds = json.loads(secret_fetcher_base64decode(db_connection_name))
    rows = await asyncio.to_thread(
        _pg_cosine_search,
        creds=creds,
        query_vec=list(query_vec),
        top_k=top_k,
        record_type_filter=record_type_filter,
        connection_id_filter=connection_id_filter,
        data_map_table=data_map_table,
        logger=logger,
    )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["similarity"] = 1.0 - df["distance"]

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="search_results", dataframe=df)},
    )


@retry(
    # Retry only transient operational failures (network drops, server
    # restarts during failover). ``psycopg2.OperationalError`` covers
    # connection-time problems and dropped connections mid-query.
    # ``ProgrammingError`` (bad SQL, missing column, etc.) is permanent
    # and intentionally NOT retried -- consuming the retry budget on a
    # broken query would just delay the inevitable error.
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    retry=retry_if_exception_type(psycopg2.OperationalError),
    reraise=True,
)
def _pg_cosine_search(
    creds: dict,
    query_vec: list[float],
    top_k: int,
    record_type_filter: str,
    connection_id_filter: str | None,
    data_map_table: str,
    logger: Logger,
) -> list[dict]:
    """Open a short-lived psycopg2 connection and run the cosine-ANN query."""
    where_clauses: list[str] = ["embedding IS NOT NULL"]
    params: list = []
    if record_type_filter == "table":
        where_clauses.append("record_type = 'table'")
    elif record_type_filter == "column":
        where_clauses.append("record_type = 'column'")
    if connection_id_filter:
        where_clauses.append("connection_id = %s")
        params.append(connection_id_filter)
    where_sql = " AND ".join(where_clauses)
    # pgvector cast: %s formats a list as "[1.0,2.0,...]" -> ::vector parses.
    vec_literal = "[" + ",".join(f"{v:.8f}" for v in query_vec) + "]"
    sql = f"""
        SELECT
            id, connection_id, record_type, schema_name, table_name,
            column_name, column_data_type, object_summary, llm_summary,
            embedding <=> %s::vector AS distance
        FROM {data_map_table}
        WHERE {where_sql}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    full_params = [vec_literal] + params + [vec_literal, top_k]

    conn = psycopg2.connect(
        host=creds.get("host", "localhost"),
        port=int(creds.get("port", 5432)),
        user=creds["user"],
        password=creds["password"],
        dbname=creds["database"],
    )
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, full_params)
            results = [dict(r) for r in cur.fetchall()]
            logger.info(
                f"find_relevant_data_objects: returned {len(results)} rows "
                f"(record_type_filter={record_type_filter}, "
                f"connection_id={connection_id_filter})"
            )
            return results
    finally:
        conn.close()
