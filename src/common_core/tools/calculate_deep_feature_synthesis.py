"""Deep feature synthesis: engineer a feature dataset for a target column.

Point the tool at a target ``schema.table.column``; it auto-detects the grain (the
target table's primary key), derives table relationships from declared foreign-key
constraints, and aggregates every FK-reachable table down to the grain — returning a
single modeling-ready dataset (grain PK + target label + engineered features).

All joins and aggregations are compiled to SQL and executed in-database; only the
final grain-width matrix is returned. This tool is purely descriptive — no ranking,
screening, verdicts, or causal output (those live downstream).
"""

# Standard Libraries
import asyncio
import decimal
import json
import re
from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import reduce
from logging import Logger
from typing import Any, Callable, Mapping, Sequence

# Third-party Libraries
import pandas as pd
import pyodbc
from sqlalchemy import (
    CTE,
    ClauseElement,
    ColumnElement,
    Date,
    FromClause,
    Select,
    Text,
    and_,
    cast,
    column,
    func,
    literal_column,
    or_,
    select,
    table,
)
from sqlalchemy.sql.expression import TableClause
from sqlalchemy.dialects import postgresql

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.data_classes.deep_feature_synthesis_classes import (
    Catalog,
    Column,
    ForeignKey,
    Grain,
    Relationship,
)
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import get_logger, secret_fetcher_base64decode
from common_core.tools.database_integrations import database_connection_manager

# Default FK hops out from the grain table to traverse (bounds matrix width, not row count).
DEFAULT_MAX_AGGREGATION_DEPTH: int = 2

# Default aggregation primitives applied to many:1 relations, selected per column dtype.
DEFAULT_AGGREGATION_PRIMITIVES: list[str] = [
    "count",
    "sum",
    "mean",
    "min",
    "max",
    "nunique",
    "recency",
]

# No target expression by default: the target column is read verbatim from the grain table.
DEFAULT_TARGET_EXPRESSION: str | None = None

# No row cap by default: build features for every grain entity in the filtered scope.
DEFAULT_GRAIN_RECORD_LIMIT_INT: int | None = None

# No query timeout by default: leave the driver default (wait indefinitely), matching
# retrieve_database_data's database_query_timeout_s behaviour.
DEFAULT_DATABASE_QUERY_TIMEOUT_S: int | None = None

# Cap on how many columns per source table become features. Bounds matrix width so wide
# tables (e.g. Salesforce objects with hundreds of columns) don't blow past Postgres's
# 1664-column SELECT limit, and spreads the budget across related tables.
DEFAULT_MAX_COLUMNS_PER_TABLE: int = 50

# Hard ceiling on total engineered feature columns, a backstop that keeps the final SELECT
# and every aggregation CTE under Postgres's 1664 target-list limit regardless of settings.
_MAX_TOTAL_FEATURES: int = 1500

# Column intelligence: by default, skip univariate columns (a single distinct value — zero
# variance, no signal). Detected cheaply from planner statistics (pg_stats), not table scans.
DEFAULT_DROP_UNIVARIATE: bool = True

# ...and by default skip high-cardinality *text* columns (IDs, UUIDs, free text): little
# signal and they explode downstream one-hot encoding. Numeric/temporal columns are exempt.
DEFAULT_DROP_HIGH_CARDINALITY: bool = True

# Distinct-value threshold above which a text column is considered high-cardinality (mirrors
# calculate_feature_importance_agent's MAX_CATEGORICAL_CARDINALITY).
DEFAULT_MAX_TEXT_CARDINALITY: int = 250

# Connection ``type`` values this tool supports. It relies on information_schema
# foreign-key introspection and Postgres SQL, so only PostgreSQL backends are valid.
POSTGRES_CONNECTION_TYPES: frozenset[str] = frozenset({"postgres"})


# ``information_schema`` views, declared as lightweight SQLAlchemy table clauses so the
# introspection queries are built with the Core expression language and compiled to a
# Postgres string — no raw SQL text (consistent with calculate_sql_tools' pattern).
_IS_COLUMNS: TableClause = table(
    "columns",
    column("table_schema"),
    column("table_name"),
    column("column_name"),
    column("data_type"),
    column("is_nullable"),
    column("ordinal_position"),
    schema="information_schema",
)
_IS_TABLE_CONSTRAINTS: TableClause = table(
    "table_constraints",
    column("constraint_name"),
    column("constraint_schema"),
    column("constraint_type"),
    column("table_schema"),
    column("table_name"),
    schema="information_schema",
)
_IS_KEY_COLUMN_USAGE: TableClause = table(
    "key_column_usage",
    column("constraint_name"),
    column("constraint_schema"),
    column("column_name"),
    column("ordinal_position"),
    column("position_in_unique_constraint"),
    column("table_schema"),
    column("table_name"),
    schema="information_schema",
)
_IS_REFERENTIAL_CONSTRAINTS: TableClause = table(
    "referential_constraints",
    column("constraint_name"),
    column("constraint_schema"),
    column("unique_constraint_name"),
    column("unique_constraint_schema"),
    schema="information_schema",
)
_IS_SCHEMATA: TableClause = table(
    "schemata",
    column("schema_name"),
    schema="information_schema",
)
# Planner column statistics — used by the column-intelligence pruners (cheap; no table scan).
_PG_STATS: TableClause = table(
    "pg_stats",
    column("schemaname"),
    column("tablename"),
    column("attname"),
    column("n_distinct"),
    column("null_frac"),
    schema="pg_catalog",
)
# Row-count estimate (reltuples) — needed to interpret pg_stats.n_distinct, which Postgres
# stores as a negative fraction of rows for tables where distinct-count scales with size.
_PG_CLASS: TableClause = table(
    "pg_class",
    column("relname"),
    column("relnamespace"),
    column("reltuples"),
    schema="pg_catalog",
)
_PG_NAMESPACE: TableClause = table(
    "pg_namespace",
    column("oid"),
    column("nspname"),
    schema="pg_catalog",
)


# Postgres dialect for compilation (this tool is PostgreSQL-only; broaden if others are ever
# supported). paramstyle="qmark" matches the pyodbc execution path and — crucially — stops
# the default pyformat style from escaping ``%`` to ``%%`` in literal strings (e.g. LIKE
# patterns), which pyodbc would pass through verbatim and break the match.
_PG_DIALECT = postgresql.dialect(paramstyle="qmark")


def _compile_postgres(query: ClauseElement) -> str:
    """Compile a SQLAlchemy Core query to a PostgreSQL string (literals inlined)."""
    return str(
        query.compile(dialect=_PG_DIALECT, compile_kwargs={"literal_binds": True})
    )


def _read_sql(sql: str, conn: Any) -> pd.DataFrame:
    """Run a SQL string via pandas over the pyodbc connection, decimal-safe.

    Mirrors ``retrieve_database_data``: a localcontext with the InvalidOperation trap
    disabled turns malformed decimals from the ODBC driver into NaN instead of raising, so
    odd numeric values (e.g. from an ODBC driver) don't crash synthesis.
    """
    with decimal.localcontext() as ctx:
        ctx.traps[decimal.InvalidOperation] = False
        return pd.read_sql(sql, conn)


def _assemble_foreign_keys(fk_df: pd.DataFrame) -> list[ForeignKey]:
    """Group per-column FK rows into composite-aware edges, preserving column order."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for row in fk_df.itertuples(index=False):
        key: tuple[str, str] = (row.constraint_schema, row.constraint_name)
        edge: dict[str, Any] = grouped.setdefault(
            key,
            {
                "from_schema": row.from_schema,
                "from_table": row.from_table,
                "to_schema": row.to_schema,
                "to_table": row.to_table,
                "from_columns": [],
                "to_columns": [],
            },
        )
        edge["from_columns"].append(row.from_column)
        edge["to_columns"].append(row.to_column)

    return [
        ForeignKey(
            constraint_schema=schema,
            constraint_name=name,
            from_schema=edge["from_schema"],
            from_table=edge["from_table"],
            from_columns=tuple(edge["from_columns"]),
            to_schema=edge["to_schema"],
            to_table=edge["to_table"],
            to_columns=tuple(edge["to_columns"]),
        )
        for (schema, name), edge in grouped.items()
    ]


def _load_catalog(
    conn: Any,
    schemas: Sequence[str],
    logger: Logger = get_logger("_load_catalog"),
) -> Catalog:
    """Load column, primary-key, and foreign-key metadata for ``schemas`` in one pass.

    Reads ``information_schema`` on the supplied (already-open) connection and returns a
    Catalog snapshot used downstream for grain detection, relationship derivation, and
    dtype-based primitive selection. Composite keys preserve column order. Loads the
    schemas faithfully (no system-table filtering — that is the caller's concern).

    Intended to run inside the tool's ``asyncio.to_thread`` block (blocking I/O).

    Args:
        conn: An open DB-API connection (pyodbc) to the PostgreSQL host.
        schemas: Schemas to introspect (e.g. ``["salesforce", "eloqua"]``).
        logger: Logger for debug output.

    Returns:
        Catalog with ``columns`` and ``primary_keys`` keyed by ``(schema, table)``, and
        ``foreign_keys`` for every declared FK whose referencing table is in scope.

    Raises:
        ValueError: if ``schemas`` is empty.
    """
    schema_list: list[str] = list(schemas)
    if not schema_list:
        raise ValueError("_load_catalog requires at least one schema.")

    columns_query: Select = (
        select(
            _IS_COLUMNS.c.table_schema,
            _IS_COLUMNS.c.table_name,
            _IS_COLUMNS.c.column_name,
            _IS_COLUMNS.c.data_type,
            _IS_COLUMNS.c.is_nullable,
        )
        .where(_IS_COLUMNS.c.table_schema.in_(schema_list))
        .order_by(
            _IS_COLUMNS.c.table_schema,
            _IS_COLUMNS.c.table_name,
            _IS_COLUMNS.c.ordinal_position,
        )
    )

    tc, kcu = _IS_TABLE_CONSTRAINTS, _IS_KEY_COLUMN_USAGE
    primary_keys_query: Select = (
        select(tc.c.table_schema, tc.c.table_name, kcu.c.column_name)
        .select_from(
            tc.join(
                kcu,
                and_(
                    kcu.c.constraint_name == tc.c.constraint_name,
                    kcu.c.constraint_schema == tc.c.constraint_schema,
                ),
            )
        )
        .where(
            and_(
                tc.c.constraint_type == "PRIMARY KEY",
                tc.c.table_schema.in_(schema_list),
            )
        )
        .order_by(tc.c.table_schema, tc.c.table_name, kcu.c.ordinal_position)
    )

    # The referencing side (kcu) is aligned to the referenced side (ccu, a second
    # key_column_usage) via position_in_unique_constraint so composite keys pair up.
    rc = _IS_REFERENTIAL_CONSTRAINTS
    ccu: FromClause = kcu.alias("ccu")
    foreign_keys_query: Select = (
        select(
            kcu.c.constraint_schema,
            rc.c.constraint_name,
            kcu.c.table_schema.label("from_schema"),
            kcu.c.table_name.label("from_table"),
            kcu.c.column_name.label("from_column"),
            ccu.c.table_schema.label("to_schema"),
            ccu.c.table_name.label("to_table"),
            ccu.c.column_name.label("to_column"),
        )
        .select_from(
            rc.join(
                kcu,
                and_(
                    kcu.c.constraint_name == rc.c.constraint_name,
                    kcu.c.constraint_schema == rc.c.constraint_schema,
                ),
            ).join(
                ccu,
                and_(
                    ccu.c.constraint_name == rc.c.unique_constraint_name,
                    ccu.c.constraint_schema == rc.c.unique_constraint_schema,
                    ccu.c.ordinal_position == kcu.c.position_in_unique_constraint,
                ),
            )
        )
        .where(kcu.c.table_schema.in_(schema_list))
        .order_by(kcu.c.constraint_schema, rc.c.constraint_name, kcu.c.ordinal_position)
    )

    columns_df: pd.DataFrame = _read_sql(_compile_postgres(columns_query), conn)
    pk_df: pd.DataFrame = _read_sql(_compile_postgres(primary_keys_query), conn)
    fk_df: pd.DataFrame = _read_sql(_compile_postgres(foreign_keys_query), conn)

    columns: dict[tuple[str, str], list[Column]] = {}
    for row in columns_df.itertuples(index=False):
        columns.setdefault((row.table_schema, row.table_name), []).append(
            Column(
                name=row.column_name,
                data_type=row.data_type,
                is_nullable=str(row.is_nullable).upper() == "YES",
            )
        )

    primary_keys: dict[tuple[str, str], list[str]] = {}
    for row in pk_df.itertuples(index=False):
        primary_keys.setdefault((row.table_schema, row.table_name), []).append(
            row.column_name
        )

    foreign_keys: list[ForeignKey] = _assemble_foreign_keys(fk_df)

    logger.debug(
        "Loaded catalog for %s: %d tables, %d primary keys, %d FK edges.",
        schema_list,
        len(columns),
        len(primary_keys),
        len(foreign_keys),
    )
    return Catalog(
        columns=columns, primary_keys=primary_keys, foreign_keys=foreign_keys
    )


_UNSAFE_TARGET_EXPRESSION: re.Pattern[str] = re.compile(
    # statement terminators / comments; DML-DDL keywords; dangerous server-side functions
    # (filesystem, sleep/DoS, large-object, dblink, catalog readers, subquery); and
    # aggregate/window constructs (invalid in the ungrouped grain SELECT — reject per the
    # documented single-scalar-expression contract).
    r";|--|/\*"
    r"|\b(?:select|insert|update|delete|drop|alter|create|truncate|grant|revoke|copy)\b"
    r"|\b(?:pg_sleep|pg_read_file|pg_read_binary_file|pg_ls_dir|pg_stat_file"
    r"|lo_import|lo_export|dblink|current_setting|set_config|pg_catalog|convert_from)\b"
    r"|\bpg_[a-z_]*\s*\("
    r"|\bover\s*\("  # window clause
    r"|\b(?:avg|sum|count|min|max|stddev|stddev_pop|stddev_samp|variance|var_pop|var_samp"
    r"|array_agg|string_agg|json_agg|jsonb_agg|bool_and|bool_or|every|bit_and|bit_or"
    r"|percentile_cont|percentile_disc|rank|dense_rank|row_number|ntile|lag|lead"
    r"|first_value|last_value|nth_value)\s*\(",  # aggregate / window functions
    re.IGNORECASE,
)


def _parse_target(target: str) -> tuple[str, str, str]:
    """Split and validate ``target`` into (schema, table, column). Raises on malformed."""
    parts: list[str] = [p.strip() for p in target.split(".")]
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"target must be 'schema.table.column'; got {target!r}.")
    # Return the stripped parts so incidental whitespace ("schema .table.col") doesn't leak
    # into catalog lookups as a confusing not-found error.
    return parts[0], parts[1], parts[2]


def _none_to_empty_list(value: Any) -> Any:
    """Coalesce a missing (``None``) list parameter to ``[]``.

    Only ``None`` is coalesced — other falsey/invalid values (``""``, ``0``, a dict) pass
    through unchanged so the downstream validators can reject them explicitly rather than
    have ``or []`` silently treat them as "empty".
    """
    return [] if value is None else value


def _validate_target_expression(expression: str) -> None:
    """Reject unsafe ``target_expression`` — the tool's only raw-SQL surface.

    Permits a single scalar expression over the grain-table alias ``t``; rejects statement
    terminators, SQL comments, subqueries, DML/DDL keywords, and aggregate/window functions
    (the grain SELECT is ungrouped, so those are invalid anyway).

    String-literal contents are blanked out before scanning so a blocked word that appears
    inside a quoted value (e.g. ``t.status = 'select'``) — which is data, not executable
    SQL — doesn't trigger a false positive. Terminators/keywords *outside* quotes still fail.
    """
    scrubbed = re.sub(r"'(?:[^']|'')*'", "''", expression)
    if _UNSAFE_TARGET_EXPRESSION.search(scrubbed):
        raise ValueError(
            "target_expression must be a single scalar expression over the grain table; "
            "statement terminators, comments, subqueries, and DML/DDL keywords are not "
            f"allowed: {expression!r}."
        )


def _detect_grain(catalog: Catalog, target: str) -> Grain:
    """Parse ``target`` ("schema.table.column") and resolve its grain from the catalog.

    The grain is the target table's primary key (single- or multi-column). The column
    part is the target label; its existence is not checked here, since it may be supplied
    by ``target_expression`` rather than being a stored column.

    Args:
        catalog: Catalog snapshot from :func:`_load_catalog`.
        target: "schema.table.column" naming the grain table and the label column.

    Returns:
        Grain with the target table, its ordered primary-key columns, and the label column.

    Raises:
        ValueError: if ``target`` is not "schema.table.column", if the table is absent
            from the catalog, or if it has no detectable primary key.
    """
    schema, table_name, target_column = _parse_target(target)

    key: tuple[str, str] = (schema, table_name)
    if key not in catalog.columns:
        raise ValueError(
            f"Target table {schema}.{table_name} was not found in the catalog."
        )
    primary_key_columns: list[str] | None = catalog.primary_keys.get(key)
    if not primary_key_columns:
        raise ValueError(
            f"Target table {schema}.{table_name} has no detectable primary key; "
            "a single- or multi-column PK is required to define the grain."
        )

    return Grain(
        schema=schema,
        table=table_name,
        primary_key_columns=tuple(primary_key_columns),
        target_column=target_column,
    )


# --- pure catalog accessors / predicates (no captured state) --------------- #


def _pk_columns(catalog: Catalog, schema: str, table_name: str) -> tuple[str, ...]:
    """Ordered primary-key columns of a table, or () if none."""
    return tuple(catalog.primary_keys.get((schema, table_name), ()))


def _column_names(catalog: Catalog, schema: str, table_name: str) -> list[str]:
    """Return declared column names of a table, in catalog order."""
    return [c.name for c in catalog.columns.get((schema, table_name), [])]


def _is_skipped(
    drop_columns: frozenset[str],
    pruned: Mapping[tuple[str, str], set[str]],
    schema: str,
    table_name: str,
    col: str,
) -> bool:
    """Report whether a column is explicitly dropped or pruned by column intelligence."""
    return f"{schema}.{table_name}.{col}" in drop_columns or col in pruned.get(
        (schema, table_name), set()
    )


def _build_relationships(
    catalog: Catalog, grain: Grain, max_depth: int
) -> list[Relationship]:
    """Walk the declared-FK graph reachable from the grain, oriented as parent/child edges.

    Breadth-first from the grain table over declared foreign keys, using primary keys to
    orient each edge and to admit only PK-referencing (clean) relationships. Each table is
    reached at most once (shortest path); traversal stops at ``max_depth`` hops. Only the
    grain's connected component is returned — unrelated tables are ignored.

    - parent edge (anchor's FK -> parent PK, many:1): attach parent columns 1:1.
    - child edge (child's FK -> anchor PK, 1:many): aggregate the child up to the anchor.

    This is a pure graph fact; whether a given edge is renderable (parent chains compose;
    child-of-child is agg-of-agg; parent-then-child is bridge_agg) is the codegen's concern.

    Args:
        catalog: Catalog snapshot; must contain every schema the FKs reach.
        grain: The grain (root of the traversal).
        max_depth: Maximum FK hops out from the grain.

    Returns:
        Relationships in breadth-first order (nearest first).
    """
    # ``expanded`` tracks tables whose outward edges have been generated. A related table is
    # only edged/enqueued if it is not already expanded — this admits *multiple distinct FK
    # edges* to the same table (owner vs creator -> user) while preventing back-references to
    # an ancestor and unbounded cycles. FK-vs-PK match is set-based (column order-agnostic).
    # Index FKs by the tables they touch (from- and to-side), in catalog order, so each BFS
    # step scans only edges adjacent to the dequeued table — O(V+E) instead of O(V*E) over
    # ``foreign_keys``. A self-referential FK is indexed once (both branches still fire).
    fks_adjacent: dict[tuple[str, str], list[ForeignKey]] = {}
    for fk in catalog.foreign_keys:
        frm = (fk.from_schema, fk.from_table)
        to = (fk.to_schema, fk.to_table)
        fks_adjacent.setdefault(frm, []).append(fk)
        if to != frm:
            fks_adjacent.setdefault(to, []).append(fk)

    expanded: set[tuple[str, str]] = set()
    queue: deque[tuple[str, str, int]] = deque([(grain.schema, grain.table, 0)])
    relationships: list[Relationship] = []

    while queue:
        anchor_schema, anchor_table, hops = queue.popleft()
        if (anchor_schema, anchor_table) in expanded or hops >= max_depth:
            continue
        expanded.add((anchor_schema, anchor_table))
        anchor_pk: tuple[str, ...] = _pk_columns(catalog, anchor_schema, anchor_table)

        for fk in fks_adjacent.get((anchor_schema, anchor_table), ()):
            # parent: the anchor's FK references another table's primary key (many:1).
            if (fk.from_schema, fk.from_table) == (anchor_schema, anchor_table):
                parent: tuple[str, str] = (fk.to_schema, fk.to_table)
                parent_pk: tuple[str, ...] = _pk_columns(catalog, *parent)
                if (
                    parent_pk
                    and set(fk.to_columns) == set(parent_pk)
                    and parent not in expanded
                ):
                    relationships.append(
                        Relationship(
                            kind="parent",
                            anchor_schema=anchor_schema,
                            anchor_table=anchor_table,
                            anchor_columns=fk.from_columns,
                            related_schema=fk.to_schema,
                            related_table=fk.to_table,
                            related_columns=fk.to_columns,
                            hops=hops + 1,
                        )
                    )
                    queue.append((fk.to_schema, fk.to_table, hops + 1))

            # child: another table's FK references the anchor's primary key (1:many).
            if (fk.to_schema, fk.to_table) == (anchor_schema, anchor_table):
                child: tuple[str, str] = (fk.from_schema, fk.from_table)
                if (
                    anchor_pk
                    and set(fk.to_columns) == set(anchor_pk)
                    and child not in expanded
                ):
                    relationships.append(
                        Relationship(
                            kind="child",
                            anchor_schema=anchor_schema,
                            anchor_table=anchor_table,
                            anchor_columns=fk.to_columns,
                            related_schema=fk.from_schema,
                            related_table=fk.from_table,
                            related_columns=fk.from_columns,
                            hops=hops + 1,
                        )
                    )
                    queue.append((fk.from_schema, fk.from_table, hops + 1))

    return _assign_relationship_names(relationships)


def _assign_relationship_names(relationships: list[Relationship]) -> list[Relationship]:
    """Give each relationship a unique feature-name prefix.

    The bare related-table name is used when unambiguous; otherwise it is qualified with the
    related schema and the joining column(s) so multiple edges to the same table (different
    FK roles) and same-named tables in different schemas get distinct, stable prefixes.
    """
    base_counts: Counter[str] = Counter(r.related_table for r in relationships)
    used: set[str] = set()
    named: list[Relationship] = []
    for r in relationships:
        name: str
        if base_counts[r.related_table] == 1:
            name = r.related_table
        else:
            join_cols: str = "_".join(
                r.related_columns if r.kind == "child" else r.anchor_columns
            )
            name = f"{r.related_schema}_{join_cols}_{r.related_table}"
        candidate, suffix = name, 1
        while candidate in used:  # final guarantee of uniqueness
            suffix += 1
            candidate = f"{name}_{suffix}"
        used.add(candidate)
        named.append(replace(r, name=candidate))
    return named


def _list_user_schemas(conn: Any) -> list[str]:
    """Return all non-system schema names (excludes ``pg_*`` and ``information_schema``)."""
    query: Select = select(_IS_SCHEMATA.c.schema_name).order_by(
        _IS_SCHEMATA.c.schema_name
    )
    names: list[str] = list(_read_sql(_compile_postgres(query), conn)["schema_name"])
    return [
        name
        for name in names
        if not name.startswith("pg_") and name != "information_schema"
    ]


@dataclass(frozen=True)
class _SynthesisResult:
    """Output of a DFS run: the feature matrix, its provenance, and run metadata."""

    grain: Grain
    output: pd.DataFrame
    provenance: list[dict[str, Any]]
    relationships_used: list[str]


# dtype families for primitive selection (Postgres information_schema.data_type values).
_NUMERIC_TYPES: set[str] = {
    "smallint",
    "integer",
    "bigint",
    "numeric",
    "decimal",
    "real",
    "double precision",
}
# recency (days-since) is only meaningful for date/timestamp — NOT bare ``time``, which
# Postgres cannot cast to ``date`` (would raise and fail the whole synthesis query).
_RECENCY_TYPES: set[str] = {
    "date",
    "timestamp without time zone",
    "timestamp with time zone",
}
# Full temporal set — used to exempt temporal columns from high-cardinality text pruning.
# Bare ``time`` is temporal (not text) here, but routes to ``nunique`` for aggregation.
_TEMPORAL_TYPES: set[str] = _RECENCY_TYPES | {
    "time without time zone",
    "time with time zone",
}


def _dtype_primitives(data_type: str, requested: list[str]) -> list[str]:
    """Select the requested aggregation primitives applicable to a column dtype.

    Numeric -> sum/mean/min/max; date/timestamp -> recency; everything else (text,
    categorical, ``time``, and exotic types like json/xml/geometric) -> ``nunique``, which
    is made operator-safe by casting to text in :func:`_agg_expression`.
    """
    dt: str = data_type.lower()
    candidates: list[str]
    if dt in _NUMERIC_TYPES:
        candidates = ["sum", "mean", "min", "max"]
    elif dt in _RECENCY_TYPES:
        candidates = ["recency"]
    else:
        candidates = ["nunique"]
    return [p for p in candidates if p in requested]


def _agg_expression(primitive: str, col: ColumnElement[Any]) -> ColumnElement[Any]:
    """Build the SQLAlchemy aggregate expression for a per-column primitive."""
    if primitive == "sum":
        return func.sum(col)
    if primitive == "mean":
        return func.avg(col)
    if primitive == "min":
        return func.min(col)
    if primitive == "max":
        return func.max(col)
    if primitive == "nunique":
        # Cast to text so COUNT(DISTINCT) works for every dtype: json/xml/geometric types
        # have no equality/hash operator and would otherwise fail the whole query.
        return func.count(cast(col, Text).distinct())
    if primitive == "recency":
        # Whole days since the most recent value. Uses current_date(), so recency features
        # drift day-to-day for the same target/data — intentional (absolute-age semantics).
        return func.current_date() - func.max(cast(col, Date))
    raise ValueError(f"Unknown aggregation primitive: {primitive}")


_FILTER_OPS: dict[str, Callable[[Any, Any], ColumnElement[bool]]] = {
    "=": lambda c, v: c == v,
    "<>": lambda c, v: c != v,
    ">": lambda c, v: c > v,
    ">=": lambda c, v: c >= v,
    "<": lambda c, v: c < v,
    "<=": lambda c, v: c <= v,
    # LIKE/ILIKE wrap the value in %...% for contains-style matching, matching
    # retrieve_database_data's database_filter_list semantics.
    "LIKE": lambda c, v: c.like(f"%{v}%"),
    "ILIKE": lambda c, v: c.ilike(f"%{v}%"),
    "IN": lambda c, v: c.in_(v if isinstance(v, (list, tuple)) else [v]),
}


def _validate_grain_filters(grain_filter_list: list[dict[str, Any]]) -> None:
    """Validate grain_filter_list structure and operators (cheap, before any DB connection)."""
    if not isinstance(grain_filter_list, list):
        raise ValueError(
            f"grain_filter_list must be a list of filter dicts; got "
            f"{type(grain_filter_list).__name__}."
        )
    required: set[str] = {
        "filter_column_name",
        "filter_operator",
        "filter_column_value",
    }
    for f in grain_filter_list:
        if not isinstance(f, dict) or not required <= set(f):
            raise ValueError(
                "each grain_filter_list entry needs filter_column_name, filter_operator, "
                f"and filter_column_value: got {f!r}."
            )
        if f["filter_operator"] not in _FILTER_OPS:
            raise ValueError(
                f"unsupported filter_operator {f['filter_operator']!r}; allowed: "
                f"{sorted(_FILTER_OPS)}."
            )


def _filter_conditions(
    t: FromClause, grain_filter_list: list[dict[str, Any]]
) -> ColumnElement[bool] | None:
    """Build the AND-ed WHERE clause for grain_filter_list over the grain alias, or None."""
    if not grain_filter_list:
        return None
    conds: list[ColumnElement[bool]] = []
    for f in grain_filter_list:
        col: str = f["filter_column_name"]
        if col not in t.c.keys():
            raise ValueError(
                f"grain_filter_list column {col!r} not found on the grain table."
            )
        conds.append(
            _FILTER_OPS[f["filter_operator"]](t.c[col], f["filter_column_value"])
        )
    return and_(*conds)


# --------------------------------------------------------------------------- #
# Column intelligence — pluggable pruners that skip low-value feature columns  #
# --------------------------------------------------------------------------- #


def _load_column_stats(conn: Any, reached: set[tuple[str, str]]) -> pd.DataFrame:
    """Load planner column statistics (``pg_stats`` + ``reltuples``) for the reached tables.

    Cheap — reads precomputed stats, never scans the tables. Returns the columns the
    pruners need: ``schemaname, tablename, attname, n_distinct, null_frac, reltuples``.
    Empty for tables that have never been ANALYZEd (pruners then keep those columns).
    """
    cols: list[str] = [
        "schemaname",
        "tablename",
        "attname",
        "n_distinct",
        "null_frac",
        "reltuples",
    ]
    if not reached:
        return pd.DataFrame(columns=cols)
    where: ColumnElement[bool] = or_(
        *[
            and_(_PG_STATS.c.schemaname == s, _PG_STATS.c.tablename == t)
            for (s, t) in reached
        ]
    )
    query: Select = (
        select(
            _PG_STATS.c.schemaname,
            _PG_STATS.c.tablename,
            _PG_STATS.c.attname,
            _PG_STATS.c.n_distinct,
            _PG_STATS.c.null_frac,
            _PG_CLASS.c.reltuples,
        )
        .select_from(
            _PG_STATS.join(
                _PG_NAMESPACE, _PG_NAMESPACE.c.nspname == _PG_STATS.c.schemaname
            ).join(
                _PG_CLASS,
                and_(
                    _PG_CLASS.c.relname == _PG_STATS.c.tablename,
                    _PG_CLASS.c.relnamespace == _PG_NAMESPACE.c.oid,
                ),
            )
        )
        .where(where)
    )
    return _read_sql(_compile_postgres(query), conn)


def _estimated_distinct(stats: pd.DataFrame) -> pd.Series:
    """Resolve ``pg_stats.n_distinct`` to an estimated (rounded) distinct count.

    ``n_distinct`` is the absolute count when >= 0, or ``-fraction`` of rows when < 0
    (Postgres uses the latter when distinct scales with table size, common on small tables).
    Rounded so float noise in the fraction * rows form doesn't cross an integer threshold.
    """
    nd: pd.Series = stats["n_distinct"]
    rows: pd.Series = stats["reltuples"].clip(lower=0)
    return nd.where(nd >= 0, -nd * rows).round()


def _drop_univariate(stats: pd.DataFrame, options: dict[str, Any]) -> pd.DataFrame:
    """Pruner: columns with a single distinct value or all-null (zero variance, no signal).

    ``n_distinct == 0`` (unknown/not analyzed) is deliberately never dropped.
    """
    est: pd.Series = _estimated_distinct(stats)
    univariate: pd.Series = ((stats["n_distinct"] != 0) & (est < 1.5)) | (
        stats["null_frac"] >= 1.0
    )
    return stats[univariate]


def _drop_high_cardinality(
    stats: pd.DataFrame, options: dict[str, Any]
) -> pd.DataFrame:
    """Pruner: text columns with too many distinct values (IDs, UUIDs, free text).

    Such columns carry little generalizable signal and explode downstream one-hot encoding.
    Only text/categorical columns are considered — numeric and temporal columns are exempt,
    since many distinct values is normal and useful for them. The threshold is
    ``options['max_text_cardinality']`` distinct values.
    """
    threshold: int = options.get("max_text_cardinality", DEFAULT_MAX_TEXT_CARDINALITY)
    est: pd.Series = _estimated_distinct(stats)
    dtype: pd.Series = stats["data_type"].fillna("").str.lower()
    text_like: pd.Series = (dtype != "") & ~dtype.isin(
        _NUMERIC_TYPES | _TEMPORAL_TYPES | {"boolean"}
    )
    return stats[text_like & (est > threshold)]


# Registry of column-intelligence pruners: toggle name -> (stats, options) -> rows to drop.
# Add new rules here (e.g. drop_high_null) as they are built.
_COLUMN_PRUNERS: dict[str, Callable[[pd.DataFrame, dict[str, Any]], pd.DataFrame]] = {
    "drop_univariate": _drop_univariate,
    "drop_high_cardinality": _drop_high_cardinality,
}


def _prune_columns(
    conn: Any,
    reached: set[tuple[str, str]],
    catalog: Catalog,
    options: dict[str, Any],
    logger: Logger,
) -> dict[tuple[str, str], set[str]]:
    """Run the enabled column-intelligence pruners; return columns to skip, per table.

    Loads column stats once, enriches them with each column's declared dtype (from the
    catalog, for type-aware pruners), then applies each enabled pruner from
    ``_COLUMN_PRUNERS`` and unions their hits into ``{(schema, table): {columns to skip}}``.
    """
    active: list[str] = [name for name in _COLUMN_PRUNERS if options.get(name)]
    if not active or not reached:
        return {}
    stats: pd.DataFrame = _load_column_stats(conn, reached)
    if stats.empty:
        return {}

    dtypes: dict[tuple[str, str, str], str] = {
        (s, t, col.name): col.data_type
        for (s, t), cols in catalog.columns.items()
        for col in cols
    }
    stats = stats.assign(
        data_type=[
            dtypes.get((r.schemaname, r.tablename, r.attname), "")
            for r in stats.itertuples(index=False)
        ]
    )

    pruned: dict[tuple[str, str], set[str]] = {}
    for name in active:
        for row in _COLUMN_PRUNERS[name](stats, options).itertuples(index=False):
            pruned.setdefault((row.schemaname, row.tablename), set()).add(row.attname)

    total: int = sum(len(cols) for cols in pruned.values())
    if total:
        logger.info(
            "Column intelligence (%s) pruned %d low-value columns.",
            ", ".join(active),
            total,
        )
    return pruned


# --------------------------------------------------------------------------- #
# Relationship rendering — pure builders folded into an immutable assembly     #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _RenderContext:
    """Immutable inputs shared by the per-relationship renderers."""

    catalog: Catalog
    drop_columns: frozenset[str]
    pruned: Mapping[tuple[str, str], set[str]]
    max_cols: int
    primitives: list[str]


@dataclass(frozen=True)
class _RenderedRelation:
    """The pure result of rendering one relationship — no side effects."""

    join_target: (
        FromClause  # aliased table (parent) or aggregation CTE (child) to LEFT JOIN
    )
    on_clause: ColumnElement[bool]  # the join condition
    handle: (
        tuple[tuple[str, str], FromClause] | None
    )  # (key, selectable) to register, or None
    columns: tuple[
        ColumnElement[Any], ...
    ]  # labeled feature columns for the final SELECT
    provenance: tuple[dict[str, Any], ...]
    used: str  # human-readable relationship description
    capped: bool  # were this table's columns truncated by the budget?


def _render_parent(
    rel: Relationship,
    anchor: FromClause,
    alias_ix: int,
    ctx: _RenderContext,
    remaining: int,
) -> _RenderedRelation:
    """Render a parent (1:1 attach): join the table and attach up to budget columns."""
    rel_cols: list[Column] = ctx.catalog.columns.get(
        (rel.related_schema, rel.related_table), []
    )
    p: FromClause = table(
        rel.related_table,
        *[column(c.name) for c in rel_cols],
        schema=rel.related_schema,
    ).alias(f"p{alias_ix}")
    on_clause: ColumnElement[bool] = and_(
        *[
            anchor.c[a] == p.c[r]
            for a, r in zip(rel.anchor_columns, rel.related_columns)
        ]
    )
    skip: set[str] = set(rel.related_columns)
    candidates: list[Column] = [
        c
        for c in rel_cols
        if c.name not in skip
        and not _is_skipped(
            ctx.drop_columns, ctx.pruned, rel.related_schema, rel.related_table, c.name
        )
    ]
    take: list[Column] = candidates[: max(0, min(ctx.max_cols, remaining))]
    rel_key: str = f"{rel.related_schema}.{rel.related_table}"
    return _RenderedRelation(
        join_target=p,
        on_clause=on_clause,
        handle=((rel.related_schema, rel.related_table), p),
        columns=tuple(p.c[c.name].label(f"{rel.name}__{c.name}") for c in take),
        provenance=tuple(
            {
                "feature": f"{rel.name}__{c.name}",
                "source": f"{rel_key}.{c.name}",
                "primitive": "direct",
                "hops": rel.hops,
            }
            for c in take
        ),
        used=f"{rel.anchor_table} -> {rel.related_table} (parent)",
        capped=len(take) < len(candidates),
    )


def _render_child(
    rel: Relationship,
    anchor: FromClause,
    alias_ix: int,
    ctx: _RenderContext,
    remaining: int,
) -> _RenderedRelation:
    """Render a child (many:1 aggregate): a GROUP BY CTE of dtype-selected primitives."""
    rel_cols: list[Column] = ctx.catalog.columns.get(
        (rel.related_schema, rel.related_table), []
    )
    child: FromClause = table(
        rel.related_table,
        *[column(c.name) for c in rel_cols],
        schema=rel.related_schema,
    ).alias(f"c{alias_ix}")
    group_cols: list[ColumnElement[Any]] = [child.c[r] for r in rel.related_columns]
    rel_key: str = f"{rel.related_schema}.{rel.related_table}"

    agg_items: list[ColumnElement[Any]] = list(group_cols)
    specs: list[tuple[str, str, str]] = []
    budget: int = remaining
    if "count" in ctx.primitives and budget > 0:
        count_name: str = f"{rel.name}__count"
        agg_items.append(func.count().label(count_name))
        specs.append((count_name, f"{rel_key}.*", "count"))
        budget -= 1

    omit: set[str] = set(rel.related_columns) | set(
        ctx.catalog.primary_keys.get((rel.related_schema, rel.related_table), [])
    )
    candidates: list[Column] = [
        c
        for c in rel_cols
        if c.name not in omit
        and not _is_skipped(
            ctx.drop_columns, ctx.pruned, rel.related_schema, rel.related_table, c.name
        )
    ]
    cols_used: int = 0
    capped: bool = False
    for c in candidates:
        if cols_used >= ctx.max_cols or budget <= 0:
            capped = True  # stopped with candidates still remaining (cap/budget hit)
            break
        emitted: int = 0
        for prim in _dtype_primitives(c.data_type, ctx.primitives):
            if budget <= 0:
                break
            label: str = f"{rel.name}__{c.name}__{prim}"
            agg_items.append(_agg_expression(prim, child.c[c.name]).label(label))
            specs.append((label, f"{rel_key}.{c.name}", prim))
            budget -= 1
            emitted += 1
        if emitted:
            cols_used += 1

    agg_cte: CTE = select(*agg_items).group_by(*group_cols).cte(f"agg{alias_ix}")
    on_clause: ColumnElement[bool] = and_(
        *[
            anchor.c[a] == agg_cte.c[r]
            for a, r in zip(rel.anchor_columns, rel.related_columns)
        ]
    )
    return _RenderedRelation(
        join_target=agg_cte,
        on_clause=on_clause,
        handle=None,  # aggregated children don't extend the graph (no agg-of-agg)
        columns=tuple(agg_cte.c[label] for label, _, _ in specs),
        provenance=tuple(
            {"feature": label, "source": source, "primitive": prim, "hops": rel.hops}
            for label, source, prim in specs
        ),
        used=f"{rel.related_table} -> {rel.anchor_table} (child)",
        capped=capped,  # only true when the cap/budget truncated, not when a dtype had no primitive
    )


@dataclass(frozen=True)
class _AssemblyState:
    """Immutable accumulator threaded through the relationship fold."""

    from_obj: FromClause
    handles: Mapping[tuple[str, str], FromClause]
    select_cols: tuple[ColumnElement[Any], ...]
    provenance: tuple[dict[str, Any], ...]
    feature_total: int
    capped_tables: frozenset[str]
    relationships_used: tuple[str, ...]
    dropped_relationships: int  # dropped because the feature cap was already hit
    skipped_unanchored: int  # skipped because the anchor table wasn't materialized


def _apply_relationship(
    state: _AssemblyState, indexed_rel: tuple[int, Relationship], ctx: _RenderContext
) -> _AssemblyState:
    """Fold step: render one relationship and return the next (immutable) state."""
    alias_ix, rel = indexed_rel
    remaining: int = _MAX_TOTAL_FEATURES - state.feature_total
    if remaining <= 0:  # hard backstop under Postgres 1664 — drop the rest
        return replace(state, dropped_relationships=state.dropped_relationships + 1)
    anchor: FromClause | None = state.handles.get((rel.anchor_schema, rel.anchor_table))
    if (
        anchor is None
    ):  # anchor not materialized (e.g. child-of-child) — skip, but count it
        return replace(state, skipped_unanchored=state.skipped_unanchored + 1)
    builder: Callable[
        [Relationship, FromClause, int, _RenderContext, int], _RenderedRelation
    ] = (_render_parent if rel.kind == "parent" else _render_child)
    render: _RenderedRelation = builder(rel, anchor, alias_ix, ctx, remaining)
    # Register the parent's alias under (schema, table), keeping the FIRST edge to reach a
    # table — never overwriting. When a table is reached by several FK edges (e.g. OwnerId
    # and CreatedById -> user), each parent still attaches its own columns, but the traversal
    # expanded that table's subtree exactly once, off its shortest/first-reaching edge. A
    # child bridged through it must therefore anchor on that same first alias; overwriting
    # here would silently rebind the bridge to whichever edge happened to render last.
    handle: tuple[tuple[str, str], FromClause] | None = render.handle
    handles: Mapping[tuple[str, str], FromClause] = (
        state.handles
        if handle is None or handle[0] in state.handles
        else {**state.handles, handle[0]: handle[1]}
    )
    capped: frozenset[str] = state.capped_tables | (
        frozenset({f"{rel.related_schema}.{rel.related_table}"})
        if render.capped
        else frozenset()
    )
    return replace(
        state,
        from_obj=state.from_obj.outerjoin(render.join_target, render.on_clause),
        handles=handles,
        select_cols=state.select_cols + render.columns,
        provenance=state.provenance + render.provenance,
        feature_total=state.feature_total + len(render.columns),
        capped_tables=capped,
        relationships_used=state.relationships_used + (render.used,),
    )


def _synthesize(
    connection_json: dict, target: str, params: dict[str, Any], logger: Logger
) -> _SynthesisResult:
    """Run deep feature synthesis end-to-end and return the feature matrix + provenance.

    Loads the catalog across all user schemas, resolves the grain, walks the FK graph, and
    compiles one grain CTE (target + own columns, filtered/limited) plus a LEFT JOIN per
    reachable relationship — parent tables attached 1:1, child tables aggregated to the
    grain — into a single Postgres query executed in-database. Blocking DB work; invoked
    via ``asyncio.to_thread`` from the async tool body.
    """
    target_expression: str | None = params["target_expression"]
    grain_filter_list: list[dict[str, Any]] = params["grain_filter_list"]
    grain_record_limit_int: int | None = params["grain_record_limit_int"]
    max_depth: int = params["max_aggregation_depth"]
    max_cols: int = int(params["max_columns_per_table"])
    drop_univariate: bool = params["drop_univariate"]
    drop_high_cardinality: bool = params["drop_high_cardinality"]
    max_text_cardinality: int = params["max_text_cardinality"]
    database_query_timeout_s: int | None = params["database_query_timeout_s"]
    primitives: list[str] = params["aggregation_primitives"]

    with database_connection_manager(connection_json, logger) as conn:
        # Optional per-query timeout (pyodbc connection.timeout). Best-effort: some ODBC
        # drivers (notably psqlodbc) reject SQL_ATTR_CONNECTION_TIMEOUT — degrade to a
        # warning rather than failing synthesis. Default None => unset (wait indefinitely).
        if database_query_timeout_s is not None:
            try:
                conn.timeout = int(database_query_timeout_s)
            except pyodbc.Error as exc:
                logger.warning(
                    "database_query_timeout_s=%s could not be applied "
                    "(driver rejected the timeout attribute): %s",
                    database_query_timeout_s,
                    exc,
                )
        catalog: Catalog = _load_catalog(conn, _list_user_schemas(conn), logger)
        grain: Grain = _detect_grain(catalog, target)
        relationships: list[Relationship] = _build_relationships(
            catalog, grain, max_depth
        )

        # Column intelligence: exclude low-value columns (univariate, high-cardinality text).
        reached: set[tuple[str, str]] = {(grain.schema, grain.table)} | {
            (r.related_schema, r.related_table) for r in relationships
        }
        pruned: dict[tuple[str, str], set[str]] = _prune_columns(
            conn,
            reached,
            catalog,
            {
                "drop_univariate": drop_univariate,
                "drop_high_cardinality": drop_high_cardinality,
                "max_text_cardinality": max_text_cardinality,
            },
            logger,
        )

        drop_set: frozenset[str] = frozenset(params["drop_columns"])
        pk: list[str] = list(grain.primary_key_columns)
        grain_colnames: list[str] = _column_names(catalog, grain.schema, grain.table)
        if not target_expression and grain.target_column not in grain_colnames:
            raise ValueError(
                f"Target column {target} does not exist and no target_expression "
                "was given; supply target_expression to compute the label."
            )

        # --- grain CTE (aliased 't' so target_expression can reference t.<col>) ---
        t: FromClause = table(
            grain.table,
            *[column(c) for c in grain_colnames],
            schema=grain.schema,
        ).alias("t")
        # If the target column is itself a PK column (and not a computed expression) it is
        # already selected as the key — don't select it a second time as the label.
        target_is_pk: bool = (not target_expression) and grain.target_column in pk

        # Grain's own columns become direct (hop-0) features. Join-anchor columns are always
        # kept (dropping one would break a parent join off the grain CTE); the rest are
        # pruned/dropped/capped, bounded by max_cols and the hard total-feature backstop.
        anchor_needed: set[str] = {
            col
            for r in relationships
            if (r.anchor_schema, r.anchor_table) == (grain.schema, grain.table)
            for col in r.anchor_columns
            if col not in pk
        }
        grain_own: list[str] = [
            c for c in grain_colnames if c not in pk and c != grain.target_column
        ]
        required: list[str] = [c for c in grain_own if c in anchor_needed]
        optional: list[str] = [
            c
            for c in grain_own
            if c not in anchor_needed
            and not _is_skipped(drop_set, pruned, grain.schema, grain.table, c)
        ]
        grain_budget: int = min(max_cols, _MAX_TOTAL_FEATURES)
        grain_features: list[str] = (
            required + optional[: max(0, grain_budget - len(required))]
        )
        grain_capped: bool = len(grain_features) < len(required) + len(optional)

        label_item: list[ColumnElement[Any]] = (
            [literal_column(f"({target_expression})").label(grain.target_column)]
            if target_expression
            else (
                []
                if target_is_pk
                else [t.c[grain.target_column].label(grain.target_column)]
            )
        )
        grain_items: list[ColumnElement[Any]] = (
            [t.c[k] for k in pk]
            + label_item
            + [t.c[c].label(c) for c in grain_features]
        )
        grain_query: Select = select(*grain_items)
        where: ColumnElement[bool] | None = _filter_conditions(t, grain_filter_list)
        if where is not None:
            grain_query = grain_query.where(where)
        grain_query = grain_query.order_by(*[t.c[k] for k in pk])
        if (
            grain_record_limit_int is not None
        ):  # honor 0 (=> no rows), not just truthy values
            grain_query = grain_query.limit(int(grain_record_limit_int))
        grain_cte: CTE = grain_query.cte("grain")

        # --- assemble: fold each relationship into an immutable state ---
        grain_key: tuple[str, str] = (grain.schema, grain.table)
        header: list[ColumnElement[Any]] = [grain_cte.c[k] for k in pk] + (
            [] if target_is_pk else [grain_cte.c[grain.target_column]]
        )
        ctx: _RenderContext = _RenderContext(
            catalog=catalog,
            drop_columns=drop_set,
            pruned=pruned,
            max_cols=max_cols,
            primitives=primitives,
        )
        initial: _AssemblyState = _AssemblyState(
            from_obj=grain_cte,
            handles={grain_key: grain_cte},
            select_cols=tuple(header) + tuple(grain_cte.c[c] for c in grain_features),
            provenance=tuple(
                {
                    "feature": c,
                    "source": f"{grain.schema}.{grain.table}.{c}",
                    "primitive": "direct",
                    "hops": 0,
                }
                for c in grain_features
            ),
            feature_total=len(grain_features),
            capped_tables=(
                frozenset({f"{grain.schema}.{grain.table}"})
                if grain_capped
                else frozenset()
            ),
            relationships_used=(),
            dropped_relationships=0,
            skipped_unanchored=0,
        )
        final: _AssemblyState = reduce(
            lambda state, indexed: _apply_relationship(state, indexed, ctx),
            enumerate(relationships),
            initial,
        )

        if (
            final.capped_tables
            or final.dropped_relationships
            or final.skipped_unanchored
        ):
            logger.warning(
                "DFS synthesis trimmed features: %d feature columns "
                "(max_columns_per_table=%d, hard cap=%d). Truncated tables: %s. "
                "Relationships dropped for cap: %d. Relationships skipped (anchor not "
                "materialized): %d.",
                final.feature_total,
                max_cols,
                _MAX_TOTAL_FEATURES,
                sorted(final.capped_tables),
                final.dropped_relationships,
                final.skipped_unanchored,
            )

        final_query: Select = select(*final.select_cols).select_from(final.from_obj)
        sql: str = _compile_postgres(final_query)
        logger.debug("DFS synthesis SQL:\n%s", sql)
        output: pd.DataFrame = _read_sql(sql, conn)

    return _SynthesisResult(
        grain=grain,
        output=output,
        provenance=list(final.provenance),
        relationships_used=list(final.relationships_used),
    )


_FEATURE_MAP_COLUMNS = ["name_key", "schema", "table", "column", "calculation"]


def _feature_map(provenance: list[dict[str, Any]]) -> pd.DataFrame:
    """Explode each feature's source into a keyed schema/table/column/calculation table.

    One row per engineered feature (1:1 with ``provenance``): ``name_key`` is the feature
    column name, ``source`` ("schema.table.column", or "schema.table.*" for whole-table
    counts) is split into its parts, and ``primitive`` becomes ``calculation``.
    """
    rows: list[dict[str, str]] = []
    for p in provenance:
        # split(".", 2) keeps any dotted column name intact in the last part; schema/table
        # are simple identifiers. Pad defensively so a malformed source can't raise.
        schema, table_name, column_name = (
            str(p["source"]).split(".", 2) + ["", "", ""]
        )[:3]
        rows.append(
            {
                "name_key": p["feature"],
                "schema": schema,
                "table": table_name,
                "column": column_name,
                "calculation": p["primitive"],
            }
        )
    return pd.DataFrame(rows, columns=_FEATURE_MAP_COLUMNS)


@define_tool(
    required_input_sources=[],
    required_parameters=["target", "database_connection_name"],
    optional_parameters=[
        "target_expression",
        "grain_filter_list",
        "grain_record_limit_int",
        "max_aggregation_depth",
        "max_columns_per_table",
        "drop_univariate",
        "drop_high_cardinality",
        "max_text_cardinality",
        "drop_columns",
        "aggregation_primitives",
        "database_query_timeout_s",
    ],
    category="calculate",
    display_name="Deep Feature Synthesis",
    parameter_types={
        "target": "str",
        "database_connection_name": "str",
        "target_expression": "str",
        "grain_filter_list": "list",
        "grain_record_limit_int": "int",
        "max_aggregation_depth": "int",
        "max_columns_per_table": "int",
        "drop_univariate": "bool",
        "drop_high_cardinality": "bool",
        "max_text_cardinality": "int",
        "drop_columns": "list",
        "aggregation_primitives": "list",
        "database_query_timeout_s": "int",
    },
)
async def calculate_deep_feature_synthesis(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_deep_feature_synthesis"),
) -> ServiceMessage:
    r"""Engineer a feature dataset for a target column by aggregating FK-related tables.

    ## Function Description
    Takes no input data. Parses ``target`` ("schema.table.column"), auto-detects the grain
    (the target table's primary key, single- or multi-column, from ``information_schema``),
    derives relationships from declared foreign-key constraints, and aggregates every
    FK-reachable table (up to ``max_aggregation_depth`` hops) down to the grain. Returns one
    row per grain PK with the target label plus engineered features. Joins and aggregations
    execute in-database; only the final grain-width matrix is returned. Purely descriptive:
    no importance, screening, verdicts, or causal output.

    ### Required Input Sources:
    - (none)

    ### Required Parameters:
    - target: "schema.table.column". The table sets the grain (its primary key); the column
      is the target label. Without ``target_expression`` the column is read verbatim and must
      exist; with it, the column is only the output label name.
    - database_connection_name: Name of the secret holding Postgres credentials. Both catalog
      introspection and aggregation SQL run against this host.

    ### Optional Parameters:
    - target_expression: Scalar SQL expression over the grain-table alias ``t`` that computes
      the label in-database (e.g. ``CASE WHEN t."StageName" = 'Closed Won' THEN TRUE ELSE
      FALSE END``). Must reference only ``t.*`` columns (no subqueries/joins/aggregates) and
      yield a boolean or numeric result. This is the tool's only raw-SQL surface; reject
      statement terminators and DML/DDL keywords, accept a single expression.
    - grain_filter_list: Population scope, same structured format as ``retrieve_database_data``'s
      ``database_filter_list``: list of dicts with ``filter_column_name``, ``filter_operator``
      (one of '=', '<>', '>', '>=', '<', '<=', 'LIKE', 'ILIKE', 'IN'), ``filter_column_value``.
      Applies to the grain table only; entries are AND-ed. Default: all rows.
    - grain_record_limit_int: Cap the number of grain entities (output rows) for performance,
      applied after ``grain_filter_list`` as the first N grain PKs ordered by the full PK tuple
      ascending (deterministic). Default: unset (all rows in scope).
    - max_aggregation_depth: FK hops out from the grain table. Default 2.
    - max_columns_per_table: Max columns from any one source table to turn into features
      (join-key columns are always kept). Bounds matrix width on wide tables and keeps the
      query under Postgres's 1664-column limit. Default 50.
    - drop_univariate: Column intelligence — skip columns with a single distinct value (or
      all-null), which carry no signal. Detected from planner stats (pg_stats), no table
      scan. Default True.
    - drop_high_cardinality: Column intelligence — skip text columns with too many distinct
      values (IDs, UUIDs, free text): little signal, and they explode downstream encoding.
      Numeric/temporal columns are exempt. From planner stats, no table scan. Default True.
    - max_text_cardinality: Distinct-value threshold for drop_high_cardinality. Default 250.
    - drop_columns: Fully-qualified columns never turned into features. Default [].
    - aggregation_primitives: Override the primitive set applied to many:1 relations. Default
      ["count", "sum", "mean", "min", "max", "nunique", "recency"], selected per column dtype.
    - database_query_timeout_s: Seconds after which the driver cancels a running query
      (pyodbc ``connection.timeout``). Default None => unset (wait indefinitely), matching
      ``retrieve_database_data``.

    ### Raises:
        ValueError: if ``database_connection_name`` does not resolve to a PostgreSQL
        connection (``type`` not in POSTGRES_CONNECTION_TYPES). The tool relies on
        information_schema foreign-key introspection and Postgres SQL, so non-Postgres
        sources (Salesforce/HubSpot/Marketo, etc.) are unsupported.

    ### Returns:
        ServiceMessage with three ``ServiceData`` outputs (``metadata.global`` is not used —
        it is reserved for workflow-global parameters; run info is logged instead):
        - ``output``: the feature matrix — one row per grain PK, columns = grain PK + target
          label + engineered features (raw dtypes; downstream encodes).
        - ``provenance``: one row per engineered feature — ``feature``, ``source``
          (schema.table.column), ``primitive``, ``hops``. 1:1 with the feature columns.
        - ``feature_map``: the same features with the source address split out — ``name_key``
          (the feature/column name), ``schema``, ``table``, ``column`` (``*`` for whole-table
          counts), ``calculation`` (``direct`` or the aggregation primitive). 1:1 with
          ``provenance``; a keyed dimension table for grouping features by table/calculation.
    """
    # Resolve optional parameters (with defaults) straight into the synthesis params passed
    # to the blocking worker. target_expression/grain_filter_list are also validated below.
    parameters: dict[str, Any] = config.parameters
    target: str = parameters["target"]
    synthesis_params: dict[str, Any] = {
        "target_expression": parameters.get(
            "target_expression", DEFAULT_TARGET_EXPRESSION
        ),
        # Coalesce only missing (None) to []; any other bad value is left to fail validation
        # rather than being silently swallowed by ``or []``.
        "grain_filter_list": _none_to_empty_list(parameters.get("grain_filter_list")),
        "grain_record_limit_int": parameters.get(
            "grain_record_limit_int", DEFAULT_GRAIN_RECORD_LIMIT_INT
        ),
        "max_aggregation_depth": parameters.get(
            "max_aggregation_depth", DEFAULT_MAX_AGGREGATION_DEPTH
        ),
        "max_columns_per_table": parameters.get(
            "max_columns_per_table", DEFAULT_MAX_COLUMNS_PER_TABLE
        ),
        "drop_univariate": parameters.get("drop_univariate", DEFAULT_DROP_UNIVARIATE),
        "drop_high_cardinality": parameters.get(
            "drop_high_cardinality", DEFAULT_DROP_HIGH_CARDINALITY
        ),
        "max_text_cardinality": parameters.get(
            "max_text_cardinality", DEFAULT_MAX_TEXT_CARDINALITY
        ),
        "drop_columns": _none_to_empty_list(parameters.get("drop_columns")),
        "aggregation_primitives": parameters.get("aggregation_primitives")
        or list(DEFAULT_AGGREGATION_PRIMITIVES),
        "database_query_timeout_s": parameters.get(
            "database_query_timeout_s", DEFAULT_DATABASE_QUERY_TIMEOUT_S
        ),
    }
    logger.debug("Resolved DFS optional parameters: %s", synthesis_params)

    # --- Validate cheap inputs before opening any DB connection. ---
    _parse_target(target)  # validate 'schema.table.column' format before connecting
    if synthesis_params["target_expression"] is not None:
        _validate_target_expression(synthesis_params["target_expression"])
    _validate_grain_filters(synthesis_params["grain_filter_list"])
    if not isinstance(synthesis_params["drop_columns"], list):
        raise ValueError(
            f"drop_columns must be a list of 'schema.table.column' strings; got "
            f"{type(synthesis_params['drop_columns']).__name__}."
        )

    # This tool is PostgreSQL-only (information_schema FK introspection + Postgres SQL).
    # Reject any non-Postgres connection before connecting.
    connection_name: str = parameters["database_connection_name"]
    connection_json: dict[str, Any] = json.loads(
        secret_fetcher_base64decode(connection_name)
    )
    connection_type: str = str(connection_json.get("type", "")).lower()
    if connection_type not in POSTGRES_CONNECTION_TYPES:
        raise ValueError(
            f"calculate_deep_feature_synthesis requires a PostgreSQL connection, but "
            f"'{connection_name}' has type '{connection_type or 'unknown'}'. Supported "
            f"types: {sorted(POSTGRES_CONNECTION_TYPES)}."
        )

    # Run deep feature synthesis in-database (blocking DB work off the event loop).
    result: _SynthesisResult = await asyncio.to_thread(
        _synthesize, connection_json, target, synthesis_params, logger
    )

    logger.info(
        "DFS synthesized %d features over %d grain rows for %s (relationships: %s).",
        len(result.provenance),
        len(result.output),
        target,
        result.relationships_used,
    )
    # ``output`` is the feature matrix; ``provenance`` is the 1:1 feature manifest (one row
    # per engineered feature). Both are outputs — run info is logged, not written to
    # metadata.global (which is reserved for workflow-global parameters).
    provenance_df: pd.DataFrame = pd.DataFrame(
        result.provenance, columns=["feature", "source", "primitive", "hops"]
    )
    # ``feature_map`` is the same manifest with the source address split out — a keyed
    # dimension table (name_key -> schema/table/column/calculation) for downstream grouping.
    feature_map_df: pd.DataFrame = _feature_map(result.provenance)
    return ServiceMessage(
        data={
            "output": ServiceData(uri="about:blank", dataframe=result.output),
            "provenance": ServiceData(uri="about:blank", dataframe=provenance_df),
            "feature_map": ServiceData(uri="about:blank", dataframe=feature_map_df),
        },
        metadata=msg.metadata,  # pass through workflow metadata (metadata.global etc.)
    )
