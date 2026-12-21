"""Integration tests for ``calculate_deep_feature_synthesis``.

These exercise the real in-database behaviour against a tiny fixture schema with declared
foreign-key constraints (grain = opportunity):

    opportunity --account_id--> account        (parent, 1:1 attach)
    activity    --opportunity_id--> opportunity (child, many:1 aggregate)
    contact     --account_id--> account         (depth-2 bridge-agg via account)

Requires a live PostgreSQL (see "Running the tests" in the README). The module
self-skips when Postgres is unreachable, so it is safe to collect in CI without a
database. Marked ``integration``.
"""

# standard library
import asyncio
import base64
import json
import logging
import os
from contextlib import contextmanager

# third party
import pytest

# local
from common_core.data_classes.base_classes import ServiceConfig, ServiceMessage
from common_core.tools import tools
from common_core.tools import calculate_deep_feature_synthesis as cdfs
from common_core.tools.calculate_deep_feature_synthesis import (
    _detect_grain,
    _list_user_schemas,
    _load_catalog,
)
from common_core.tools.database_integrations import database_connection_manager
from common_core.tools.tool_utilities import get_logger, secret_fetcher_base64decode
from common_core.utils.tool_registry import get_tool
from tests.common_core.tools.conftest import quick_sql

TOOL_NAME = "calculate_deep_feature_synthesis"
SCHEMA = "dfs_test"
CONN = "POSTGRES"

pytestmark = pytest.mark.integration


def _exec(sql: str):
    """Run a single DDL/DML statement (raw_sql rejects multi-statement input)."""
    return quick_sql(CONN, sql)


def _run(config: ServiceConfig) -> ServiceMessage:
    return asyncio.run(get_tool(TOOL_NAME)(ServiceMessage(), config))


@pytest.fixture()
def _postgres_conn(monkeypatch):
    """Configure the POSTGRES secret from POSTGRES_* env for this connection.

    Mirrors the house ``set_postgres_secrets`` fixture but omits its
    self-consistency assertion, which trips when a differently-typed ``POSTGRES``
    secret is already present in the environment. CI/local-with-run-db set
    POSTGRES_* to a reachable host; elsewhere the reachability probe below skips.
    """
    secret = {
        "type": "postgres",
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": os.getenv("POSTGRES_PORT", 5432),
        "database": os.getenv("POSTGRES_DB", "default"),
        "user": os.getenv("POSTGRES_USER", "postgres"),
        "password": os.getenv("POSTGRES_PASSWORD", "postgres"),
    }
    encoded = base64.b64encode(json.dumps(secret).encode("utf-8")).decode("utf-8")
    monkeypatch.setenv("POSTGRES", encoded)


@pytest.fixture()
def fixture_schema(_postgres_conn):
    """Create the account/opportunity/activity fixture schema, tear it down after."""
    # Skip the whole module cleanly if there is no reachable database.
    try:
        _exec("SELECT 1")
    except Exception:  # noqa: BLE001 - any connection failure => skip, not error
        pytest.skip("PostgreSQL not reachable; skipping DFS integration tests.")

    _exec(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")
    _exec(f"CREATE SCHEMA {SCHEMA}")
    _exec(
        f"CREATE TABLE {SCHEMA}.account "
        "(id int PRIMARY KEY, industry text, employee_count int)"
    )
    _exec(
        f"CREATE TABLE {SCHEMA}.opportunity ("
        "id int PRIMARY KEY, "
        f"account_id int REFERENCES {SCHEMA}.account(id), "
        "stage_name text, amount numeric)"
    )
    _exec(
        f"CREATE TABLE {SCHEMA}.activity ("
        "id int PRIMARY KEY, "
        f"opportunity_id int REFERENCES {SCHEMA}.opportunity(id), "
        "activity_date date)"
    )
    # contact is a SECOND child of account -> makes account a depth-2 bridge from
    # opportunity (opportunity -> account <- contact), exercising bridge-agg.
    _exec(
        f"CREATE TABLE {SCHEMA}.contact ("
        "id int PRIMARY KEY, "
        f"account_id int REFERENCES {SCHEMA}.account(id), "
        "name text)"
    )

    _exec(
        f"INSERT INTO {SCHEMA}.account VALUES "
        "(1, 'Software', 4200), (2, 'Retail', 55)"
    )
    # 3 opportunities: 2 won, 1 lost. opp 1 has 2 activities, opp 2 has 1, opp 3 has 0.
    _exec(
        f"INSERT INTO {SCHEMA}.opportunity VALUES "
        "(10, 1, 'Closed Won', 50000), "
        "(11, 1, 'Negotiation', 20000), "
        "(12, 2, 'Closed Won', 8000)"
    )
    _exec(
        f"INSERT INTO {SCHEMA}.activity VALUES "
        "(100, 10, '2026-06-01'), (101, 10, '2026-06-15'), (102, 11, '2026-06-20')"
    )
    # account 1 has 3 contacts, account 2 has 1.
    _exec(
        f"INSERT INTO {SCHEMA}.contact VALUES "
        "(200, 1, 'Alice'), (201, 1, 'Bob'), (202, 1, 'Carol'), (203, 2, 'Dave')"
    )

    yield

    _exec(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE")


def _base_config(**overrides) -> ServiceConfig:
    params = {
        "target": f"{SCHEMA}.opportunity.is_won",
        "database_connection_name": CONN,
        "target_expression": "CASE WHEN t.stage_name = 'Closed Won' THEN TRUE ELSE FALSE END",
    }
    params.update(overrides)
    return ServiceConfig(parameters=params)


def test_output_is_one_row_per_grain_pk(fixture_schema):
    """Grain safety: exactly one row per opportunity, no join fan-out."""
    out = _run(_base_config()).data["output"].dataframe
    assert len(out) == 3  # three opportunities, despite opp 10 having 2 activities
    assert set(out["id"]) == {10, 11, 12}


def test_target_expression_computed_label(fixture_schema):
    """The computed is_won label reflects the target_expression."""
    out = _run(_base_config()).data["output"].dataframe
    labels = dict(zip(out["id"], out["is_won"]))

    # Postgres booleans traverse the psqlodbc path as '1'/'0' strings — normalize before
    # asserting the semantics (raw dtypes are intentional; downstream encodes the label).
    def _truthy(value) -> bool:
        return str(value).strip().lower() in ("1", "true", "t")

    assert _truthy(labels[10]) is True  # Closed Won
    assert _truthy(labels[11]) is False  # Negotiation
    assert _truthy(labels[12]) is True  # Closed Won


def test_parent_attribute_attached_via_fk(fixture_schema):
    """Account attributes (1:1 parent) are attached, traced in the provenance output."""
    prov = _run(_base_config()).data["provenance"].dataframe
    assert f"{SCHEMA}.account.industry" in set(prov["source"])


def test_child_table_aggregated_to_grain(fixture_schema):
    """Activity (many:1 child) is aggregated to the opportunity grain (e.g. count)."""
    prov = _run(_base_config()).data["provenance"].dataframe
    activity = prov[prov["source"].str.startswith(f"{SCHEMA}.activity.")]
    assert "count" in set(activity["primitive"])


def test_output_carries_grain_key_and_target(fixture_schema):
    """The feature matrix is keyed by the grain PK and carries the target label."""
    out = _run(_base_config()).data["output"].dataframe
    assert "id" in out.columns  # grain PK
    assert "is_won" in out.columns  # target label


def test_drop_univariate_prunes_constant_columns(fixture_schema):
    """Column intelligence: a single-distinct-value column is pruned by default, kept off."""
    # add a constant (univariate) grain column and refresh planner stats so pg_stats sees it
    _exec(f"ALTER TABLE {SCHEMA}.opportunity ADD COLUMN constant_col text")
    _exec(f"UPDATE {SCHEMA}.opportunity SET constant_col = 'X'")
    _exec(f"ANALYZE {SCHEMA}.opportunity")

    default_cols = _run(_base_config()).data["output"].dataframe.columns
    assert "constant_col" not in default_cols  # pruned by default

    kept_cols = (
        _run(_base_config(drop_univariate=False)).data["output"].dataframe.columns
    )
    assert "constant_col" in kept_cols  # retained when the pruner is disabled


def test_drop_high_cardinality_prunes_text_only(fixture_schema):
    """Column intelligence: high-cardinality TEXT is pruned; numeric high-card is kept."""
    # a near-unique text column (ID-like) and a near-unique numeric column on the grain
    _exec(f"ALTER TABLE {SCHEMA}.opportunity ADD COLUMN ext_id text")
    _exec(f"ALTER TABLE {SCHEMA}.opportunity ADD COLUMN big_num numeric")
    _exec(f"UPDATE {SCHEMA}.opportunity SET ext_id = 'ID-' || id, big_num = id * 1000")
    _exec(f"ANALYZE {SCHEMA}.opportunity")

    # the fixture is tiny, so use a low threshold: ext_id (3 distinct text) > 2 -> pruned;
    # stage_name (2 distinct) and numeric big_num (exempt) survive.
    cols = _run(_base_config(max_text_cardinality=2)).data["output"].dataframe.columns
    assert "ext_id" not in cols  # high-cardinality text -> pruned
    assert "big_num" in cols  # high-cardinality numeric -> exempt, kept
    assert "stage_name" in cols  # low-cardinality text -> kept

    off = (
        _run(_base_config(max_text_cardinality=2, drop_high_cardinality=False))
        .data["output"]
        .dataframe.columns
    )
    assert "ext_id" in off  # retained when the pruner is disabled


def test_max_columns_per_table_caps_and_keeps_join_keys(fixture_schema):
    """max_columns_per_table bounds per-table features but never drops a join key."""
    prov = _run(_base_config(max_columns_per_table=1)).data["provenance"].dataframe

    # per-column provenance (exclude relation-count rows whose source ends in '.*')
    col_prov = prov[~prov["source"].str.endswith(".*")].copy()
    col_prov["tbl"] = col_prov["source"].str.replace(r"\.[^.]*$", "", regex=True)
    per_table = col_prov.groupby("tbl")["source"].nunique()
    assert (per_table <= 1).all(), per_table.to_dict()  # <= cap for every table

    # multi-table structure survives the cap (parent + bridge still present) ...
    assert f"{SCHEMA}.account" in set(col_prov["tbl"])
    # ... and the grain kept its FK join key even though other grain columns were cut
    assert f"{SCHEMA}.opportunity.account_id" in set(prov["source"])


def test_multiple_fks_to_same_table_render_distinctly(fixture_schema):
    """Two FK edges opportunity->account both render (not collapsed), with distinct names."""
    _exec(
        f"ALTER TABLE {SCHEMA}.opportunity ADD COLUMN secondary_account_id int "
        f"REFERENCES {SCHEMA}.account(id)"
    )
    _exec(f"UPDATE {SCHEMA}.opportunity SET secondary_account_id = 2")

    prov = _run(_base_config()).data["provenance"].dataframe
    industry = prov[prov["source"] == f"{SCHEMA}.account.industry"]
    assert len(industry) == 2  # both FK edges attached account.industry
    assert industry["feature"].nunique() == 2  # under distinct feature names


def test_bridge_aggregation_via_parent(fixture_schema):
    """Depth-2 bridge-agg: a parent's child (contact) is aggregated to the parent and
    attached to the grain (opportunity -> account <- contact)."""
    result = _run(_base_config())
    out = result.data["output"].dataframe
    prov = result.data["provenance"].dataframe

    # the bridge feature exists: sourced from contact, a count, at 2 hops from the grain
    contact_prov = prov[prov["source"].str.startswith(f"{SCHEMA}.contact.")]
    assert "count" in set(contact_prov["primitive"])
    assert set(contact_prov["hops"]) == {2}

    # each opportunity carries ITS ACCOUNT's contact count (account 1 -> 3, account 2 -> 1)
    counts = dict(zip(out["id"], out["contact__count"]))
    assert int(counts[10]) == 3  # account 1
    assert int(counts[11]) == 3  # account 1
    assert int(counts[12]) == 1  # account 2


def test_bridge_binds_to_primary_edge_when_table_doubly_referenced(fixture_schema):
    """A bridge-agg through a table reached by two FK edges anchors on the FIRST edge.

    Regression for the handle-overwrite bug: opportunity gains a second FK to account
    (secondary_account_id) pointing opp 10 at account 2. The contact bridge must stay bound
    to the primary account_id edge (account 1 -> 3 contacts), not rebind to whichever edge
    rendered last (account 2 -> 1 contact).
    """
    _exec(
        f"ALTER TABLE {SCHEMA}.opportunity ADD COLUMN secondary_account_id int "
        f"REFERENCES {SCHEMA}.account(id)"
    )
    _exec(f"UPDATE {SCHEMA}.opportunity SET secondary_account_id = 2 WHERE id = 10")

    out = _run(_base_config()).data["output"].dataframe
    counts = dict(zip(out["id"], out["contact__count"]))
    # opp 10 primary account = 1 (3 contacts); secondary = 2 (1 contact). Deterministic -> 3.
    assert int(counts[10]) == 3
    assert int(counts[11]) == 3  # account 1 (no secondary)
    assert int(counts[12]) == 1  # account 2


def test_provenance_is_one_to_one_with_features(fixture_schema):
    """Every engineered feature column maps to exactly one provenance-output row."""
    result = _run(_base_config())
    out = result.data["output"].dataframe
    prov = result.data["provenance"].dataframe

    reserved = {"id", "is_won"}  # grain PK + target label
    feature_cols = sorted(c for c in out.columns if c not in reserved)
    prov_features = list(prov["feature"])

    assert sorted(prov_features) == feature_cols
    assert len(prov_features) == len(set(prov_features))  # no duplicates


def test_feature_map_output_splits_source(fixture_schema):
    """feature_map is emitted, 1:1 with provenance, with the source address split out."""
    result = _run(_base_config())
    prov = result.data["provenance"].dataframe
    fm = result.data["feature_map"].dataframe

    assert list(fm.columns) == ["name_key", "schema", "table", "column", "calculation"]
    assert len(fm) == len(prov)  # 1:1 with the provenance manifest
    assert set(fm["name_key"]) == set(prov["feature"])

    by_key = fm.set_index("name_key")
    # the bridge-agg contact count: whole-table count on the contact table
    assert by_key.loc["contact__count", "schema"] == SCHEMA
    assert by_key.loc["contact__count", "table"] == "contact"
    assert by_key.loc["contact__count", "column"] == "*"
    assert by_key.loc["contact__count", "calculation"] == "count"
    # a parent attribute is a direct calculation off the account table
    industry = by_key.loc["account__industry"]
    assert (industry["table"], industry["column"], industry["calculation"]) == (
        "account",
        "industry",
        "direct",
    )


def test_grain_record_limit_caps_rows(fixture_schema):
    """grain_record_limit_int caps output to the first N grain PKs deterministically."""
    out = _run(_base_config(grain_record_limit_int=2)).data["output"].dataframe
    assert len(out) == 2
    assert set(out["id"]) == {10, 11}  # first two by PK ascending


def test_grain_record_limit_zero_returns_no_rows(fixture_schema):
    """grain_record_limit_int=0 is honored (0 rows), not treated as falsey => all rows."""
    out = _run(_base_config(grain_record_limit_int=0)).data["output"].dataframe
    assert len(out) == 0


def test_database_query_timeout_is_applied(fixture_schema, monkeypatch, caplog):
    """database_query_timeout_s reaches the connection (regression: it used to be inert).

    Wraps the connection manager to read ``conn.timeout`` while the connection is still
    open. The wiring is best-effort: a driver that supports the attribute takes the value
    (30); one that rejects it (e.g. psqlodbc) logs a warning instead of crashing. Either
    proves the param is no longer dead, and synthesis must still succeed. Unset => 0.
    """
    real_manager = cdfs.database_connection_manager
    captured: dict = {}

    @contextmanager
    def _spy(connection_json, logger):
        with real_manager(connection_json, logger) as conn:
            yield conn
            captured["timeout"] = conn.timeout  # read before the real ctx closes it

    monkeypatch.setattr(cdfs, "database_connection_manager", _spy)

    with caplog.at_level(logging.WARNING):
        result = _run(_base_config(database_query_timeout_s=30))
    applied = captured["timeout"] == 30  # driver honoured it
    reported = any(
        "database_query_timeout_s=30 could not be applied" in r.message
        for r in caplog.records
    )  # driver rejected it -> warned, not crashed
    assert applied or reported
    assert len(result.data["output"].dataframe) == 3  # synthesis succeeded regardless

    captured.clear()
    _run(_base_config())
    assert captured["timeout"] == 0  # default: unset => pyodbc's wait-indefinitely


def test_load_catalog_reads_columns_pks_and_fks(fixture_schema):
    """_load_catalog introspects columns, primary keys, and declared FK edges."""
    conn_json = json.loads(secret_fetcher_base64decode(CONN))
    with database_connection_manager(conn_json, get_logger("dfs_test")) as conn:
        catalog = _load_catalog(conn, [SCHEMA])

    # columns discovered for each fixture table
    account_cols = {c.name for c in catalog.columns[(SCHEMA, "account")]}
    assert {"id", "industry", "employee_count"} <= account_cols

    # single-column primary key detected
    assert catalog.primary_keys[(SCHEMA, "opportunity")] == ["id"]

    # both declared FK edges present, correctly directed
    fk_pairs = {(fk.from_table, fk.to_table) for fk in catalog.foreign_keys}
    assert ("opportunity", "account") in fk_pairs
    assert ("activity", "opportunity") in fk_pairs

    # FK columns aligned (single-column here)
    opp_fk = next(fk for fk in catalog.foreign_keys if fk.from_table == "opportunity")
    assert opp_fk.from_columns == ("account_id",)
    assert opp_fk.to_columns == ("id",)


def test_load_catalog_then_detect_grain(fixture_schema):
    """_detect_grain resolves the target-table PK from a real catalog."""
    conn_json = json.loads(secret_fetcher_base64decode(CONN))
    with database_connection_manager(conn_json, get_logger("dfs_test")) as conn:
        catalog = _load_catalog(conn, [SCHEMA])

    grain = _detect_grain(catalog, f"{SCHEMA}.opportunity.is_won")
    assert grain.schema == SCHEMA
    assert grain.table == "opportunity"
    assert grain.primary_key_columns == ("id",)
    assert grain.target_column == "is_won"


def test_list_user_schemas_includes_fixture_excludes_system(fixture_schema):
    """_list_user_schemas returns the fixture schema and drops system schemas."""
    conn_json = json.loads(secret_fetcher_base64decode(CONN))
    with database_connection_manager(conn_json, get_logger("dfs_test")) as conn:
        schemas = _list_user_schemas(conn)

    assert SCHEMA in schemas
    assert "information_schema" not in schemas
    assert not any(s.startswith("pg_") for s in schemas)
