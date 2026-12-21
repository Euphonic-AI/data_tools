"""Unit tests for ``calculate_deep_feature_synthesis``.

These require **no live database** — they cover registration, tool-palette visibility, the
parameter contract, the pure helpers (grain detection, relationship traversal), and the
cheap input validation that must happen *before* any DB connection is opened.

Async invocation uses ``asyncio.run`` inside sync tests to avoid an asyncio-marker
dependency (mirrors the "Option 2" pattern in docs/using-common-core-tools.md).
"""

# standard library
import asyncio
import base64
import json

# third party
import pandas as pd
import pytest
from sqlalchemy import column, select, table

# local
from common_core.data_classes.base_classes import ServiceConfig, ServiceMessage
from common_core.tools import tools
from common_core.tools import calculate_deep_feature_synthesis as cdfs
from common_core.data_classes.deep_feature_synthesis_classes import (
    Catalog,
    Column,
    ForeignKey,
    Grain,
    Relationship,
)
from common_core.tools.calculate_deep_feature_synthesis import (
    _build_relationships,
    _detect_grain,
)
from common_core.tools.tool_utilities import extract_tool_requirements
from common_core.utils.tool_registry import get_tool, tool_exists

TOOL_NAME = "calculate_deep_feature_synthesis"


def _sample_catalog() -> Catalog:
    """A small in-memory catalog: account (single PK) + a composite-PK bridge table."""
    return Catalog(
        columns={
            ("sf", "account"): [
                Column("id", "integer", False),
                Column("industry", "text", True),
            ],
            ("sf", "opportunity"): [
                Column("id", "integer", False),
                Column("account_id", "integer", True),
                Column("stage_name", "text", True),
            ],
            ("sf", "account_contact"): [
                Column("account_id", "integer", False),
                Column("contact_id", "integer", False),
            ],
            ("sf", "no_pk_view"): [Column("x", "integer", True)],
        },
        primary_keys={
            ("sf", "account"): ["id"],
            ("sf", "opportunity"): ["id"],
            ("sf", "account_contact"): ["account_id", "contact_id"],
        },
        foreign_keys=[],
    )


def _set_secret(monkeypatch, name: str, conn_type: str) -> None:
    """Register a base64-encoded connection secret of a given type in the env."""
    secret = json.dumps({"type": conn_type, "host": "h", "port": 5432}).encode("utf-8")
    monkeypatch.setenv(name, base64.b64encode(secret).decode("utf-8"))


def _run(config: ServiceConfig, msg: ServiceMessage | None = None) -> ServiceMessage:
    """Invoke the async tool from sync test code."""
    return asyncio.run(get_tool(TOOL_NAME)(msg or ServiceMessage(), config))


# --------------------------------------------------------------------------- #
# Registration & tool-palette visibility (green against the stub)              #
# --------------------------------------------------------------------------- #


def test_tool_is_registered():
    """The tool auto-registers via @define_tool and is retrievable."""
    assert tool_exists(TOOL_NAME)
    assert TOOL_NAME in tools


def test_visible_in_tool_palette():
    """internal=False (+ category/display_name) => included in tool palette definitions."""
    reqs = extract_tool_requirements(get_tool(TOOL_NAME))
    assert reqs["internal"] is False
    assert reqs["category"] == "calculate"
    assert reqs["display_name"] == "Deep Feature Synthesis"


# --------------------------------------------------------------------------- #
# Parameter contract (green against the stub)                                  #
# --------------------------------------------------------------------------- #


def test_declares_no_required_input_sources():
    """The tool is self-contained: it reads from the DB, takes no input data."""
    reqs = extract_tool_requirements(get_tool(TOOL_NAME))
    assert reqs["required_input_sources"] == []


def test_required_parameters():
    """target + database_connection_name are the only required parameters."""
    reqs = extract_tool_requirements(get_tool(TOOL_NAME))
    assert reqs["required_parameters"] == ["target", "database_connection_name"]


def test_optional_parameters_declared():
    """All contract optional parameters are declared."""
    reqs = extract_tool_requirements(get_tool(TOOL_NAME))
    expected = {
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
    }
    assert expected.issubset(set(reqs["optional_parameters"]))


# --------------------------------------------------------------------------- #
# Required-parameter enforcement (green — handled by the decorator)            #
# --------------------------------------------------------------------------- #


def test_missing_target_raises_value_error():
    """Omitting the required target parameter is a ValueError (decorator guard)."""
    config = ServiceConfig(parameters={"database_connection_name": "POSTGRES"})
    with pytest.raises(ValueError):
        _run(config)


def test_missing_connection_raises_value_error():
    """Omitting the required connection parameter is a ValueError (decorator guard)."""
    config = ServiceConfig(parameters={"target": "salesforce.Opportunity.is_won"})
    with pytest.raises(ValueError):
        _run(config)


# --------------------------------------------------------------------------- #
# Cheap input validation — must precede any DB connection (RED until built)    #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "bad_target",
    [
        "Opportunity",  # missing schema + column
        "salesforce.Opportunity",  # missing column
        "salesforce.Opportunity.is_won.extra",  # too many segments
        "",  # empty
    ],
)
def test_malformed_target_raises_value_error(bad_target):
    """target must be 'schema.table.column'; malformed values fail fast (no DB call)."""
    config = ServiceConfig(
        parameters={"target": bad_target, "database_connection_name": "POSTGRES"}
    )
    with pytest.raises(ValueError):
        _run(config)


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "TRUE; DROP TABLE salesforce.Opportunity",  # statement terminator + DDL
        "(SELECT 1)",  # subquery / not a scalar over t
        "t.Amount > 0 -- comment",  # SQL comment marker
        "DELETE FROM salesforce.Opportunity",  # DML
        "pg_sleep(10)::int",  # DoS via server-side function
        "pg_read_file('/etc/passwd')",  # filesystem read
        "COPY t TO PROGRAM 'x'",  # COPY
        "avg(t.Amount)",  # aggregate (invalid in an ungrouped grain SELECT)
        "COUNT(*)",  # aggregate, case-insensitive
        "sum(t.x) OVER (PARTITION BY t.y)",  # window function
        "row_number() OVER ()",  # window function
    ],
)
def test_target_expression_rejects_unsafe_sql(unsafe_expr):
    """target_expression is the only raw-SQL surface; unsafe input is rejected pre-DB."""
    config = ServiceConfig(
        parameters={
            "target": "salesforce.Opportunity.is_won",
            "database_connection_name": "POSTGRES",
            "target_expression": unsafe_expr,
        }
    )
    with pytest.raises(ValueError):
        _run(config)


@pytest.mark.parametrize(
    "safe_expr",
    [
        "CASE WHEN t.\"IsWon\" = '1' THEN TRUE ELSE FALSE END",
        "COALESCE(t.amount, 0) > 1000",  # non-aggregate function is fine
        "LOWER(t.stage_name) = 'closed won'",  # 'won' substring must not trip a keyword
        "t.discount_pct * 100",  # 'count' inside 'discount' must not match \\bcount\\(
        "t.status = 'select'",  # blocked keyword inside a string literal is data, not SQL
        "t.note = 'please count(*) the rows'",  # aggregate-looking text in a literal is fine
        "t.comment = 'drop; delete -- everything'",  # terminators inside a literal are data
        "t.label = 'it''s closed'",  # doubled-quote escape inside the literal
    ],
)
def test_target_expression_accepts_safe_scalar(safe_expr):
    """Benign single scalar expressions pass validation (no false positives)."""
    cdfs._validate_target_expression(safe_expr)  # must not raise


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "t.x = 'ok'; DROP TABLE y",  # terminator + DDL *outside* the string still caught
        "t.x = 'ok' -- trailing comment",  # comment outside the string still caught
        "t.x = 'ok' OR avg(t.y) > 0",  # aggregate outside the string still caught
    ],
)
def test_target_expression_still_rejects_unsafe_outside_string_literals(unsafe_expr):
    """Blanking string literals must not let real unsafe SQL outside quotes slip through."""
    with pytest.raises(ValueError):
        cdfs._validate_target_expression(unsafe_expr)


def test_bad_grain_filter_operator_raises_value_error():
    """An unsupported filter_operator fails fast (pre-DB) with a clear ValueError."""
    config = ServiceConfig(
        parameters={
            "target": "salesforce.Opportunity.is_won",
            "database_connection_name": "POSTGRES",
            "grain_filter_list": [
                {
                    "filter_column_name": "Type",
                    "filter_operator": "==",  # not a supported operator
                    "filter_column_value": "New Business",
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="filter_operator"):
        _run(config)


# --------------------------------------------------------------------------- #
# Connection-type enforcement (Postgres-only)                                  #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("conn_type", ["salesforce", "hubspot", "marketo", "mysql"])
def test_non_postgres_connection_raises_value_error(monkeypatch, conn_type):
    """A non-Postgres connection is rejected (relies on information_schema FKs)."""
    _set_secret(monkeypatch, "NON_PG", conn_type)
    config = ServiceConfig(
        parameters={
            "target": "salesforce.Opportunity.is_won",
            "database_connection_name": "NON_PG",
        }
    )
    with pytest.raises(ValueError, match="PostgreSQL"):
        _run(config)


@pytest.mark.parametrize("conn_type", ["postgres"])
def test_postgres_connection_passes_type_check(monkeypatch, conn_type):
    """Postgres-family connections pass the type gate and proceed to the DB step."""
    _set_secret(monkeypatch, "PG_OK", conn_type)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("reached DB step")

    # Stub the blocking DB work so we only exercise the gate (no real connection).
    monkeypatch.setattr(cdfs, "_synthesize", _boom)
    config = ServiceConfig(
        parameters={
            "target": "salesforce.Opportunity.is_won",
            "database_connection_name": "PG_OK",
        }
    )
    # Gate passes -> execution reaches the (stubbed) grain-resolution DB step.
    with pytest.raises(RuntimeError, match="reached DB step"):
        _run(config)


# --------------------------------------------------------------------------- #
# Grain detection (pure — operates on an in-memory Catalog)                    #
# --------------------------------------------------------------------------- #


def test_detect_grain_single_column_pk():
    """The grain is the target table's PK; the column part is the label."""
    grain = _detect_grain(_sample_catalog(), "sf.opportunity.is_won")
    assert grain.schema == "sf"
    assert grain.table == "opportunity"
    assert grain.primary_key_columns == ("id",)
    assert grain.target_column == "is_won"


def test_detect_grain_composite_pk():
    """A composite primary key yields the full ordered key tuple."""
    grain = _detect_grain(_sample_catalog(), "sf.account_contact.some_label")
    assert grain.primary_key_columns == ("account_id", "contact_id")


def test_detect_grain_label_column_need_not_exist():
    """The label column is not validated here (may come from target_expression)."""
    grain = _detect_grain(_sample_catalog(), "sf.account.computed_flag")
    assert grain.primary_key_columns == ("id",)
    assert grain.target_column == "computed_flag"


@pytest.mark.parametrize(
    "bad_target", ["opportunity", "sf.opportunity", "a.b.c.d", "", "sf..is_won"]
)
def test_detect_grain_malformed_target_raises(bad_target):
    """A target that is not 'schema.table.column' is a ValueError."""
    with pytest.raises(ValueError, match="schema.table.column"):
        _detect_grain(_sample_catalog(), bad_target)


def test_detect_grain_unknown_table_raises():
    """A target table absent from the catalog is a ValueError."""
    with pytest.raises(ValueError, match="not found"):
        _detect_grain(_sample_catalog(), "sf.ghost.is_won")


def test_detect_grain_table_without_pk_raises():
    """A target table with no detectable primary key is a ValueError."""
    with pytest.raises(ValueError, match="no detectable primary key"):
        _detect_grain(_sample_catalog(), "sf.no_pk_view.is_won")


# --------------------------------------------------------------------------- #
# Relationship traversal (pure — PKs + FKs over an in-memory Catalog)          #
# --------------------------------------------------------------------------- #


def _fk(name, from_table, from_col, to_table, to_col):
    """Build a single-column ForeignKey in the 'sf' schema."""
    return ForeignKey(
        constraint_schema="sf",
        constraint_name=name,
        from_schema="sf",
        from_table=from_table,
        from_columns=(from_col,),
        to_schema="sf",
        to_table=to_table,
        to_columns=(to_col,),
    )


def _rel_catalog() -> Catalog:
    """Catalog for traversal tests (only PKs + FKs matter here).

    opportunity --(fk)--> account <--(fk)-- contact
         ^                                (child of account, hop 2 from opportunity)
         |
      activity (child of opportunity, hop 1)

    Plus a non-PK-referencing FK (excluded) and a disconnected island (unreachable).
    """
    return Catalog(
        columns={},
        primary_keys={
            ("sf", "account"): ["id"],
            ("sf", "opportunity"): ["id"],
            ("sf", "activity"): ["id"],
            ("sf", "contact"): ["id"],
            ("sf", "island"): ["id"],
            ("sf", "island2"): ["id"],
            ("sf", "bad_ref"): ["id"],
        },
        foreign_keys=[
            _fk("opp_acct", "opportunity", "account_id", "account", "id"),
            _fk("act_opp", "activity", "opportunity_id", "opportunity", "id"),
            _fk("con_acct", "contact", "account_id", "account", "id"),
            # references a NON-PK column of account -> must be excluded
            _fk("bad", "bad_ref", "acct_industry", "account", "industry"),
            # disconnected from the grain's component -> unreachable
            _fk("island_fk", "island", "other_id", "island2", "id"),
        ],
    )


_OPP_GRAIN = Grain(
    schema="sf",
    table="opportunity",
    primary_key_columns=("id",),
    target_column="is_won",
)


def test_build_relationships_depth_2():
    """Parent, child, and bridge (parent's child) edges within the grain's graph."""
    rels = _build_relationships(_rel_catalog(), _OPP_GRAIN, max_depth=2)
    summary = {(r.kind, r.related_table, r.hops) for r in rels}
    assert summary == {
        ("parent", "account", 1),
        ("child", "activity", 1),
        ("child", "contact", 2),
    }


def test_build_relationships_join_columns_oriented():
    """anchor_columns/related_columns describe the join for each direction."""
    rels = _build_relationships(_rel_catalog(), _OPP_GRAIN, max_depth=2)
    parent = next(r for r in rels if r.related_table == "account")
    assert parent.anchor_table == "opportunity"
    assert parent.anchor_columns == ("account_id",)
    assert parent.related_columns == ("id",)

    bridge = next(r for r in rels if r.related_table == "contact")
    assert bridge.kind == "child"
    assert bridge.anchor_table == "account"  # hangs off the parent, not the grain
    assert bridge.anchor_columns == ("id",)
    assert bridge.related_columns == ("account_id",)


def test_build_relationships_depth_1_excludes_bridge():
    """max_depth=1 keeps only directly attached parents/children."""
    rels = _build_relationships(_rel_catalog(), _OPP_GRAIN, max_depth=1)
    assert {(r.kind, r.related_table) for r in rels} == {
        ("parent", "account"),
        ("child", "activity"),
    }


def test_build_relationships_excludes_non_pk_and_unreachable():
    """FKs onto non-PK columns and disconnected tables never appear."""
    tables = {
        r.related_table for r in _build_relationships(_rel_catalog(), _OPP_GRAIN, 3)
    }
    assert "bad_ref" not in tables  # references account.industry (not a PK)
    assert "island" not in tables and "island2" not in tables  # unreachable


def test_build_relationships_crosses_schemas():
    """Traversal follows a cross-schema FK (e.g. eloqua -> salesforce bridge)."""
    catalog = Catalog(
        columns={},
        primary_keys={
            ("salesforce", "account"): ["id"],
            ("salesforce", "opportunity"): ["id"],
            ("eloqua", "activity"): ["id"],
        },
        foreign_keys=[
            ForeignKey(
                "salesforce",
                "opp_acct",
                "salesforce",
                "opportunity",
                ("account_id",),
                "salesforce",
                "account",
                ("id",),
            ),
            # cross-system bridge: eloqua.activity -> salesforce.account
            ForeignKey(
                "eloqua",
                "act_acct",
                "eloqua",
                "activity",
                ("sf_account_id",),
                "salesforce",
                "account",
                ("id",),
            ),
        ],
    )
    grain = Grain("salesforce", "opportunity", ("id",), "is_won")
    rels = _build_relationships(catalog, grain, max_depth=2)
    bridge = next(r for r in rels if r.related_table == "activity")
    assert bridge.related_schema == "eloqua"
    assert bridge.kind == "child"
    assert bridge.anchor_schema == "salesforce"
    assert bridge.anchor_table == "account"
    assert bridge.hops == 2


def test_build_relationships_multiple_fks_to_same_table():
    """Two FK edges to the same table (owner/creator -> user) both survive, with distinct names."""
    catalog = Catalog(
        columns={},
        primary_keys={("sf", "opportunity"): ["id"], ("sf", "user"): ["id"]},
        foreign_keys=[
            ForeignKey(
                "sf",
                "opp_owner",
                "sf",
                "opportunity",
                ("owner_id",),
                "sf",
                "user",
                ("id",),
            ),
            ForeignKey(
                "sf",
                "opp_creator",
                "sf",
                "opportunity",
                ("created_by_id",),
                "sf",
                "user",
                ("id",),
            ),
        ],
    )
    grain = Grain("sf", "opportunity", ("id",), "is_won")
    rels = _build_relationships(catalog, grain, max_depth=2)
    user_rels = [r for r in rels if r.related_table == "user"]
    assert len(user_rels) == 2  # both roles kept, not collapsed to one
    assert all(r.kind == "parent" and r.hops == 1 for r in user_rels)
    names = {r.name for r in user_rels}
    assert len(names) == 2  # distinct feature-name prefixes
    assert any("owner_id" in n for n in names)
    assert any("created_by_id" in n for n in names)


# --------------------------------------------------------------------------- #
# Dtype -> primitive routing (crash-safety for exotic/time columns)            #
# --------------------------------------------------------------------------- #


def test_recency_only_for_date_and_timestamp_not_bare_time():
    """recency casts to Date; bare ``time`` can't cast to date, so it must not route there."""
    assert "recency" in cdfs._dtype_primitives(
        "date", cdfs.DEFAULT_AGGREGATION_PRIMITIVES
    )
    assert "recency" in cdfs._dtype_primitives(
        "timestamp without time zone", cdfs.DEFAULT_AGGREGATION_PRIMITIVES
    )
    # bare time -> nunique, never recency
    prims = cdfs._dtype_primitives(
        "time without time zone", cdfs.DEFAULT_AGGREGATION_PRIMITIVES
    )
    assert "recency" not in prims
    assert prims == ["nunique"]


@pytest.mark.parametrize("dtype", ["json", "xml", "point", "USER-DEFINED", "bytea"])
def test_exotic_dtypes_route_to_nunique(dtype):
    """Unknown/exotic dtypes fall to nunique (made operator-safe by the text cast)."""
    assert cdfs._dtype_primitives(dtype, ["nunique"]) == ["nunique"]


def test_nunique_casts_to_text_for_operator_safety():
    """nunique compiles to COUNT(DISTINCT col::text) so json/xml/geometric don't crash."""
    sql = cdfs._compile_postgres(select(cdfs._agg_expression("nunique", column("c"))))
    lowered = sql.lower()
    assert "count(distinct" in lowered
    assert "cast(c as text)" in lowered or "c::text" in lowered


# --------------------------------------------------------------------------- #
# Assembly-fold bookkeeping (observability of skipped relationships)           #
# --------------------------------------------------------------------------- #


def test_unanchored_relationship_is_counted_not_silent():
    """A relationship whose anchor isn't materialized is counted in skipped_unanchored."""
    grain_cte = select(column("id")).cte("grain")
    state = cdfs._AssemblyState(
        from_obj=grain_cte,
        handles={},  # anchor is deliberately absent
        select_cols=(),
        provenance=(),
        feature_total=0,
        capped_tables=frozenset(),
        relationships_used=(),
        dropped_relationships=0,
        skipped_unanchored=0,
    )
    ctx = cdfs._RenderContext(
        catalog=Catalog(columns={}, primary_keys={}, foreign_keys=[]),
        drop_columns=frozenset(),
        pruned={},
        max_cols=50,
        primitives=["count"],
    )
    rel = Relationship(
        kind="child",
        anchor_schema="sf",
        anchor_table="missing",
        anchor_columns=("id",),
        related_schema="sf",
        related_table="child",
        related_columns=("parent_id",),
        hops=2,
        name="child",
    )
    result = cdfs._apply_relationship(state, (0, rel), ctx)
    assert result.skipped_unanchored == 1
    assert result.relationships_used == ()  # nothing was actually joined
    assert state.skipped_unanchored == 0  # original state is untouched (immutable)


# --------------------------------------------------------------------------- #
# Metadata pass-through (workflow metadata survives the tool)                   #
# --------------------------------------------------------------------------- #


def test_return_preserves_input_metadata(monkeypatch):
    """The returned ServiceMessage passes through msg.metadata (workflow propagation)."""
    _set_secret(monkeypatch, "PG_OK", "postgres")

    def _fake_synthesize(*_args, **_kwargs):
        return cdfs._SynthesisResult(
            grain=Grain("sf", "opportunity", ("id",), "is_won"),
            output=pd.DataFrame({"id": [1]}),
            provenance=[],
            relationships_used=[],
        )

    monkeypatch.setattr(cdfs, "_synthesize", _fake_synthesize)
    config = ServiceConfig(
        parameters={
            "target": "sf.opportunity.is_won",
            "database_connection_name": "PG_OK",
        }
    )
    msg = ServiceMessage(metadata={"custom_key": "keep-me"})
    out = _run(config, msg)
    assert set(out.data) == {"output", "provenance", "feature_map"}
    assert out.metadata.get("custom_key") == "keep-me"


# --------------------------------------------------------------------------- #
# feature_map output — source address split into a keyed dimension table       #
# --------------------------------------------------------------------------- #


def test_feature_map_splits_source_into_parts():
    """_feature_map explodes schema.table.column and renames primitive -> calculation."""
    provenance = [
        {
            "feature": "StageName",
            "source": "sf.opportunity.StageName",
            "primitive": "direct",
            "hops": 0,
        },
        {
            "feature": "contact__count",
            "source": "sf.contact.*",
            "primitive": "count",
            "hops": 2,
        },
        {
            "feature": "contact__City__nunique",
            "source": "sf.contact.City",
            "primitive": "nunique",
            "hops": 2,
        },
    ]
    fm = cdfs._feature_map(provenance)
    assert list(fm.columns) == ["name_key", "schema", "table", "column", "calculation"]
    assert len(fm) == len(provenance)  # 1:1 with provenance
    by_key = fm.set_index("name_key")
    # whole-table count -> column '*', calculation 'count'
    assert by_key.loc["contact__count", "table"] == "contact"
    assert by_key.loc["contact__count", "column"] == "*"
    assert by_key.loc["contact__count", "calculation"] == "count"
    # a plain column -> schema/table/column split, calculation carries the primitive
    row = by_key.loc["contact__City__nunique"]
    assert (row["schema"], row["table"], row["column"]) == ("sf", "contact", "City")
    assert row["calculation"] == "nunique"


def test_feature_map_empty_provenance_has_columns():
    """An empty run still yields the schema (columns present, zero rows)."""
    fm = cdfs._feature_map([])
    assert list(fm.columns) == ["name_key", "schema", "table", "column", "calculation"]
    assert len(fm) == 0


def test_feature_map_keeps_dotted_column_name_intact():
    """A column name containing a dot stays whole in `column` (schema/table are simple)."""
    fm = cdfs._feature_map(
        [
            {
                "feature": "f",
                "source": "sf.tbl.weird.col",
                "primitive": "direct",
                "hops": 0,
            }
        ]
    )
    row = fm.iloc[0]
    assert (row["schema"], row["table"], row["column"]) == ("sf", "tbl", "weird.col")


# --------------------------------------------------------------------------- #
# grain_filter_list — LIKE/ILIKE contains-style wrapping (retrieve parity)      #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("op", ["LIKE", "ILIKE"])
def test_like_operators_wrap_value_contains_style(op):
    """LIKE/ILIKE wrap the value in %...% (matching retrieve_database_data)."""
    t = table("grain", column("name"))
    cond = cdfs._filter_conditions(
        t,
        [
            {
                "filter_column_name": "name",
                "filter_operator": op,
                "filter_column_value": "acme",
            }
        ],
    )
    sql = cdfs._compile_postgres(select(t.c.name).where(cond))
    assert "'%acme%'" in sql
    assert op.lower() in sql.lower()


def test_equality_operator_does_not_wrap_value():
    """Non-LIKE operators pass the value through unchanged (no % wrapping)."""
    t = table("grain", column("name"))
    cond = cdfs._filter_conditions(
        t,
        [
            {
                "filter_column_name": "name",
                "filter_operator": "=",
                "filter_column_value": "acme",
            }
        ],
    )
    sql = cdfs._compile_postgres(select(t.c.name).where(cond))
    assert "'acme'" in sql
    assert "%acme%" not in sql


# --------------------------------------------------------------------------- #
# _render_child cap flag — only true when the budget/cap actually truncates     #
# --------------------------------------------------------------------------- #


def test_render_child_not_capped_when_dtype_has_no_applicable_primitive():
    """A candidate that emits nothing (its dtype has no requested primitive) is not 'capped'."""
    anchor = select(column("id")).cte("grain")
    catalog = Catalog(
        columns={
            ("sf", "act"): [
                Column("id", "integer", False),
                Column("grain_id", "integer", False),
                Column("note", "text", True),
                Column("memo", "text", True),
            ]
        },
        primary_keys={("sf", "act"): ["id"]},
        foreign_keys=[],
    )
    # only 'sum' requested -> text columns route to nunique, which isn't requested -> emit []
    ctx = cdfs._RenderContext(
        catalog=catalog,
        drop_columns=frozenset(),
        pruned={},
        max_cols=50,
        primitives=["sum"],
    )
    rel = Relationship(
        kind="child",
        anchor_schema="sf",
        anchor_table="grain",
        anchor_columns=("id",),
        related_schema="sf",
        related_table="act",
        related_columns=("grain_id",),
        hops=1,
        name="act",
    )
    render = cdfs._render_child(rel, anchor, 0, ctx, remaining=100)
    assert (
        render.columns == ()
    )  # nothing emitted (sum n/a to text, count not requested)
    assert render.capped is False  # all candidates processed; not truncated by the cap


def test_render_child_capped_when_max_cols_truncates():
    """When max_cols genuinely truncates remaining candidates, capped is True."""
    anchor = select(column("id")).cte("grain")
    catalog = Catalog(
        columns={
            ("sf", "act"): [
                Column("id", "integer", False),
                Column("grain_id", "integer", False),
                Column("a", "text", True),
                Column("b", "text", True),
                Column("c", "text", True),
            ]
        },
        primary_keys={("sf", "act"): ["id"]},
        foreign_keys=[],
    )
    ctx = cdfs._RenderContext(
        catalog=catalog,
        drop_columns=frozenset(),
        pruned={},
        max_cols=1,  # only one of a/b/c fits
        primitives=["nunique"],
    )
    rel = Relationship(
        kind="child",
        anchor_schema="sf",
        anchor_table="grain",
        anchor_columns=("id",),
        related_schema="sf",
        related_table="act",
        related_columns=("grain_id",),
        hops=1,
        name="act",
    )
    render = cdfs._render_child(rel, anchor, 0, ctx, remaining=100)
    assert len(render.columns) == 1  # capped to a single column
    assert render.capped is True


# --------------------------------------------------------------------------- #
# Input hygiene — target stripping, None-only coalescing, type validation      #
# --------------------------------------------------------------------------- #


def test_parse_target_strips_incidental_whitespace():
    """Segments are stripped so ' sf . t . c ' doesn't leak spaces into catalog lookups."""
    assert cdfs._parse_target(" sf . opportunity . is_won ") == (
        "sf",
        "opportunity",
        "is_won",
    )


@pytest.mark.parametrize("value,expected", [(None, []), ([], []), (["a"], ["a"])])
def test_none_to_empty_list_coalesces_only_none(value, expected):
    """None -> []; a real (possibly empty) list passes through unchanged."""
    assert cdfs._none_to_empty_list(value) == expected


@pytest.mark.parametrize("bad", ["", 0, {"x": 1}])
def test_none_to_empty_list_passes_through_non_none(bad):
    """Falsey-but-not-None values are NOT coalesced (left for validation to reject)."""
    assert cdfs._none_to_empty_list(bad) is bad


def test_invalid_grain_filter_list_type_rejected():
    """A non-list grain_filter_list (e.g. '') fails validation instead of silently emptying."""
    config = ServiceConfig(
        parameters={
            "target": "sf.t.c",
            "database_connection_name": "POSTGRES",
            "grain_filter_list": "",  # falsey but invalid — must not be treated as []
        }
    )
    with pytest.raises(ValueError):
        _run(config)


def test_invalid_drop_columns_type_rejected():
    """A non-list drop_columns (e.g. 0) fails validation before any DB work."""
    config = ServiceConfig(
        parameters={
            "target": "sf.t.c",
            "database_connection_name": "POSTGRES",
            "drop_columns": 0,  # falsey but invalid
        }
    )
    with pytest.raises(ValueError):
        _run(config)


def test_build_relationships_handles_self_referential_fk():
    """A self-referential FK (manager_id -> id) is indexed once and yields no self-relation."""
    catalog = Catalog(
        columns={
            ("sf", "employee"): [
                Column("id", "integer", False),
                Column("manager_id", "integer", True),
                Column("name", "text", True),
            ]
        },
        primary_keys={("sf", "employee"): ["id"]},
        foreign_keys=[
            ForeignKey(
                constraint_schema="sf",
                constraint_name="employee_manager_fk",
                from_schema="sf",
                from_table="employee",
                from_columns=("manager_id",),
                to_schema="sf",
                to_table="employee",
                to_columns=("id",),
            )
        ],
    )
    grain = _detect_grain(catalog, "sf.employee.name")
    rels = _build_relationships(catalog, grain, max_depth=2)
    assert rels == []  # a table can't be its own parent/child — no relationships
