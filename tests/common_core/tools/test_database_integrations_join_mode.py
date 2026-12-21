"""Unit tests for join-mode combine in retrieve_database_data's multi-row path.

The multi-row path (``dataframe_sql_query_column_name``) normally combines each
query's result by UNION (row-wise concat). When ``database_join_keys_list`` is
provided, results are instead combined by OUTER JOIN on those keys — the mechanism
used to reconstruct a wide table pulled in disjoint column batches.

These tests exercise the combine logic directly against the helper
``_execute_multi_row_select_queries`` (mocking the per-query execution so no
database is required), plus one end-to-end plumbing test that the tool passes the
``database_join_keys_list`` parameter through to the helper.
"""

# Standard Library
from unittest.mock import MagicMock, patch

# Third Party
import pandas as pd
import pytest

# Local Source
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools import tools
from common_core.tools.database_integrations import _execute_multi_row_select_queries

_MODULE = "common_core.tools.database_integrations"


def _success(df: pd.DataFrame, record_id: int = 0) -> tuple:
    """Build a (result_df, status) tuple as _execute_single_select_query returns."""
    return df, {
        "record_id": record_id,
        "sql_query": "q",
        "status": "success",
    }


def _run_join(result_frames, join_keys, ignore_errors=False, **kwargs):
    """Run the helper over N canned per-query result frames in join mode."""
    input_df = pd.DataFrame({"sql": [f"SELECT {i}" for i in range(len(result_frames))]})
    with patch(
        f"{_MODULE}._execute_single_select_query",
        side_effect=[_success(df, i) for i, df in enumerate(result_frames)],
    ):
        return _execute_multi_row_select_queries(
            connection=MagicMock(),
            input_df=input_df,
            sql_query_column="sql",
            ignore_errors=ignore_errors,
            database_connection_name="TEST",
            join_keys=join_keys,
            **kwargs,
        )


def test_join_mode_outer_joins_disjoint_batches_on_key():
    """Two batches sharing the key but with different columns are joined into one wide row set."""
    batch_a = pd.DataFrame({"Id": [1, 2, 3], "name": ["a", "b", "c"]})
    batch_b = pd.DataFrame({"Id": [1, 2, 3], "email": ["x", "y", "z"]})

    combined, status = _run_join([batch_a, batch_b], join_keys=["Id"])

    # One row per Id, all columns merged side-by-side, no _x/_y suffixes.
    assert sorted(combined.columns) == ["Id", "email", "name"]
    assert len(combined) == 3
    assert combined.sort_values("Id")["name"].tolist() == ["a", "b", "c"]
    assert combined.sort_values("Id")["email"].tolist() == ["x", "y", "z"]
    # No record_id column is added in join mode.
    assert "record_id" not in combined.columns
    assert (status["status"] == "success").all()


def test_join_mode_composite_keys():
    """Join works on a composite (multi-column) key."""
    batch_a = pd.DataFrame({"Id": [1, 1], "region": ["us", "eu"], "name": ["a", "b"]})
    batch_b = pd.DataFrame({"Id": [1, 1], "region": ["us", "eu"], "email": ["x", "y"]})

    combined, _ = _run_join([batch_a, batch_b], join_keys=["Id", "region"])

    assert sorted(combined.columns) == ["Id", "email", "name", "region"]
    assert len(combined) == 2
    us = combined[(combined["Id"] == 1) & (combined["region"] == "us")].iloc[0]
    assert us["name"] == "a" and us["email"] == "x"


def test_join_mode_outer_join_keeps_rows_present_in_only_one_batch():
    """Row drift between batches is preserved (outer join, not inner) with nulls."""
    batch_a = pd.DataFrame({"Id": [1, 2], "name": ["a", "b"]})
    batch_b = pd.DataFrame({"Id": [1, 3], "email": ["x", "z"]})

    combined, _ = _run_join([batch_a, batch_b], join_keys=["Id"])

    assert set(combined["Id"].tolist()) == {1, 2, 3}
    # Id 2 only in batch_a -> email null; Id 3 only in batch_b -> name null.
    row2 = combined[combined["Id"] == 2].iloc[0]
    row3 = combined[combined["Id"] == 3].iloc[0]
    assert row2["name"] == "b" and pd.isna(row2["email"])
    assert pd.isna(row3["name"]) and row3["email"] == "z"


def test_join_mode_single_batch_returns_that_frame():
    """A single query in join mode returns its frame unchanged (no record_id)."""
    only = pd.DataFrame({"Id": [1, 2], "name": ["a", "b"]})

    combined, _ = _run_join([only], join_keys=["Id"])

    assert sorted(combined.columns) == ["Id", "name"]
    assert len(combined) == 2


def test_join_mode_missing_key_raises_when_not_ignoring_errors():
    """A batch result lacking a join key is a hard error unless errors are ignored."""
    batch_a = pd.DataFrame({"Id": [1], "name": ["a"]})
    batch_b = pd.DataFrame({"email": ["x"]})  # no Id

    with pytest.raises(ValueError, match="missing join key"):
        _run_join([batch_a, batch_b], join_keys=["Id"], ignore_errors=False)


def test_join_mode_missing_key_skipped_when_ignoring_errors():
    """With ignore_errors, a key-less batch is skipped and recorded in status."""
    batch_a = pd.DataFrame({"Id": [1], "name": ["a"]})
    batch_b = pd.DataFrame({"email": ["x"]})  # no Id

    combined, status = _run_join(
        [batch_a, batch_b], join_keys=["Id"], ignore_errors=True
    )

    # Only the valid batch survives.
    assert sorted(combined.columns) == ["Id", "name"]
    assert len(combined) == 1
    assert (status["status"] == "error").sum() == 1


def test_join_mode_repeated_non_key_column_raises():
    """Overlapping non-key columns across batches are rejected (would cause merge suffixes)."""
    batch_a = pd.DataFrame({"Id": [1], "name": ["a"]})
    batch_b = pd.DataFrame({"Id": [1], "name": ["dup"]})  # 'name' repeated

    with pytest.raises(ValueError, match="repeats non-key column"):
        _run_join([batch_a, batch_b], join_keys=["Id"], ignore_errors=False)


def test_join_mode_repeated_non_key_column_skipped_when_ignoring_errors():
    """With ignore_errors, the offending overlapping batch is skipped."""
    batch_a = pd.DataFrame({"Id": [1], "name": ["a"]})
    batch_b = pd.DataFrame({"Id": [1], "name": ["dup"]})

    combined, status = _run_join(
        [batch_a, batch_b], join_keys=["Id"], ignore_errors=True
    )

    assert combined["name"].tolist() == ["a"]
    assert (status["status"] == "error").sum() == 1


def test_join_mode_ignores_record_id_column():
    """Join mode never adds a record_id column, even if a record_id_column is configured."""
    batch_a = pd.DataFrame({"Id": [1], "name": ["a"]})
    batch_b = pd.DataFrame({"Id": [1], "email": ["x"]})

    combined, _ = _run_join(
        [batch_a, batch_b],
        join_keys=["Id"],
        record_id_column="Id",
        add_record_id_to_output=True,
    )

    assert "record_id" not in combined.columns


def test_union_mode_unchanged_without_join_keys():
    """Regression: with no join_keys the multi-row path still unions (concats) results."""
    batch_a = pd.DataFrame({"Id": [1, 2], "name": ["a", "b"]})
    batch_b = pd.DataFrame({"Id": [3, 4], "name": ["c", "d"]})

    combined, _ = _run_join([batch_a, batch_b], join_keys=None)

    assert combined["Id"].tolist() == [1, 2, 3, 4]
    assert combined["name"].tolist() == ["a", "b", "c", "d"]


def test_no_successful_results_returns_empty_frame():
    """When every batch fails (ignored), the combined frame is empty regardless of mode."""
    batch_bad = pd.DataFrame({"email": ["x"]})  # missing Id

    combined, status = _run_join([batch_bad], join_keys=["Id"], ignore_errors=True)

    assert combined.empty
    assert (status["status"] == "error").sum() == 1


def test_tool_passes_join_keys_parameter_through_to_helper():
    """End-to-end plumbing: database_join_keys_list reaches the multi-row helper as join_keys."""
    input_df = pd.DataFrame({"sql": ["SELECT 1", "SELECT 2"]})
    msg = ServiceMessage(data={"input": ServiceData(uri="", dataframe=input_df)})
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "database_connection_name": "TEST",
            "dataframe_sql_query_column_name": "sql",
            "database_join_keys_list": ["Id"],
        },
    )

    with (
        patch(
            f"{_MODULE}.secret_fetcher_base64decode",
            return_value='{"type": "postgres"}',
        ),
        patch(f"{_MODULE}.database_connection_manager") as mock_cm,
        patch(
            f"{_MODULE}._execute_multi_row_select_queries",
            return_value=(pd.DataFrame({"Id": [1]}), pd.DataFrame()),
        ) as mock_multi,
    ):
        mock_cm.return_value.__enter__.return_value = MagicMock()
        tools["retrieve_database_data"](msg, config)

    assert mock_multi.call_count == 1
    assert mock_multi.call_args.kwargs["join_keys"] == ["Id"]
