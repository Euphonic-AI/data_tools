"""Unit tests for retrieve_search_context tool."""

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.interfaces.search.vertex_search import SearchResult
from common_core.tools.search_context import (
    _build_citations_json,
    _format_retrieved_context,
    retrieve_search_context,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_result(doc_id="doc1", content="Some content", score=0.8, metadata=None):
    return SearchResult(
        document_id=doc_id,
        content=content,
        relevance_score=score,
        metadata=metadata or {},
    )


def _make_msg(df):
    return ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=df)},
    )


def _make_config(query_col="query", max_results=5):
    params = {
        "vertex_ai_search_serving_config": (
            "projects/p/locations/global/collections/default_collection"
            "/engines/e/servingConfigs/default"
        ),
        "dataframe_query_column_name": query_col,
        "search_max_results": max_results,
    }
    return ServiceConfig(input_sources={"input": "input"}, parameters=params)


# ---------------------------------------------------------------------------
# _format_retrieved_context
# ---------------------------------------------------------------------------


class TestFormatRetrievedContext:
    """Tests for _format_retrieved_context helper."""

    def test_formats_numbered_sources(self):
        results = [_make_result(content="First"), _make_result(content="Second")]
        text = _format_retrieved_context(results)
        assert "[Source 1] First" in text
        assert "[Source 2] Second" in text

    def test_empty_results(self):
        assert _format_retrieved_context([]) == ""


# ---------------------------------------------------------------------------
# _build_citations_json
# ---------------------------------------------------------------------------


class TestBuildCitationsJson:
    """Tests for _build_citations_json helper."""

    def test_builds_citation_array(self):
        results = [
            _make_result(
                doc_id="d1",
                content="x" * 600,
                score=0.9,
                metadata={"title": "Title 1", "author": "Alice"},
            ),
        ]
        citations = json.loads(_build_citations_json(results))

        assert len(citations) == 1
        c = citations[0]
        assert c["document_id"] == "d1"
        assert c["title"] == "Title 1"
        assert c["relevance_score"] == 0.9
        assert c["author"] == "Alice"
        assert len(c["snippet"]) == 500  # truncated

    def test_empty_results(self):
        assert _build_citations_json([]) == "[]"

    def test_missing_metadata_defaults_to_empty(self):
        results = [_make_result(metadata={})]
        citations = json.loads(_build_citations_json(results))
        assert citations[0]["title"] == ""
        assert citations[0]["author"] == ""
        assert citations[0]["conversation_id"] == ""


# ---------------------------------------------------------------------------
# retrieve_search_context (tool)
# ---------------------------------------------------------------------------


class TestRetrieveSearchContext:
    """Tests for the retrieve_search_context tool."""

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_basic_flow(self, mock_search):
        mock_search.return_value = [
            _make_result(doc_id="d1", content="Result one", score=0.9),
        ]
        df = pd.DataFrame({"query": ["what is X?"]})

        result = retrieve_search_context(_make_msg(df), _make_config())

        out_df = result.data["output"].dataframe
        assert "retrieved_context" in out_df.columns
        assert "citations" in out_df.columns
        assert "[Source 1] Result one" in out_df["retrieved_context"].iloc[0]

        citations = json.loads(out_df["citations"].iloc[0])
        assert citations[0]["document_id"] == "d1"

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_multiple_rows(self, mock_search):
        mock_search.side_effect = [
            [_make_result(doc_id="d1", content="Resp 1")],
            [_make_result(doc_id="d2", content="Resp 2")],
        ]
        df = pd.DataFrame({"query": ["q1", "q2"]})

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe
        assert len(out_df) == 2
        assert "d1" in out_df["citations"].iloc[0]
        assert "d2" in out_df["citations"].iloc[1]

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_empty_query_skipped(self, mock_search):
        df = pd.DataFrame({"query": ["", "real query"]})
        mock_search.return_value = [_make_result()]

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert out_df["retrieved_context"].iloc[0] == ""
        assert out_df["citations"].iloc[0] == "[]"
        mock_search.assert_called_once()  # only called for "real query"

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_na_query_skipped(self, mock_search):
        df = pd.DataFrame({"query": [pd.NA, "real query"]})
        mock_search.return_value = [_make_result()]

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert out_df["retrieved_context"].iloc[0] == ""
        mock_search.assert_called_once()

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_nan_query_skipped(self, mock_search):
        df = pd.DataFrame({"query": [float("nan"), "real query"]})
        mock_search.return_value = [_make_result()]

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert out_df["retrieved_context"].iloc[0] == ""
        mock_search.assert_called_once()

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_none_query_skipped(self, mock_search):
        df = pd.DataFrame({"query": [None, "real query"]})
        mock_search.return_value = [_make_result()]

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert out_df["retrieved_context"].iloc[0] == ""
        mock_search.assert_called_once()

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_search_exception_handled(self, mock_search):
        mock_search.side_effect = Exception("API error")
        df = pd.DataFrame({"query": ["test"]})

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert out_df["retrieved_context"].iloc[0] == ""
        assert out_df["citations"].iloc[0] == "[]"

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_max_results_coerced_to_int(self, mock_search):
        """search_max_results passed as string should be coerced to int."""
        mock_search.return_value = []
        df = pd.DataFrame({"query": ["test"]})

        config = _make_config(max_results="10")  # string, not int
        retrieve_search_context(_make_msg(df), config)

        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["max_results"] == 10
        assert isinstance(call_kwargs["max_results"], int)

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_max_results_negative_uses_default(self, mock_search):
        """Negative search_max_results should fall back to default."""
        mock_search.return_value = []
        df = pd.DataFrame({"query": ["test"]})

        config = _make_config(max_results=-5)
        retrieve_search_context(_make_msg(df), config)

        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["max_results"] == 20

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_max_results_invalid_string_uses_default(self, mock_search):
        """Non-numeric search_max_results should fall back to default."""
        mock_search.return_value = []
        df = pd.DataFrame({"query": ["test"]})

        config = _make_config(max_results="not_a_number")
        retrieve_search_context(_make_msg(df), config)

        call_kwargs = mock_search.call_args[1]
        assert call_kwargs["max_results"] == 20

    @patch("common_core.interfaces.search.vertex_search.search_datastore")
    def test_preserves_original_columns(self, mock_search):
        mock_search.return_value = [_make_result()]
        df = pd.DataFrame({"query": ["test"], "extra_col": [42]})

        result = retrieve_search_context(_make_msg(df), _make_config())
        out_df = result.data["output"].dataframe

        assert "extra_col" in out_df.columns
        assert out_df["extra_col"].iloc[0] == 42
