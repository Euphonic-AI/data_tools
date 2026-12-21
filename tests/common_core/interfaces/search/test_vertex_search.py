"""Unit tests for Vertex AI Search client functions."""

from unittest.mock import MagicMock, patch

import pytest

from common_core.interfaces.search.vertex_search import (
    SearchResult,
    _extract_content,
    _extract_metadata,
    _extract_relevance_score,
    search_datastore,
)


# ---------------------------------------------------------------------------
# _extract_content
# ---------------------------------------------------------------------------


class TestExtractContent:
    """Tests for _extract_content helper."""

    def test_extractive_answers_preferred(self):
        doc = MagicMock()
        doc.derived_struct_data = {
            "extractive_answers": [{"content": "answer1"}, {"content": "answer2"}],
            "snippets": [{"snippet": "should not appear"}],
        }
        doc.content = None
        assert _extract_content(doc) == "answer1\n\nanswer2"

    def test_snippets_fallback(self):
        doc = MagicMock()
        doc.derived_struct_data = {
            "extractive_answers": [],
            "snippets": [{"snippet": "snippet1"}, {"snippet": "snippet2"}],
        }
        doc.content = None
        assert _extract_content(doc) == "snippet1\n\nsnippet2"

    def test_raw_bytes_fallback(self):
        doc = MagicMock()
        doc.derived_struct_data = None
        content_mock = MagicMock()
        content_mock.raw_bytes = b"raw content here"
        doc.content = content_mock
        assert _extract_content(doc) == "raw content here"

    def test_empty_when_nothing_available(self):
        doc = MagicMock()
        doc.derived_struct_data = None
        doc.content = None
        assert _extract_content(doc) == ""

    def test_empty_when_content_has_no_raw_bytes(self):
        doc = MagicMock()
        doc.derived_struct_data = None
        content_mock = MagicMock()
        content_mock.raw_bytes = None
        doc.content = content_mock
        assert _extract_content(doc) == ""

    def test_skips_empty_extractive_answers(self):
        doc = MagicMock()
        doc.derived_struct_data = {
            "extractive_answers": [{"content": ""}, {"content": "real answer"}],
        }
        doc.content = None
        assert _extract_content(doc) == "real answer"

    def test_skips_empty_snippets(self):
        doc = MagicMock()
        doc.derived_struct_data = {
            "extractive_answers": [],
            "snippets": [{"snippet": ""}, {"snippet": "real snippet"}],
        }
        doc.content = None
        assert _extract_content(doc) == "real snippet"


# ---------------------------------------------------------------------------
# _extract_relevance_score
# ---------------------------------------------------------------------------


class TestExtractRelevanceScore:
    """Tests for _extract_relevance_score helper."""

    def test_semantic_similarity_score(self):
        result = MagicMock()
        result.rank_signals.semantic_similarity_score = 0.85
        result.model_scores = {}
        assert _extract_relevance_score(result) == 0.85

    def test_zero_score_is_preserved(self):
        """A legitimate 0.0 score should be returned, not treated as missing."""
        result = MagicMock()
        result.rank_signals.semantic_similarity_score = 0.0
        result.model_scores = {"model_a": MagicMock(values=[0.99])}
        assert _extract_relevance_score(result) == 0.0

    def test_falls_back_to_model_scores(self):
        result = MagicMock()
        result.rank_signals = None
        score_list = MagicMock()
        score_list.values = [0.72]
        result.model_scores = {"some_model": score_list}
        assert _extract_relevance_score(result) == 0.72

    def test_returns_zero_when_no_scores(self):
        result = MagicMock()
        result.rank_signals = None
        result.model_scores = {}
        assert _extract_relevance_score(result) == 0.0

    def test_none_semantic_score_falls_through(self):
        result = MagicMock()
        result.rank_signals.semantic_similarity_score = None
        score_list = MagicMock()
        score_list.values = [0.5]
        result.model_scores = {"m": score_list}
        assert _extract_relevance_score(result) == 0.5


# ---------------------------------------------------------------------------
# _extract_metadata
# ---------------------------------------------------------------------------


class TestExtractMetadata:
    """Tests for _extract_metadata helper."""

    def test_extracts_struct_data(self):
        doc = MagicMock()
        doc.struct_data = {"title": "My Doc", "author": "Alice"}
        meta = _extract_metadata(doc)
        assert meta == {"title": "My Doc", "author": "Alice"}

    def test_empty_when_no_struct_data(self):
        doc = MagicMock()
        doc.struct_data = None
        assert _extract_metadata(doc) == {}

    def test_values_coerced_to_string(self):
        doc = MagicMock()
        doc.struct_data = {"count": 42, "active": True}
        meta = _extract_metadata(doc)
        assert meta == {"count": "42", "active": "True"}


# ---------------------------------------------------------------------------
# search_datastore
# ---------------------------------------------------------------------------


class TestSearchDatastore:
    """Tests for search_datastore function."""

    def _make_mock_result(self, doc_id, content, score=0.8, metadata=None):
        """Create a mock Discovery Engine search result."""
        result = MagicMock()
        result.document.id = doc_id
        result.document.derived_struct_data = {
            "extractive_answers": [{"content": content}],
        }
        result.document.content = None
        result.document.struct_data = metadata or {}
        result.rank_signals.semantic_similarity_score = score
        result.model_scores = {}
        return result

    @patch("common_core.interfaces.search.vertex_search.discoveryengine")
    def test_returns_results(self, mock_de):
        mock_response = MagicMock()
        mock_response.results = [
            self._make_mock_result("doc1", "Content one", 0.9, {"title": "Doc 1"}),
            self._make_mock_result("doc2", "Content two", 0.7),
        ]
        mock_client = MagicMock()
        mock_client.search.return_value = mock_response
        mock_de.SearchServiceClient.return_value = mock_client

        results = search_datastore(
            serving_config="projects/p/locations/l/collections/c/engines/e/servingConfigs/default",
            query="test query",
            max_results=5,
        )

        assert len(results) == 2
        assert isinstance(results[0], SearchResult)
        assert results[0].document_id == "doc1"
        assert results[0].relevance_score == 0.9
        assert results[1].document_id == "doc2"

    @patch("common_core.interfaces.search.vertex_search.discoveryengine")
    def test_skips_empty_content(self, mock_de):
        empty_result = MagicMock()
        empty_result.document.id = "empty"
        empty_result.document.derived_struct_data = {"extractive_answers": []}
        empty_result.document.content = None

        mock_response = MagicMock()
        mock_response.results = [empty_result]
        mock_client = MagicMock()
        mock_client.search.return_value = mock_response
        mock_de.SearchServiceClient.return_value = mock_client

        results = search_datastore(
            serving_config="projects/p/locations/l/collections/c/engines/e/servingConfigs/default",
            query="test",
        )
        assert results == []

    @patch("common_core.interfaces.search.vertex_search.discoveryengine")
    def test_returns_empty_on_exception(self, mock_de):
        mock_de.SearchServiceClient.side_effect = Exception("connection failed")

        results = search_datastore(
            serving_config="projects/p/locations/l/collections/c/engines/e/servingConfigs/default",
            query="test",
        )
        assert results == []

    @patch("common_core.interfaces.search.vertex_search.discoveryengine")
    def test_passes_max_results_as_page_size(self, mock_de):
        mock_response = MagicMock()
        mock_response.results = []
        mock_client = MagicMock()
        mock_client.search.return_value = mock_response
        mock_de.SearchServiceClient.return_value = mock_client

        search_datastore(
            serving_config="projects/p/locations/l/collections/c/engines/e/servingConfigs/default",
            query="test",
            max_results=42,
        )

        # Verify SearchRequest was constructed with page_size=42
        mock_de.SearchRequest.assert_called_once()
        call_kwargs = mock_de.SearchRequest.call_args[1]
        assert call_kwargs["page_size"] == 42
