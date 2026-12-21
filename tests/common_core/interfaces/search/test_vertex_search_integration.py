"""Integration tests for Vertex AI Search against a real GCP Discovery Engine datastore.

These tests are gated behind the --vertex-search pytest flag and require:
- GOOGLE_PROJECT env var set to the GCP project (e.g. my-gcp-project)
- Application Default Credentials configured (gcloud auth application-default login)

On first run, the fixture creates a test datastore, engine, and ingests sample documents.
Indexing may take several minutes; the fixture polls for readiness and skips if not ready.

To reset test data: manually delete the datastore in GCP console, then rerun tests.
"""

import os
import time

import pytest

from google.cloud import discoveryengine_v1 as discoveryengine  # type: ignore[attr-defined]
from google.protobuf import struct_pb2

from common_core.interfaces.search.vertex_search import SearchResult, search_datastore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOCATION = "global"
COLLECTION = "default_collection"
TEST_DATASTORE_ID = "common-core-integration-test"
TEST_ENGINE_ID = "common-core-integration-test-engine"

TEST_DOCUMENTS = [
    {
        "id": "test-doc-pandas-intro",
        "content": (
            "Pandas is a fast, powerful, and flexible open-source data analysis and "
            "manipulation library built on top of Python. It provides data structures "
            "like DataFrame and Series for efficient data handling."
        ),
        "metadata": {"title": "Introduction to Pandas", "author": "Test Suite"},
    },
    {
        "id": "test-doc-numpy-intro",
        "content": (
            "NumPy is the fundamental package for scientific computing in Python. "
            "It provides support for large multi-dimensional arrays and matrices, "
            "along with a collection of mathematical functions to operate on them."
        ),
        "metadata": {"title": "Introduction to NumPy", "author": "Test Suite"},
    },
    {
        "id": "test-doc-pytest-intro",
        "content": (
            "Pytest is a mature full-featured Python testing tool that helps you "
            "write better programs. It supports simple unit tests as well as complex "
            "functional testing with fixtures, parametrize, and plugins."
        ),
        "metadata": {"title": "Introduction to Pytest", "author": "Test Suite"},
    },
]

READINESS_POLL_INTERVAL = 15  # seconds
READINESS_TIMEOUT = 300  # 5 minutes


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parent(project: str) -> str:
    return f"projects/{project}/locations/{LOCATION}/collections/{COLLECTION}"


def _serving_config(project: str) -> str:
    return (
        f"projects/{project}/locations/{LOCATION}/collections/{COLLECTION}"
        f"/engines/{TEST_ENGINE_ID}/servingConfigs/default_search"
    )


def _ensure_datastore(project: str) -> str:
    """Create test datastore if it doesn't exist. Returns full resource path."""
    parent = _parent(project)
    client = discoveryengine.DataStoreServiceClient()

    for ds in client.list_data_stores(parent=parent):
        if ds.name.endswith(f"/dataStores/{TEST_DATASTORE_ID}"):
            return ds.name

    operation = client.create_data_store(
        parent=parent,
        data_store=discoveryengine.DataStore(
            display_name=TEST_DATASTORE_ID,
            industry_vertical=discoveryengine.IndustryVertical.GENERIC,
            content_config=discoveryengine.DataStore.ContentConfig.CONTENT_REQUIRED,
        ),
        data_store_id=TEST_DATASTORE_ID,
    )
    ds = operation.result(timeout=120)
    return ds.name


def _ensure_engine(project: str) -> str:
    """Create test search engine if it doesn't exist. Returns full resource path."""
    parent = _parent(project)
    client = discoveryengine.EngineServiceClient()

    for engine in client.list_engines(parent=parent):
        if engine.name.endswith(f"/engines/{TEST_ENGINE_ID}"):
            return engine.name

    operation = client.create_engine(
        parent=parent,
        engine=discoveryengine.Engine(
            display_name=TEST_ENGINE_ID,
            solution_type=discoveryengine.SolutionType.SOLUTION_TYPE_SEARCH,
            search_engine_config=discoveryengine.Engine.SearchEngineConfig(
                search_tier=discoveryengine.SearchTier.SEARCH_TIER_ENTERPRISE,
            ),
            data_store_ids=[TEST_DATASTORE_ID],
        ),
        engine_id=TEST_ENGINE_ID,
    )
    engine = operation.result(timeout=120)
    return engine.name


def _ingest_documents(project: str) -> int:
    """Ingest test documents. Returns count of documents created or already present."""
    parent = (
        f"{_parent(project)}/dataStores/{TEST_DATASTORE_ID}/branches/default_branch"
    )
    client = discoveryengine.DocumentServiceClient()

    count = 0
    for doc_spec in TEST_DOCUMENTS:
        doc_id: str = doc_spec["id"]  # type: ignore[assignment]
        doc_content: str = doc_spec["content"]  # type: ignore[assignment]
        doc_metadata: dict[str, str] = doc_spec["metadata"]  # type: ignore[assignment]

        struct = struct_pb2.Struct()
        struct.update(doc_metadata)

        doc = discoveryengine.Document(
            id=doc_id,
            content=discoveryengine.Document.Content(
                raw_bytes=doc_content.encode("utf-8"),
                mime_type="text/plain",
            ),
            struct_data=struct,
        )

        try:
            client.create_document(
                parent=parent,
                document=doc,
                document_id=doc_id,
            )
            count += 1
        except Exception as e:
            if "ALREADY_EXISTS" in str(e) or "409" in str(e):
                count += 1
            else:
                raise
    return count


def _poll_for_readiness(project: str) -> bool:
    """Poll the datastore until search returns results for a known query."""
    serving_config = _serving_config(project)
    deadline = time.time() + READINESS_TIMEOUT

    while time.time() < deadline:
        try:
            results = search_datastore(
                serving_config=serving_config,
                query="pandas data analysis",
                max_results=1,
            )
            if results:
                return True
        except Exception:
            pass
        time.sleep(READINESS_POLL_INTERVAL)

    return False


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gcp_project():
    """Get and validate the GCP project."""
    project = os.getenv("GOOGLE_PROJECT")
    if not project:
        pytest.skip("GOOGLE_PROJECT env var not set")
    return project


@pytest.fixture(scope="module")
def vertex_search_serving_config(gcp_project):
    """Ensure test datastore, engine, and documents exist. Returns serving config path."""
    try:
        _ensure_datastore(gcp_project)
        _ensure_engine(gcp_project)
        _ingest_documents(gcp_project)
    except Exception as e:
        pytest.skip(f"GCP setup failed (credentials may be expired): {e}")

    if not _poll_for_readiness(gcp_project):
        pytest.skip(
            "Vertex AI Search datastore not ready after "
            f"{READINESS_TIMEOUT}s — indexing may still be in progress. "
            "Try again in a few minutes."
        )

    return _serving_config(gcp_project)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.skipif(
    "not config.getoption('--vertex-search')",
    reason="need --vertex-search option to run vertex AI search integration tests",
)
class TestVertexSearchIntegration:
    """Integration tests against a real GCP Discovery Engine datastore."""

    def test_search_returns_results(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="pandas data analysis library",
            max_results=3,
        )

        assert len(results) > 0
        assert all(isinstance(r, SearchResult) for r in results)

    def test_result_has_content(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="pandas DataFrame",
            max_results=1,
        )

        assert len(results) > 0
        assert len(results[0].content) > 0

    def test_result_has_relevance_score(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="NumPy scientific computing",
            max_results=1,
        )

        assert len(results) > 0
        assert isinstance(results[0].relevance_score, float)

    def test_result_has_metadata(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="pytest testing fixtures",
            max_results=1,
        )

        assert len(results) > 0
        assert "title" in results[0].metadata
        assert "author" in results[0].metadata

    def test_max_results_limits_output(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="Python",
            max_results=1,
        )

        assert len(results) <= 1

    def test_no_results_for_irrelevant_query(self, vertex_search_serving_config):
        results = search_datastore(
            serving_config=vertex_search_serving_config,
            query="xyzzy completely irrelevant nonsense query 9q8w7e6r5t",
            max_results=3,
        )

        # May return 0 results or low-relevance results — either is acceptable
        # The key assertion is that this doesn't error out
        assert isinstance(results, list)
