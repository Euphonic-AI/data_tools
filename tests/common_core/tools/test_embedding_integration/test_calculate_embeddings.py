"""Integration tests for ``common_core.tools.calculate_embeddings``.

Exercises the real Vertex AI embedding endpoint. Skipped when ``GOOGLE_PROJECT``
is not set (handled by the session ``vertex_env`` fixture in conftest).
"""

# standard library
import asyncio

# third party
import numpy as np
import pandas as pd
import pytest

# local
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools.calculate_embeddings import calculate_embeddings


def _call_tool(df: pd.DataFrame, **param_overrides) -> pd.DataFrame:
    """Run calculate_embeddings synchronously and return the output DataFrame."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="test_input", dataframe=df)},
        metadata={"global": {}},
    )
    base_params: dict = {
        "dataframe_text_column_name": "passage",
        "dataframe_embedding_column_name": "embedding",
        "dataframe_status_column_name": "status",
        "embedding_model_name": "gemini-embedding-001",
        "output_dimensionality": 768,
        "task_type": "RETRIEVAL_DOCUMENT",
        "batch_size": 10,
    }
    base_params.update(param_overrides)
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters=base_params,
    )
    result = asyncio.run(calculate_embeddings(msg=msg, config=config))
    return result.data["output"].dataframe


@pytest.mark.integration
def test_embeds_example_set_returns_768_dim_vectors(
    vertex_env, example_set: pd.DataFrame
):
    """Positive: every example row gets a 768-dim list[float] embedding."""
    out = _call_tool(example_set)
    assert "embedding" in out.columns
    assert len(out) == len(example_set)
    for _, row in out.iterrows():
        assert isinstance(row["embedding"], list)
        assert len(row["embedding"]) == 768
        # Cosine-friendly vectors should not be all-zero.
        assert any(abs(v) > 1e-9 for v in row["embedding"])
        assert row["status"] == "success"


@pytest.mark.integration
def test_distinct_phrases_yield_distinct_vectors(vertex_env, example_set: pd.DataFrame):
    """Sanity: two semantically-different phrases have non-identical vectors."""
    out = _call_tool(example_set.head(2))
    v0 = np.array(out["embedding"].iloc[0])
    v1 = np.array(out["embedding"].iloc[1])
    # Cosine similarity should be < 1.0 for different sentences.
    cos = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)))
    assert cos < 0.999, f"unexpectedly identical embeddings (cos={cos:.4f})"


@pytest.mark.integration
def test_smaller_output_dimensionality_truncates(vertex_env, example_set: pd.DataFrame):
    """Matryoshka truncation: requesting 256 dims yields 256-dim vectors."""
    out = _call_tool(example_set.head(2), output_dimensionality=256)
    for _, row in out.iterrows():
        assert len(row["embedding"]) == 256


@pytest.mark.integration
def test_empty_dataframe_is_noop(vertex_env):
    """Empty input: should return a DataFrame with the embedding column but no rows."""
    empty = pd.DataFrame({"passage": pd.Series(dtype=str)})
    out = _call_tool(empty)
    assert "embedding" in out.columns
    assert len(out) == 0


@pytest.mark.integration
def test_null_and_blank_rows_are_skipped_not_embedded(vertex_env):
    """Regression for #10: NaN/None/empty rows must not become ``"None"``/``"nan"`` text.

    The tool should mark them as ``status="error_empty_input"`` and leave
    ``embedding=None`` rather than send the literal stringified null to
    Vertex (which would silently embed junk).
    """
    df = pd.DataFrame(
        {
            "passage": [
                "real phrase one",
                None,
                "real phrase two",
                "",
                "   ",
                float("nan"),
            ],
        }
    )
    out = _call_tool(df)
    assert len(out) == 6
    # Non-empty rows: embedded successfully.
    for idx in (0, 2):
        assert isinstance(out["embedding"].iloc[idx], list)
        assert len(out["embedding"].iloc[idx]) == 768
        assert out["status"].iloc[idx] == "success"
    # Null / blank / whitespace / NaN rows: skipped, marked appropriately.
    for idx in (1, 3, 4, 5):
        assert out["embedding"].iloc[idx] is None
        assert out["status"].iloc[idx] == "error_empty_input"


@pytest.mark.integration
@pytest.mark.parametrize(
    "bad_param,bad_value",
    [
        ("rate_limit_requests_per_minute", 0),
        ("rate_limit_requests_per_minute", -1),
        ("max_concurrent_requests", 0),
        ("batch_size", 0),
    ],
)
def test_invalid_throughput_params_raise(
    vertex_env, example_set: pd.DataFrame, bad_param: str, bad_value: int
):
    """Regression for #14: zero / negative throughput params must fail fast."""
    with pytest.raises(ValueError, match=bad_param):
        _call_tool(example_set.head(1), **{bad_param: bad_value})
