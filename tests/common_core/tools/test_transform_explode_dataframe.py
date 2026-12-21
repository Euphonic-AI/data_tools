"""Tests for transform_explode_dataframe function."""

# Third-party
import pytest

# Local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_explode_dataframe import transform_explode_dataframe


def test_transform_explode_dataframe():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/explode.csv"),
        }
    )
    # convert imported text string column to list
    msg.data["input"].dataframe["Skills"] = (
        msg.data["input"].dataframe["Skills"].apply(lambda x: x.split(","))
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_name": "Skills"},
    )
    results = transform_explode_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (5, 2)
    assert results.data["output"].dataframe["Skills"].tolist() == [
        "React",
        "Redux",
        "Javascript",
        "Python",
        "C++",
    ]


def test_transform_explode_dataframe_from_string():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/explode_py_string.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_column_name": "Skills"},
    )
    results = transform_explode_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (6, 2)
    assert results.data["output"].dataframe["Skills"].tolist() == [
        "React",
        "Redux",
        "Javascript",
        "Python",
        "C++",
        "'Rust'",
    ]
