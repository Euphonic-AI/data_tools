# standard library
import pytest
from functools import partial
import time
import json
from typing import Union
import inspect

# 3rd party
import pandas as pd

# Local
from common_core.realtime_engine.pretty_print_state import _pretty_print_state_str
from common_core.tools import tools
from common_core.tools.workflow_conversion import _convert_native_input_sources_to_argo

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)

# Global variables
# Note: I really hate globals and they should be avoided, but python...
# quote: "Global variables are evil" - Linus Torvalds


def test_transform_workflow_format_node_red(tmp_path):
    """Test the transform_node_red_workflows_to_native function."""
    # load test workflow
    with open("./tests/workflows/nr_test_1.json", "r") as f:
        workflow = json.dumps(json.load(f))
    df_test = pd.DataFrame({"workflow": [workflow], "workflow_id": ["test"]})

    msg = ServiceMessage(
        data={"simple": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "simple"},
        parameters={
            "workflow_from_format": "node-red",
            "workflow_to_format": "node-red",
            "dataframe_workflow_column_name": "workflow",
            "dataframe_workflow_response_column_name": "generated_workflow",
        },
    )
    result = tools["transform_workflow_format"](msg, config)
    generated = result.data["output"].dataframe["generated_workflow"].values[0]
    # Written to tmp_path for inspection; the output must be valid JSON.
    (tmp_path / "nr_test_1-passthrough.json").write_text(generated)
    assert json.loads(generated)
    # TODO: add assertion to check if the result is as expected


def test_transform_workflow_format_euphonic(tmp_path):
    """Test the transform_node_red_workflows_to_native function."""
    # load test workflow
    with open("./tests/workflows/eu_test_1.json", "r") as f:
        workflow = json.dumps(json.load(f))
    df_test = pd.DataFrame({"workflow": [workflow], "workflow_id": ["test"]})

    msg = ServiceMessage(
        data={"simple": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "simple"},
        parameters={
            "workflow_from_format": "argo",
            "workflow_to_format": "argo",
            "dataframe_workflow_column_name": "workflow",
            "dataframe_workflow_response_column_name": "generated_workflow",
        },
    )
    result = tools["transform_workflow_format"](msg, config)
    generated = result.data["output"].dataframe["generated_workflow"].values[0]
    # Written to tmp_path for inspection; the output must be valid JSON.
    (tmp_path / "eu_test_1-passthrough.json").write_text(generated)
    assert json.loads(generated)
    # TODO: add assertion to check if the result is as expected


def test_transform_workflow_format_red_to_argo(tmp_path):
    """Test the transform_node_red_workflows_to_native function."""
    # load test workflow
    with open("./tests/workflows/nr_test_1.json", "r") as f:
        workflow = json.dumps(json.load(f))
    df_test = pd.DataFrame({"workflow": [workflow], "workflow_id": ["test"]})

    msg = ServiceMessage(
        data={"simple": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "simple"},
        parameters={
            "workflow_from_format": "node-red",
            "workflow_to_format": "argo",
            "dataframe_workflow_column_name": "workflow",
            "dataframe_workflow_response_column_name": "generated_workflow",
        },
    )
    result = tools["transform_workflow_format"](msg, config)
    generated = result.data["output"].dataframe["generated_workflow"].values[0]
    # Written to tmp_path for inspection; the output must be valid JSON.
    (tmp_path / "eu_test_1-converted.json").write_text(generated)
    assert json.loads(generated)
    # TODO: add assertion to check if the result is as expected


def test_transform_workflow_format_argo_to_red(tmp_path):
    """Test the transform_node_red_workflows_to_native function."""
    # load test workflow
    with open("./tests/workflows/eu_test_1.json", "r") as f:
        workflow = json.dumps(json.load(f))
    df_test = pd.DataFrame({"workflow": [workflow], "workflow_id": ["test"]})

    msg = ServiceMessage(
        data={"simple": ServiceData(uri="about:blank", dataframe=df_test)},
    )
    config = ServiceConfig(
        input_sources={"input": "simple"},
        parameters={
            "workflow_from_format": "argo",
            "workflow_to_format": "node-red",
            "dataframe_workflow_column_name": "workflow",
            "dataframe_workflow_response_column_name": "generated_workflow",
        },
    )
    result = tools["transform_workflow_format"](msg, config)
    generated = result.data["output"].dataframe["generated_workflow"].values[0]
    # Written to tmp_path for inspection; the output must be valid JSON.
    (tmp_path / "nr_test_1-converted.json").write_text(generated)
    assert json.loads(generated)


def test_convert_native_input_sources_to_argo():
    """Test the _convert_native_input_sources_to_argo function."""
    # Test case 1: input sources - no longer adds .csv extension
    input_sources_1 = {
        "data": "some_data_source",
        "config": "config_file",
        "metadata": "meta_info",
    }
    result_1 = _convert_native_input_sources_to_argo(input_sources_1)
    assert result_1 == {
        "data": "some_data_source",
        "config": "config_file",
        "metadata": "meta_info",
    }

    # Test case 2: input sources already with .csv extension - no changes
    input_sources_2 = {
        "data": "some_data_source.csv",
        "config": "config_file.csv",
        "metadata": "meta_info.csv",
    }
    result_2 = _convert_native_input_sources_to_argo(input_sources_2)
    assert result_2 == {
        "data": "some_data_source.csv",
        "config": "config_file.csv",
        "metadata": "meta_info.csv",
    }

    # Test case 3: mix of sources with and without .csv extension - no changes
    input_sources_3 = {
        "data": "some_data_source",
        "config": "config_file.csv",
        "metadata": "meta_info",
    }
    result_3 = _convert_native_input_sources_to_argo(input_sources_3)
    assert result_3 == {
        "data": "some_data_source",
        "config": "config_file.csv",
        "metadata": "meta_info",
    }

    # Test case 4: empty input sources
    input_sources_4 = {}
    result_4 = _convert_native_input_sources_to_argo(input_sources_4)
    assert result_4 == {}

    # Test case 5: sources with multiple dots in filename - no changes
    input_sources_5 = {
        "data": "some.data.source",
        "config": "config.file.v2.csv",
        "metadata": "meta.info.2024",
    }
    result_5 = _convert_native_input_sources_to_argo(input_sources_5)
    assert result_5 == {
        "data": "some.data.source",
        "config": "config.file.v2.csv",
        "metadata": "meta.info.2024",
    }

    # Test case 6: special case where input:input should not add .csv
    input_sources_6 = {
        "input": "input",
        "data": "some_data",
        "config": "config_file",
    }
    result_6 = _convert_native_input_sources_to_argo(input_sources_6)
    assert result_6 == {
        "input": "input",  # No suffix added
        "data": "some_data",
        "config": "config_file",
    }

    # Test case 7: ensure special case only applies when both key and value are "input"
    input_sources_7 = {
        "input": "other_value",  # Should add .csv since value is not "input"
        "other_key": "input",  # Should add .csv since key is not "input"
    }
    result_7 = _convert_native_input_sources_to_argo(input_sources_7)
    assert result_7 == {
        "input": "other_value",  # No suffix added
        "other_key": "input",  # No suffix added
    }


if __name__ == "__main__":
    pass
