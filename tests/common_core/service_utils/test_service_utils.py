from io import StringIO
import pytest
import os
import json
from pathlib import Path
from common_core.data_classes.base_classes import ServiceData
from common_core.service_utils.service_utils import export_results, get_service_message
from common_core.data_classes.base_classes import ServiceMessage
import pandas as pd


def test_get_service_message(tmp_path):
    tmp_path = Path(tmp_path)
    # Create mock dependencies.json
    dependencies = ["dependency-1", "dependency-2"]
    dependencies_path = tmp_path / "dependencies.json"
    with open(dependencies_path, "w") as f:
        json.dump(dependencies, f)

    # Create mock metadata.json
    metadata = {"key": "value"}
    metadata_path = tmp_path / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

    # Create mock data files
    dfs = {}
    for dep in dependencies:
        dep_dir = tmp_path / ".." / dep
        dep_dir.mkdir(parents=True, exist_ok=True)
        parquet_file = dep_dir / "output.parquet"
        df = pd.DataFrame({f"column1-{dep}": [1, 2], f"column2-{dep}": [3, 4]})
        dfs[dep] = df
        df.to_parquet(parquet_file, index=False)

    # Call the function
    result = get_service_message(str(tmp_path))

    # Assertions
    assert isinstance(result, ServiceMessage)
    assert result.metadata == metadata
    assert "dependency-1.output" in result.data
    assert "dependency-2.output" in result.data
    assert len(result.data) == 2
    assert result.data["dependency-1.output"].dataframe.equals(dfs["dependency-1"])
    assert result.data["dependency-2.output"].dataframe.equals(dfs["dependency-2"])


def test_get_service_message_empty(tmp_path):
    tmp_path = Path(tmp_path)
    # Create mock dependencies.json
    dependencies = []
    dependencies_path = tmp_path / "dependencies.json"
    with open(dependencies_path, "w") as f:
        json.dump(dependencies, f)

    # Create mock metadata.json
    metadata = {"key": "value"}
    metadata_path = tmp_path / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f)

    # Call the function
    result = get_service_message(str(tmp_path))

    # Assertions
    assert isinstance(result, ServiceMessage)
    assert result.metadata == metadata
    assert len(result.data) == 0


def test_export_results(tmp_path):
    tmp_path = Path(tmp_path)
    output_format = "csv"

    # Create some output data
    dfs = {
        "output1": pd.DataFrame(
            {"column1-output-1": [1, 2], "column2-output-1": [3, 4]}
        ),
        "output2": pd.DataFrame(
            {"column1-output-2": [1, 2], "column2-output-2": [3, 4]}
        ),
    }
    data = {}
    for output_name, df in dfs.items():
        data[output_name] = ServiceData(uri=output_name, dataframe=dfs[output_name])

    # Create a ServiceMessage representing the output to be exported
    metadata = {"key": "value"}
    results = ServiceMessage(metadata=metadata, data=data)

    # Call the function
    current_node_name = "current-node"
    current_node_output_path = tmp_path / current_node_name
    output_files = [file.name for file in current_node_output_path.glob("*")]
    assert len(output_files) == 0
    export_results(str(current_node_output_path), results, output_format)

    for output_name, expected_df in dfs.items():
        output_file_name = f"{output_name}.{output_format}"
        current_node_output_file = (
            tmp_path / current_node_name / "output" / output_file_name
        )
        assert current_node_output_file.exists()
        exported_file = pd.read_csv(current_node_output_file)
        assert exported_file.equals(expected_df)


def test_export_results_empty(tmp_path):
    tmp_path = Path(tmp_path)
    output_format = "csv"

    # Create a ServiceMessage representing the output to be exported
    metadata = {"key": "value"}
    results = ServiceMessage(metadata=metadata, data={})

    # Call the function
    current_node_name = "current-node"
    current_node_output_path = tmp_path / current_node_name
    output_files = [file.name for file in current_node_output_path.glob("*")]
    assert len(output_files) == 0
    export_results(str(current_node_output_path), results, output_format)

    output_files = list(current_node_output_path.glob("output/*"))
    output_file_names = [file.name for file in output_files]
    assert output_file_names == ["metadata.json"]
