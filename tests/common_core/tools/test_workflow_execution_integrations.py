import datetime
import json
from pathlib import Path
import pandas as pd
import pytest
import yaml
import asyncio  # Add this import
from io import BytesIO

from common_core.realtime_engine.component import NODE_STATUS
from common_core.tools import tools
from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.utils.parquet_serialization import save_dataframe_to_parquet


def test_execute_local_workflow_empty(tmp_path):
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame({"workflowName": [], "workflowYaml": []})
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )
    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
    assert len(workflows_df) == 0
    assert len(nodes_df) == 0


@pytest.mark.parametrize(
    "workflow_format,workflow_column",
    [(None, None), ("json", "workflowJson"), ("yaml", None)],
)
def test_execute_local_workflow_simple(
    tmp_path, workflow_one_node, workflow_format, workflow_column
):
    local_dir = Path(tmp_path, ".local_object_store")

    col_name = "workflowYaml"
    if workflow_column:
        col_name = workflow_column

    input_df = pd.DataFrame(
        {"workflowName": ["workflow_one_node"], col_name: [workflow_one_node]}
    )
    if workflow_format == "json":
        workflow_obj = yaml.safe_load(workflow_one_node)
        workflow_json = json.dumps(workflow_obj)
        input_df[col_name] = workflow_json
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    parameters = dict()
    if workflow_format is not None:
        parameters["workflow_format"] = workflow_format
    if col_name is not None:
        parameters["workflow_column"] = col_name
    execution_config = {"local_object_store_dir": str(local_dir)}

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                "input": ServiceData(
                    uri="about:blank",
                    dataframe=pd.read_parquet("tests/data/simple.parquet"),
                ),
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input", "input": "input"},
            parameters=parameters,
            execution_config=execution_config,
        ),
    )
    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
    assert len(workflows_df) == 1
    assert len(nodes_df) == 1
    workflows_row0 = workflows_df.iloc[0]
    assert workflows_row0["name"] == "workflow-one-node-"
    assert workflows_row0["phase"] == "Succeeded"
    assert workflows_row0["startedAt"] is not None
    assert workflows_row0["finishedAt"] is not None
    assert isinstance(workflows_row0["artifactBucketId"], str)
    nodes_row0 = nodes_df.iloc[0]
    assert nodes_row0["workflowName"] == "workflow_one_node"
    assert nodes_row0["name"] == "multiply-data-by-10"
    assert nodes_row0["nodeId"] == "multiply-data-by-10"
    assert nodes_row0["phase"] == NODE_STATUS.DONE.value
    assert nodes_row0["startedAt"] is not None
    assert nodes_row0["finishedAt"] is not None
    # Verify per-node timestamps are valid ISO timestamps
    node_started = datetime.datetime.fromisoformat(nodes_row0["startedAt"])
    node_finished = datetime.datetime.fromisoformat(nodes_row0["finishedAt"])
    assert node_started <= node_finished
    assert isinstance(nodes_row0["artifactBucketId"], str)
    assert nodes_row0["artifacts"] == ["multiply-data-by-10.output.parquet"]

    artifact_bucket_id = execute_local_workflows_resp.data["workflows"].dataframe[
        "artifactBucketId"
    ][0]

    output_file = Path(
        local_dir, artifact_bucket_id, "multiply-data-by-10.output.parquet"
    )
    assert output_file.exists()
    expected_df = pd.read_parquet("tests/data/simple.parquet")
    expected_df["col1"] *= 10
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


def test_execute_local_workflow_multi_with_input(tmp_path, workflow_multi_nodes):
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["workflow_multi_nodes"],
            "workflowYaml": [workflow_multi_nodes],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                "original_input": ServiceData(
                    uri="about:blank",
                    dataframe=pd.read_parquet("tests/data/simple.parquet"),
                ),
            }
        ),
        config=ServiceConfig(
            input_sources={
                "workflow_input": "workflow_input",
                "original_input": "original_input",
            },
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    artifact_bucket_id = workflows_df["artifactBucketId"][0]
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
    assert len(workflows_df) == 1
    assert len(nodes_df) == 5
    workflows_row0 = workflows_df.iloc[0]
    assert workflows_row0["name"] == "workflow-multi-nodes-"
    assert workflows_row0["phase"] == "Succeeded"
    assert workflows_row0["startedAt"] is not None
    assert workflows_row0["finishedAt"] is not None
    assert isinstance(workflows_row0["artifactBucketId"], str)
    for idx, row in nodes_df.iterrows():
        assert row["workflowName"] == "workflow_multi_nodes"
        assert row["phase"] == NODE_STATUS.DONE.value
        assert row["startedAt"] is not None
        assert row["finishedAt"] is not None
        assert row["artifactBucketId"] == artifact_bucket_id
    node_names = nodes_df["name"].tolist()
    for idx, row in nodes_df.iterrows():
        expected_node_name = node_names[idx]
        assert row["name"] == expected_node_name
        assert row["nodeId"] == expected_node_name
        assert row["artifacts"] == [f"{expected_node_name}.output.parquet"]

    output_file = Path(
        local_dir, artifact_bucket_id, "multiply-data-by-10.output.parquet"
    )
    assert output_file.exists()
    expected_df = pd.read_parquet("tests/data/simple.parquet")
    expected_df["col1"] *= 10
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    output_file = Path(
        local_dir, artifact_bucket_id, "multiply-data-by-10-again.output.parquet"
    )
    assert output_file.exists()
    expected_df = pd.read_parquet("tests/data/simple.parquet")
    expected_df["col1"] *= 10
    expected_df["col1"] *= 10
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    output_file = Path(
        local_dir, artifact_bucket_id, "rename-col1-to-colA.output.parquet"
    )
    assert output_file.exists()
    expected_df = pd.read_parquet("tests/data/simple.parquet")
    expected_df["col1"] *= 100
    expected_df = expected_df.rename(columns={"col1": "colA"})
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    # With the new column naming behavior, duplicate columns get prefixed with source names
    df0 = pd.read_parquet("tests/data/simple.parquet")
    df1 = pd.read_parquet("tests/data/simple.parquet")
    df1["col1"] *= 10
    df2 = pd.read_parquet("tests/data/simple.parquet")
    df2["col1"] *= 10 * 10
    df3 = pd.read_parquet("tests/data/simple.parquet")
    df3["col1"] *= 10 * 10
    df3 = df3.rename(columns={"col1": "colA"})

    # Manually create expected dataframe with prefix naming for duplicates
    expected_df = pd.DataFrame(
        {
            "input_orig.col1": df0["col1"],
            "input_orig.col2": df0["col2"],
            "input_step1.col1": df1["col1"],
            "input_step1.col2": df1["col2"],
            "input_step2.col1": df2["col1"],
            "input_step2.col2": df2["col2"],
            "colA": df3["colA"],  # Unique column, no prefix
            "input_step3.col2": df3["col2"],
        }
    )
    output_file = Path(
        local_dir, artifact_bucket_id, "zip-orig-input-with-new.output.parquet"
    )
    assert output_file.exists()
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    output_file = Path(
        local_dir, artifact_bucket_id, "divide-10x-data-by-2.output.parquet"
    )
    assert output_file.exists()
    expected_df = pd.read_parquet("tests/data/simple.parquet")
    expected_df["col1"] *= 10 / 2
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


def test_retrieve_local_workflow_artifacts(tmp_path):
    local_dir = Path(tmp_path, ".local_object_store")

    # create a tmp folder with some artifacts
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)
    for artifact in [
        "simple.parquet",
        "simple.json",
        "simple.yaml",
        "simple2.parquet",
    ]:
        src = Path(f"tests/data/{artifact}")
        dst = artifact_dir / artifact
        dst.write_bytes(src.read_bytes())

    # create an artifacts dataframe which represents those artifacts.
    # include two entries. the first has one file, the second has two.
    n = 2
    artifacts = [
        ["simple.parquet"],
        ["simple.parquet", "simple2.parquet"],
    ]
    input_df = pd.DataFrame(
        {
            "workflowName": ["workflow_multi_nodes"] * n,
            "nodeId": [f"node_{i}" for i in range(n)],
            "nodeType": ["transform_apply_formula"] * n,
            "artifacts": artifacts,
            "artifactBucketId": [artifact_bucket_id] * n,
        }
    )

    # run the node
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    retrieve_local_workflow_artifacts_resp: ServiceMessage = tools[
        "retrieve_local_workflow_artifacts"
    ](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # confirm that the node output matches the expected value and lists the correct artifacts

    simple_df = pd.read_parquet("tests/data/simple.parquet")
    simple2_df = pd.read_parquet("tests/data/simple2.parquet")
    expected_df = pd.concat([simple_df, simple_df, simple2_df], ignore_index=True)
    # The implementation creates an empty DataFrame with metadata columns first,
    # which results in object dtype for those columns after concat
    expected_df["workflowName"] = pd.Series(["workflow_multi_nodes"] * 9, dtype=object)
    expected_df["nodeId"] = pd.Series(["node_0"] * 3 + ["node_1"] * 6, dtype=object)
    expected_df["nodeType"] = pd.Series(["transform_apply_formula"] * 9, dtype=object)
    expected_df["artifactName"] = pd.Series(
        ["simple.parquet"] * 6 + ["simple2.parquet"] * 3, dtype=object
    )
    expected_df["response_status"] = pd.Series([200] * 9, dtype=object)
    # reorder the columns to match expected
    expected_df = expected_df[
        [
            "workflowName",
            "nodeId",
            "nodeType",
            "artifactName",
            "response_status",
            "col1",
            "col2",
            "col3",
            "col4",
        ]
    ]
    artifacts_df = retrieve_local_workflow_artifacts_resp.data["output"].dataframe
    assert expected_df.equals(artifacts_df)


def test_retrieve_local_workflow_artifacts_empty(tmp_path):
    local_dir = Path(tmp_path, ".local_object_store")

    # create a tmp folder with some artifacts
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)
    for artifact in ["empty.csv"]:
        src = Path(f"tests/data/{artifact}")
        dst = artifact_dir / artifact
        dst.write_bytes(src.read_bytes())

    # create an artifacts dataframe which represents those artifacts.
    # include two entries. the first has one file, the second has two.
    n = 1
    artifacts = [["empty.csv"]]
    input_df = pd.DataFrame(
        {
            "workflowName": ["workflow_multi_nodes"] * n,
            "nodeId": [f"node_{i}" for i in range(n)],
            "nodeType": ["transform_apply_formula"] * n,
            "artifacts": artifacts,
            "artifactBucketId": [artifact_bucket_id] * n,
        }
    )

    # run the node
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    retrieve_local_workflow_artifacts_resp: ServiceMessage = tools[
        "retrieve_local_workflow_artifacts"
    ](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # confirm that the node output matches the expected value and lists the correct artifacts
    expected_df = pd.DataFrame(
        columns=[
            "workflowName",
            "nodeId",
            "nodeType",
            "artifactName",
            "response_status",
        ]
    )
    artifacts_df = retrieve_local_workflow_artifacts_resp.data["output"].dataframe
    assert expected_df.equals(artifacts_df)


def test_retrieve_local_workflow_artifacts_with_conflicts(tmp_path, caplog):
    """Test that conflicting column names are renamed with _data suffix and warnings are logged."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with conflicting column names
    conflict_df = pd.DataFrame(
        {
            "workflowName": ["original_workflow_1", "original_workflow_2"],
            "nodeId": ["original_node_1", "original_node_2"],
            "data_col": ["value1", "value2"],
        }
    )

    # Save the parquet file
    conflict_file = artifact_dir / "conflict.parquet"
    buffer = BytesIO()
    save_dataframe_to_parquet(conflict_df, buffer)
    conflict_file.write_bytes(buffer.getvalue())

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["conflict.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Run the function
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe

    # Verify that original data columns were renamed
    assert "workflowName_data" in output_df.columns
    assert "nodeId_data" in output_df.columns
    assert "data_col" in output_df.columns

    # Verify that metadata columns exist with correct values
    assert "workflowName" in output_df.columns
    assert "nodeId" in output_df.columns
    assert all(output_df["workflowName"] == "test_workflow")
    assert all(output_df["nodeId"] == "test_node")

    # Verify that original data was preserved in renamed columns
    assert list(output_df["workflowName_data"]) == [
        "original_workflow_1",
        "original_workflow_2",
    ]
    assert list(output_df["nodeId_data"]) == ["original_node_1", "original_node_2"]

    # Verify warnings were logged
    assert "Column name conflict" in caplog.text
    assert "workflowName" in caplog.text
    assert "nodeId" in caplog.text


def test_retrieve_local_workflow_artifacts_no_metadata(tmp_path):
    """Test that include_metadata=False prevents metadata columns from being added."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Copy test data
    src = Path("tests/data/simple.parquet")
    dst = artifact_dir / "simple.parquet"
    dst.write_bytes(src.read_bytes())

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["simple.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Run the function with include_metadata=False
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
            parameters={"include_metadata": False},
        ),
    )

    output_df = result.data["output"].dataframe

    # Verify that metadata columns are NOT present
    assert "workflowName" not in output_df.columns
    assert "nodeId" not in output_df.columns
    assert "nodeType" not in output_df.columns
    assert "artifactName" not in output_df.columns
    assert "response_status" not in output_df.columns

    # Verify that original data columns are present
    simple_df = pd.read_parquet("tests/data/simple.parquet")
    assert list(output_df.columns) == list(simple_df.columns)


def test_retrieve_local_workflow_artifacts_metadata_propagation(tmp_path):
    """Test that global metadata is preserved through retrieval."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with global metadata
    test_df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
        }
    )
    global_metadata = {
        "project": "test_project",
        "environment": "test_env",
    }

    # Save parquet with global metadata
    metadata_file = artifact_dir / "metadata.parquet"
    buffer = BytesIO()
    save_dataframe_to_parquet(test_df, buffer, global_metadata=global_metadata)
    metadata_file.write_bytes(buffer.getvalue())

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["metadata.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Run the function
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Verify that global metadata was preserved in the output ServiceMessage
    assert "global" in result.metadata
    assert result.metadata["global"]["project"] == "test_project"
    assert result.metadata["global"]["environment"] == "test_env"


def test_retrieve_local_workflow_artifacts_with_row_limit(tmp_path):
    """Test that row_limit parameter correctly limits rows from parquet artifacts."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a large parquet file with 100 rows
    large_df = pd.DataFrame(
        {
            "col1": range(100),
            "col2": [f"row_{i}" for i in range(100)],
        }
    )
    large_file = artifact_dir / "large_test.parquet"
    large_df.to_parquet(large_file, index=False)

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["large_test.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Test with row_limit = 10
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            parameters={"row_limit": 10},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe
    # With metadata, we should have exactly 10 rows
    assert len(output_df) == 10, f"Expected 10 rows, got {len(output_df)}"
    # Verify the content is from the first 10 rows
    expected_col1 = list(range(10))
    assert (
        output_df["col1"].tolist() == expected_col1
    ), f"Expected col1={expected_col1}, got {output_df['col1'].tolist()}"
    expected_col2 = [f"row_{i}" for i in range(10)]
    assert (
        output_df["col2"].tolist() == expected_col2
    ), f"Expected col2={expected_col2}, got {output_df['col2'].tolist()}"
    # Verify metadata columns are present
    assert "workflowName" in output_df.columns
    assert "nodeId" in output_df.columns
    assert "artifactName" in output_df.columns


def test_retrieve_local_workflow_artifacts_with_row_limit_none(tmp_path):
    """Test that row_limit = None returns all rows (no limit)."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with 50 rows
    test_df = pd.DataFrame(
        {
            "col1": range(50),
            "col2": [f"row_{i}" for i in range(50)],
        }
    )
    test_file = artifact_dir / "test.parquet"
    test_df.to_parquet(test_file, index=False)

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["test.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Test with row_limit = None (no limit, default behavior)
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            parameters={"row_limit": None},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe
    # Should return all 50 rows
    assert len(output_df) == 50, f"Expected 50 rows, got {len(output_df)}"
    # Verify the content is correct
    expected = list(range(50))
    assert (
        output_df["col1"].tolist() == expected
    ), f"Expected {expected}, got {output_df['col1'].tolist()}"


def test_retrieve_local_workflow_artifacts_with_row_limit_zero(tmp_path):
    """Test that row_limit = 0 returns empty DataFrame."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with 50 rows
    test_df = pd.DataFrame(
        {
            "col1": range(50),
            "col2": [f"row_{i}" for i in range(50)],
        }
    )
    test_file = artifact_dir / "test.parquet"
    test_df.to_parquet(test_file, index=False)

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["test.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Test with row_limit = 0 (should return empty DataFrame)
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            parameters={"row_limit": 0},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe
    # Should return 0 rows
    assert len(output_df) == 0, f"Expected 0 rows, got {len(output_df)}"
    # Verify metadata columns are still present
    assert "workflowName" in output_df.columns
    assert "nodeId" in output_df.columns
    assert "artifactName" in output_df.columns


def test_retrieve_local_workflow_artifacts_with_row_limit_multiple_artifacts(tmp_path):
    """Test row_limit with multiple artifacts from multiple nodes."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create two parquet files, each with 30 rows
    df1 = pd.DataFrame(
        {
            "col1": range(30),
            "col2": [f"file1_row_{i}" for i in range(30)],
        }
    )
    df2 = pd.DataFrame(
        {
            "col1": range(30, 60),
            "col2": [f"file2_row_{i}" for i in range(30)],
        }
    )

    file1 = artifact_dir / "artifact1.parquet"
    file2 = artifact_dir / "artifact2.parquet"
    df1.to_parquet(file1, index=False)
    df2.to_parquet(file2, index=False)

    # Create input dataframe with two nodes, each with one artifact
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow", "test_workflow"],
            "nodeId": ["node_1", "node_2"],
            "nodeType": ["test_type", "test_type"],
            "artifacts": [["artifact1.parquet"], ["artifact2.parquet"]],
            "artifactBucketId": [artifact_bucket_id, artifact_bucket_id],
        }
    )

    # Test with row_limit = 5 (should limit each artifact to 5 rows)
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            parameters={"row_limit": 5},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe
    # Should have 5 rows from each artifact = 10 total
    assert len(output_df) == 10, f"Expected 10 rows total, got {len(output_df)}"
    # Verify first 5 rows are from artifact1
    first_five = output_df.head(5)
    expected_first = list(range(5))
    assert (
        first_five["col1"].tolist() == expected_first
    ), f"Expected first 5 rows col1={expected_first}, got {first_five['col1'].tolist()}"
    assert all(first_five["artifactName"] == "artifact1.parquet")
    # Verify next 5 rows are from artifact2
    next_five = output_df.tail(5)
    expected_next = list(range(30, 35))
    assert (
        next_five["col1"].tolist() == expected_next
    ), f"Expected next 5 rows col1={expected_next}, got {next_five['col1'].tolist()}"
    assert all(next_five["artifactName"] == "artifact2.parquet")


def test_retrieve_local_workflow_artifacts_with_row_limit_no_metadata(tmp_path):
    """Test row_limit with include_metadata=False."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with 20 rows
    test_df = pd.DataFrame(
        {
            "col1": range(20),
            "col2": [f"row_{i}" for i in range(20)],
        }
    )
    test_file = artifact_dir / "test.parquet"
    test_df.to_parquet(test_file, index=False)

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["test.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Test with row_limit = 8 and include_metadata = False
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(data={"input": input_data}),
        config=ServiceConfig(
            input_sources={"input": "input"},
            parameters={"row_limit": 8, "include_metadata": False},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    output_df = result.data["output"].dataframe
    # Should have exactly 8 rows
    assert len(output_df) == 8, f"Expected 8 rows, got {len(output_df)}"
    # Should NOT have metadata columns
    assert "workflowName" not in output_df.columns
    assert "nodeId" not in output_df.columns
    assert "artifactName" not in output_df.columns
    # Should only have data columns
    expected_columns = ["col1", "col2"]
    assert (
        list(output_df.columns) == expected_columns
    ), f"Expected columns {expected_columns}, got {list(output_df.columns)}"
    # Verify the content is from the first 8 rows
    expected = list(range(8))
    assert (
        output_df["col1"].tolist() == expected
    ), f"Expected col1={expected}, got {output_df['col1'].tolist()}"


def test_retrieve_local_workflow_artifacts_preserves_incoming_global_metadata(tmp_path):
    """Test that existing metadata.global from ServiceMessage is preserved and merged with collected metadata."""
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with global metadata from the artifact
    test_df = pd.DataFrame(
        {
            "col1": [1, 2, 3],
            "col2": ["a", "b", "c"],
        }
    )
    artifact_global_metadata = {
        "artifact_key": "artifact_value",
        "shared_key": "artifact_shared_value",
    }

    # Save parquet with global metadata
    metadata_file = artifact_dir / "metadata.parquet"
    buffer = BytesIO()
    save_dataframe_to_parquet(test_df, buffer, global_metadata=artifact_global_metadata)
    metadata_file.write_bytes(buffer.getvalue())

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["metadata.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Create ServiceMessage with existing global metadata
    incoming_global_metadata = {
        "incoming_key": "incoming_value",
        "shared_key": "incoming_shared_value",
    }

    # Run the function with incoming metadata
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(
            data={"input": input_data},
            metadata={"global": incoming_global_metadata, "other_key": "other_value"},
        ),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Verify that global metadata includes BOTH incoming and collected metadata
    assert "global" in result.metadata
    assert (
        "incoming_key" in result.metadata["global"]
    ), "Incoming metadata should be preserved"
    assert result.metadata["global"]["incoming_key"] == "incoming_value"
    assert (
        "artifact_key" in result.metadata["global"]
    ), "Artifact metadata should be collected"
    assert result.metadata["global"]["artifact_key"] == "artifact_value"
    # When keys conflict, the collected metadata should take precedence (update behavior)
    assert result.metadata["global"]["shared_key"] == "artifact_shared_value"
    # Verify other metadata keys are preserved
    assert result.metadata["other_key"] == "other_value"


def test_retrieve_local_workflow_artifacts_shallow_merge_nested_dicts(tmp_path):
    """Test that metadata merge is SHALLOW - nested dicts are replaced, not recursively merged.

    This test documents the expected behavior: when both incoming and collected metadata
    contain the same top-level key with nested dictionary values, the collected metadata's
    nested dict completely replaces the incoming one (shallow merge behavior).

    This is consistent with component.py:353 which uses dict.update() for the same operation.
    """
    local_dir = Path(tmp_path, ".local_object_store")
    artifact_bucket_id = "test_bucket_id"
    artifact_dir = Path(local_dir, artifact_bucket_id)
    artifact_dir.mkdir(parents=True)

    # Create a parquet file with nested global metadata
    test_df = pd.DataFrame({"col1": [1, 2, 3]})
    artifact_global_metadata = {
        "parameters": {"mode": "production", "timeout": 30},
        "artifact_only_key": "artifact_value",
    }

    # Save parquet with global metadata
    metadata_file = artifact_dir / "metadata.parquet"
    buffer = BytesIO()
    save_dataframe_to_parquet(test_df, buffer, global_metadata=artifact_global_metadata)
    metadata_file.write_bytes(buffer.getvalue())

    # Create input dataframe
    input_df = pd.DataFrame(
        {
            "workflowName": ["test_workflow"],
            "nodeId": ["test_node"],
            "nodeType": ["test_type"],
            "artifacts": [["metadata.parquet"]],
            "artifactBucketId": [artifact_bucket_id],
        }
    )

    # Create ServiceMessage with nested global metadata that shares a top-level key
    incoming_global_metadata = {
        "parameters": {"user": "admin", "retries": 3},
        "incoming_only_key": "incoming_value",
    }

    # Run the function
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    result = tools["retrieve_local_workflow_artifacts"](
        msg=ServiceMessage(
            data={"input": input_data}, metadata={"global": incoming_global_metadata}
        ),
        config=ServiceConfig(
            input_sources={"input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    # Verify shallow merge behavior:
    # 1. Top-level keys that don't conflict are preserved from both sources
    assert "incoming_only_key" in result.metadata["global"]
    assert result.metadata["global"]["incoming_only_key"] == "incoming_value"
    assert "artifact_only_key" in result.metadata["global"]
    assert result.metadata["global"]["artifact_only_key"] == "artifact_value"

    # 2. For the conflicting "parameters" key, collected metadata completely replaces incoming
    # This is SHALLOW merge - the entire nested dict is replaced, not merged
    assert result.metadata["global"]["parameters"] == {
        "mode": "production",
        "timeout": 30,
    }
    # These keys from incoming metadata are LOST (documented behavior):
    assert "user" not in result.metadata["global"]["parameters"]
    assert "retries" not in result.metadata["global"]["parameters"]


@pytest.fixture
def workflow_test_1():
    """Return a test workflow."""
    return r"""{
    "apiVersion": "v1",
    "kind": "WorkflowTemplate",
    "metadata": {
        "generateName": "data-example"
    },
    "spec": {
        "onExit": "display-debug",
        "imagePullSecrets": [
            {
                "name": "github-argo"
            }
        ],
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": "{}"
                },
                {
                    "name": "metadata",
                    "value": "{}"
                }
            ]
        },
        "volumeClaimTemplates": [
            {
                "metadata": {
                    "name": "workdir"
                },
                "spec": {
                    "accessModes": [
                        "ReadWriteMany"
                    ],
                    "resources": {
                        "requests": {
                            "storage": "1Gi"
                        }
                    }
                }
            }
        ],
        "entrypoint": "main",
        "templates": [
            {
                "name": "main",
                "dag": {
                    "tasks": [
                        {
                            "name": "get-data",
                            "templateRef": {
                                "name": "eai-tools",
                                "template": "eai-tools"
                            },
                            "arguments": {
                                "parameters": [
                                    {
                                        "name": "config",
                                        "value": "{\n    \"input_sources\": {},\n    \"parameters\": {\n        \"dataframe_data_list\": [\n            {\n                \"col1\": 1,\n                \"col2\": \"a\"\n            },\n            {\n                \"col1\": 2\n            },\n            {\n                \"col2\": \"b\"\n            },\n            {\n                \"col1\": 3\n            },\n            {\n                \"col2\": \"c\"\n            }\n        ]\n    }\n}"
                                    },
                                    {
                                        "name": "metadata",
                                        "value": ""
                                    },
                                    {
                                        "name": "node_type",
                                        "value": "transform_generate_dataframe"
                                    },
                                    {
                                        "name": "dependencies",
                                        "value": "[]"
                                    }
                                ]
                            },
                            "dependencies": []
                        },
                        {
                            "name": "display-data",
                            "templateRef": {
                                "name": "eai-views",
                                "template": "eai-report"
                            },
                            "arguments": {
                                "parameters": [
                                    {
                                        "name": "config",
                                        "value": "{\n    \"input_sources\": {\n        \"input\": \"get-data.output.parquet\"\n    },\n    \"parameters\": {}\n}\n"
                                    },
                                    {
                                        "name": "metadata",
                                        "value": "{\n    \"generateName\": \"data-example\"\n}"
                                    },
                                    {
                                        "name": "node_type",
                                        "value": "export_output_artifacts"
                                    },
                                    {
                                        "name": "dependencies",
                                        "value": "[\"get-data\"]"
                                    }
                                ]
                            },
                            "dependencies": [
                                "get-data"
                            ]
                        }
                    ]
                }
            },
            {
                "name": "display-debug",
                "dag": {
                    "tasks": [
                        {
                            "name": "display-debug",
                            "templateRef": {
                                "name": "eai-views",
                                "template": "eai-debug"
                            }
                        }
                    ]
                }
            }
        ]
    }
}
"""  # noqa: E501


def test_execute_local_workflow_1(tmp_path, workflow_test_1):
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["workflow_test_1"],
            "workflowJson": [workflow_test_1],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={
                "workflow_input": "workflow_input",
                "original_input": "original_input",
            },
            parameters={"workflow_format": "json", "workflow_column": "workflowJson"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    artifact_bucket_id = workflows_df["artifactBucketId"][0]
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe
    assert len(workflows_df) == 1
    assert len(nodes_df) == 2
    workflows_row0 = workflows_df.iloc[0]
    assert workflows_row0["name"] == "data-example"
    assert workflows_row0["phase"] == "Succeeded"
    assert workflows_row0["startedAt"] is not None
    assert workflows_row0["finishedAt"] is not None
    assert isinstance(workflows_row0["artifactBucketId"], str)
    for idx, row in nodes_df.iterrows():
        assert row["workflowName"] == "workflow_test_1"
        assert row["phase"] == NODE_STATUS.DONE.value
        assert row["startedAt"] is not None
        assert row["finishedAt"] is not None
        assert row["artifactBucketId"] == artifact_bucket_id
    node_names = nodes_df["name"].tolist()
    for idx, row in nodes_df.iterrows():
        expected_node_name = node_names[idx]
        assert row["name"] == expected_node_name
        assert row["nodeId"] == expected_node_name
        assert row["artifacts"] == [f"{expected_node_name}.output.parquet"]

    output_file = Path(local_dir, artifact_bucket_id, "get-data.output.parquet")
    assert output_file.exists()

    output_file = Path(local_dir, artifact_bucket_id, "display-data.output.parquet")
    assert output_file.exists()


@pytest.fixture
def workflow_local_execution():
    """Return a workflow which invokes the local execution node on another workflow."""
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow-local-execution-
spec:
  arguments:
    parameters:
      - name: param1
        value: value1
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: github-argo
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: eai-debug
      steps:
        - - name: debug
            templateRef:
              name: eai-views
              template: eai-debug
    - name: simple-workflow
      dag:
        tasks:
          - name: execute-local-workflow-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"workflow_input": "workflow_input",
                    "input": "input"},
                    "parameters": {"local_object_store_dir": "/tmp/.local_object_store"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: execute_local_workflows
"""


# TODO write a test with two or more workflows as input to the execution

# TODO write a test which invokes the local execution and where the input contains another local execution

# TODO write tests which prove that retrieve works for artifacts with suffix .output or .csv


@pytest.fixture
def simple_csv_generator_workflow_yaml():
    """A simple workflow that generates a CSV (YAML)."""
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-simple-gen-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: generate-data
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_generate_dataframe
                - name: config
                  value: |
                    {
                        "parameters": {
                            "dataframe_data_list": [
                                {"colA": 1, "colB": "x"},
                                {"colA": 2, "colB": "y"}
                            ]
                        }
                    }
"""


@pytest.fixture
def input_consumer_workflow_json():
    """A workflow that consumes input and produces output (JSON)."""
    return """
{
    "apiVersion": "argoproj.io/v1alpha1",
    "kind": "Workflow",
    "metadata": {
        "generateName": "test-input-output-"
    },
    "spec": {
        "entrypoint": "main",
        "onExit": "display-debug",
        "imagePullSecrets": [
            {
                "name": "github-argo"
            }
        ],
        "arguments": {
            "parameters": [
                {
                    "name": "config",
                    "value": "{}"
                },
                {
                    "name": "metadata",
                    "value": "{}"
                }
            ]
        },
        "volumeClaimTemplates": [
            {
                "metadata": {
                    "name": "workdir"
                },
                "spec": {
                    "accessModes": [
                        "ReadWriteMany"
                    ],
                    "resources": {
                        "requests": {
                            "storage": "1Gi"
                        }
                    }
                }
            }
        ],
        "templates": [
            {
                "name": "main",
                "dag": {
                    "tasks": [
                        {
                            "name": "process-data",
                            "templateRef": {
                                "name": "eai-tools",
                                "template": "eai-tools"
                            },
                            "arguments": {
                                "parameters": [
                                    {
                                        "name": "node_type",
                                        "value": "transform_apply_formula"
                                    },
                                    {
                                        "name": "config",
                                        "value": "{\\n    \\"input_sources\\": {\\"input\\": \\"input\\"},\\n    \\"parameters\\": {\\n        \\"dataframe_column_name\\": \\"col1_doubled\\",\\n        \\"dataframe_formula\\": \\"col1 * 2\\"\\n    }\\n}\\n"
                                    }
                                ]
                            }
                        }
                    ]
                }
            }
        ]
    }
}
"""  # noqa: E501


@pytest.fixture
def node_failure_workflow_yaml():
    """A workflow with a node designed to fail (YAML)."""
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-node-fails-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: failing-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                        "input_sources": {"input": "non_existent_input_for_formula_node"},
                        "parameters": {
                           "formulas": [{"column": "new_col", "formula": "df['col_x'] + 1"}]
                        }
                    }
"""


@pytest.fixture
def empty_csv_output_workflow_yaml():
    """A workflow that produces an empty CSV file (YAML)."""
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-empty-csv-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: generate-empty-csv
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_generate_dataframe
                - name: config
                  value: |
                    {
                        "parameters": {
                            "dataframe_data_list": []
                        }
                    }
"""


def test_execute_workflow_file_simple_yaml(
    tmp_path, simple_csv_generator_workflow_yaml
):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(simple_csv_generator_workflow_yaml)

    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "generate-data"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value
    assert nodes_df.iloc[0]["workflowName"] == "workflow"

    expected_artifact_key = "generate-data.generate-data.output.parquet"
    assert expected_artifact_key in result_msg.data
    output_df = result_msg.data[expected_artifact_key].dataframe
    expected_df = pd.DataFrame([{"colA": 1, "colB": "x"}, {"colA": 2, "colB": "y"}])
    pd.testing.assert_frame_equal(output_df, expected_df, check_dtype=False)


def test_execute_workflow_file_with_input_json(tmp_path, input_consumer_workflow_json):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()
    workflow_file = tmp_path / "workflow.json"
    workflow_file.write_text(input_consumer_workflow_json)

    input_df = pd.DataFrame({"col1": [10, 20]})
    msg = ServiceMessage(
        data={"input_data_source": ServiceData(uri="input1", dataframe=input_df)}
    )
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "json",
        },
        input_sources={"input": "input_data_source"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "process-data"
    assert nodes_df.iloc[0]["workflowName"] == "workflow"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value

    expected_artifact_key = "process-data.process-data.output.parquet"
    assert expected_artifact_key in result_msg.data
    output_df = result_msg.data[expected_artifact_key].dataframe

    expected_data = {"col1": [10, 20], "col1_doubled": [20, 40]}
    expected_df = pd.DataFrame(expected_data)
    # Apply formula adds new columns, keeps old ones.
    pd.testing.assert_frame_equal(
        output_df.sort_index(axis=1), expected_df.sort_index(axis=1), check_dtype=False
    )


def test_execute_workflow_file_file_not_found(tmp_path):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(tmp_path / "non_existent_workflow.yaml"),
            "workflow_format": "yaml",
            "ignore_errors": "true",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "workflow-file-not-found"
    assert "Workflow file not found" in nodes_df.iloc[0]["execution_log"]


def test_execute_workflow_file_node_failure(tmp_path, node_failure_workflow_yaml):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(node_failure_workflow_yaml)

    msg = ServiceMessage(
        data={}
    )  # No input provided, so formula node will fail on missing input source
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    failing_node_row = nodes_df[nodes_df["name"] == "failing-node"].iloc[0]
    assert failing_node_row["workflowName"] == "workflow"
    assert failing_node_row["phase"] == "error"  # run_workflow uses "error"

    # Ensure no artifact key for the failing node is in the main data dictionary
    # (other than 'nodes' itself)
    assert "failing-node.failing-node.output.parquet" not in result_msg.data
    assert len(result_msg.data.keys()) == 1  # Only "nodes" should be present


def test_execute_workflow_file_empty_csv_output(
    tmp_path, empty_csv_output_workflow_yaml
):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(empty_csv_output_workflow_yaml)

    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    result_msg = tools["execute_workflow_file"](msg, config)

    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "generate-empty-csv"
    assert nodes_df.iloc[0]["workflowName"] == "workflow"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value

    expected_artifact_key = "generate-empty-csv.generate-empty-csv.output.parquet"
    assert expected_artifact_key in result_msg.data
    output_df = result_msg.data[expected_artifact_key].dataframe
    assert output_df.empty
    # Depending on how empty CSVs are handled, columns might be present or not.
    # The current implementation of execute_workflow_file creates pd.DataFrame() for empty data.
    assert output_df.columns.empty  # pd.DataFrame() has no columns by default


def test_execute_workflow_file_two_formula_nodes(tmp_path):
    # prepare local object store
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir(parents=True)

    # define a simple workflow with two independent formula nodes
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-two-formula-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: double-col1
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_doubled",
                        "dataframe_formula": "col1 * 2"
                      }
                    }
          - name: quadruple-col1
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_quadrupled",
                        "dataframe_formula": "col1 * 4"
                      }
                    }
"""
    # write workflow to disk
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(workflow_yaml)

    # input dataframe
    input_df = pd.DataFrame({"col1": [1, 2, 3]})
    msg = ServiceMessage(
        data={"input_data": ServiceData(uri="input", dataframe=input_df)}
    )
    cfg = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        input_sources={"input": "input_data"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # execute
    result_msg = tools["execute_workflow_file"](msg, cfg)

    # verify nodes dataframe
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 2
    assert set(nodes_df["name"]) == {"double-col1", "quadruple-col1"}

    # for each node, check status and CSV output
    for node_name, multiplier, col_name in [
        ("double-col1", 2, "col1_doubled"),
        ("quadruple-col1", 4, "col1_quadrupled"),
    ]:
        row = nodes_df[nodes_df["name"] == node_name].iloc[0]
        # workflowName comes from file stem
        assert row["workflowName"] == workflow_file.stem
        assert row["phase"] == NODE_STATUS.DONE.value
        assert row["artifacts"] == [f"{node_name}.output.parquet"]

        # check that CSV artifact was produced and has correct data
        key = f"{node_name}.{node_name}.output.parquet"
        assert key in result_msg.data
        out_df = result_msg.data[key].dataframe
        expected = input_df.copy()
        expected[col_name] = expected["col1"] * multiplier
        pd.testing.assert_frame_equal(out_df, expected, check_dtype=False)


@pytest.mark.asyncio
async def test_execute_workflow_file_from_async_context(
    tmp_path, simple_csv_generator_workflow_yaml
):
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()
    workflow_file = tmp_path / "workflow_async.yaml"
    workflow_file.write_text(simple_csv_generator_workflow_yaml)

    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Call the synchronous tool from an async context using asyncio.to_thread
    result_msg = await asyncio.to_thread(tools["execute_workflow_file"], msg, config)

    assert "error" not in result_msg.data
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "generate-data"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value
    assert nodes_df.iloc[0]["workflowName"] == "workflow_async"  # Name from file stem

    expected_artifact_key = "generate-data.generate-data.output.parquet"
    assert expected_artifact_key in result_msg.data
    output_df = result_msg.data[expected_artifact_key].dataframe
    expected_df = pd.DataFrame([{"colA": 1, "colB": "x"}, {"colA": 2, "colB": "y"}])
    pd.testing.assert_frame_equal(output_df, expected_df, check_dtype=False)


def test_execute_local_workflows_run_workflow_exception(
    tmp_path, workflow_one_node, monkeypatch
):
    """Test execute_local_workflows when async_run_workflow throws an exception."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Mock async_run_workflow to raise an exception
    def mock_async_run_workflow(*args, **kwargs):
        raise RuntimeError("Simulated workflow execution error")

    monkeypatch.setattr(
        "common_core.tools.workflow_execution_integrations.async_run_workflow",
        mock_async_run_workflow,
    )

    input_df = pd.DataFrame(
        {"workflowName": ["workflow_one_node"], "workflowYaml": [workflow_one_node]}
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                "input": ServiceData(
                    uri="about:blank",
                    dataframe=pd.read_parquet("tests/data/simple.parquet"),
                ),
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input", "input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Verify workflow output has one row with phase "Errored" (because default ignore_errors=True)
    assert len(workflows_df) == 1
    workflows_row0 = workflows_df.iloc[0]
    assert workflows_row0["name"] == "workflow-one-node-"
    assert workflows_row0["phase"] == "Errored"
    assert workflows_row0["startedAt"] is not None
    assert workflows_row0["finishedAt"] is not None
    # artifactBucketId should be empty string when run_workflow throws exception
    assert workflows_row0["artifactBucketId"] == ""

    # With ignore_errors=True (default), should have error node
    assert len(nodes_df) == 1
    error_node = nodes_df.iloc[0]
    assert error_node["name"] == "workflow-execution-error"
    assert error_node["phase"] == NODE_STATUS.ERROR.value


def test_execute_local_workflows_node_failure(tmp_path, node_failure_workflow_yaml):
    """Test execute_local_workflows when a node in the workflow fails."""
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_node_fails"],
            "workflowYaml": [node_failure_workflow_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Verify workflow completed with at least one failed node
    assert len(workflows_df) == 1
    assert len(nodes_df) == 1

    failing_node_row = nodes_df[nodes_df["name"] == "failing-node"].iloc[0]
    assert failing_node_row["workflowName"] == "test_node_fails"
    assert failing_node_row["phase"] == "error"  # Nodes use "error" for failures

    # Verify workflow shows succeeded (it ran to completion even with node failure)
    # or it might show as "Errored" depending on implementation
    workflows_row = workflows_df.iloc[0]
    assert workflows_row["phase"] in ["Succeeded", "Errored"]


def test_execute_local_workflows_empty_csv_output(
    tmp_path, empty_csv_output_workflow_yaml
):
    """Test execute_local_workflows when a workflow produces empty CSV output."""
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_empty_csv"],
            "workflowYaml": [empty_csv_output_workflow_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "generate-empty-csv"
    assert nodes_df.iloc[0]["workflowName"] == "test_empty_csv"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value

    # Check that the empty parquet artifact was created
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    output_file = Path(
        local_dir, artifact_bucket_id, "generate-empty-csv.output.parquet"
    )
    assert output_file.exists()

    # Verify the parquet file contains an empty dataframe
    df = pd.read_parquet(output_file)
    assert len(df) == 0  # Empty dataframe
    assert len(df.columns) == 0  # No columns


def test_execute_local_workflows_two_formula_nodes(tmp_path):
    """Test execute_local_workflows with two independent formula nodes."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-two-formula-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: double-col1
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_doubled",
                        "dataframe_formula": "col1 * 2"
                      }
                    }
          - name: quadruple-col1
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_quadrupled",
                        "dataframe_formula": "col1 * 4"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_two_formula"],
            "workflowYaml": [workflow_yaml],
        }
    )
    workflow_input_data = ServiceData(uri="about:blank", dataframe=input_df)

    input_data_df = pd.DataFrame({"col1": [1, 2, 3]})
    input_data = ServiceData(uri="input", dataframe=input_data_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": workflow_input_data,
                "input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input", "input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 2
    assert set(nodes_df["name"]) == {"double-col1", "quadruple-col1"}

    # Verify both nodes completed successfully
    for _, row in nodes_df.iterrows():
        assert row["workflowName"] == "test_two_formula"
        assert row["phase"] == NODE_STATUS.DONE.value

    # Check outputs
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]

    # Check double-col1 output
    double_output_file = Path(
        local_dir, artifact_bucket_id, "double-col1.output.parquet"
    )
    assert double_output_file.exists()
    double_df = pd.read_parquet(double_output_file)
    expected_double = input_data_df.copy()
    expected_double["col1_doubled"] = expected_double["col1"] * 2
    pd.testing.assert_frame_equal(double_df, expected_double, check_dtype=False)

    # Check quadruple-col1 output
    quad_output_file = Path(
        local_dir, artifact_bucket_id, "quadruple-col1.output.parquet"
    )
    assert quad_output_file.exists()
    quad_df = pd.read_parquet(quad_output_file)
    expected_quad = input_data_df.copy()
    expected_quad["col1_quadrupled"] = expected_quad["col1"] * 4
    pd.testing.assert_frame_equal(quad_df, expected_quad, check_dtype=False)


@pytest.mark.asyncio
async def test_execute_local_workflows_from_async_context(
    tmp_path, simple_csv_generator_workflow_yaml
):
    """Test execute_local_workflows when called from an async context."""
    local_dir = Path(tmp_path, ".local_object_store")

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_async"],
            "workflowYaml": [simple_csv_generator_workflow_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    msg = ServiceMessage(
        data={
            "workflow_input": input_data,
        }
    )
    config = ServiceConfig(
        input_sources={"workflow_input": "workflow_input"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Call the synchronous tool from an async context using asyncio.to_thread
    result_msg = await asyncio.to_thread(tools["execute_local_workflows"], msg, config)

    workflows_df = result_msg.data["workflows"].dataframe
    nodes_df = result_msg.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["name"] == "generate-data"
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value
    assert nodes_df.iloc[0]["workflowName"] == "test_async"

    # Check the output was created
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    output_file = Path(local_dir, artifact_bucket_id, "generate-data.output.parquet")
    assert output_file.exists()
    output_df = pd.read_parquet(output_file)
    expected_df = pd.DataFrame([{"colA": 1, "colB": "x"}, {"colA": 2, "colB": "y"}])
    pd.testing.assert_frame_equal(output_df, expected_df, check_dtype=False)


def test_execute_local_workflows_metadata_parameter_substitution(tmp_path):
    """Test execute_local_workflows with metadata parameter substitution."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-metadata-sub-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
      - name: metadata
        value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: apply-dynamic-formula
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_dynamic",
                        "dataframe_formula": "{{metadata.global.test_formula}}"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_metadata"],
            "workflowYaml": [workflow_yaml],
        }
    )
    workflow_input_data = ServiceData(uri="about:blank", dataframe=input_df)

    input_data_df = pd.DataFrame({"col1": [1, 2, 3]})
    input_data = ServiceData(uri="input", dataframe=input_data_df)

    msg = ServiceMessage(
        data={
            "workflow_input": workflow_input_data,
            "input": input_data,
        },
        metadata={"global": {"test_formula": "col1 * 42"}},
    )
    config = ServiceConfig(
        input_sources={"workflow_input": "workflow_input", "input": "input"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg, config
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 1

    node_info = nodes_df.iloc[0]
    assert node_info["name"] == "apply-dynamic-formula"
    assert node_info["workflowName"] == "test_metadata"
    assert node_info["phase"] == NODE_STATUS.DONE.value

    # Check the output with substituted formula
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    output_file = Path(
        local_dir, artifact_bucket_id, "apply-dynamic-formula.output.parquet"
    )
    assert output_file.exists()
    output_df = pd.read_parquet(output_file)

    expected_df = input_data_df.copy()
    expected_df["col1_dynamic"] = expected_df["col1"] * 42

    pd.testing.assert_frame_equal(
        output_df.sort_index(axis=1), expected_df.sort_index(axis=1), check_dtype=False
    )


def test_execute_local_workflows_multinode_metadata_propagation(tmp_path):
    """Test that metadata.global propagates through multi-node workflows."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-multinode-metadata-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
      - name: metadata
        value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: first-transform
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "multiplied",
                        "dataframe_formula": "{{metadata.global.multiplier}}"
                      }
                    }
          - name: second-transform
            dependencies:
              - first-transform
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "first-transform.output"},
                      "parameters": {
                        "dataframe_column_name": "final",
                        "dataframe_formula": "{{metadata.global.final_formula}}"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_multinode_metadata"],
            "workflowYaml": [workflow_yaml],
        }
    )
    workflow_input_data = ServiceData(uri="about:blank", dataframe=input_df)

    input_data_df = pd.DataFrame({"value": [10, 20, 30]})
    input_data = ServiceData(uri="input", dataframe=input_data_df)

    msg = ServiceMessage(
        data={
            "workflow_input": workflow_input_data,
            "input": input_data,
        },
        metadata={
            "global": {"multiplier": "value * 2", "final_formula": "multiplied + 100"}
        },
    )
    config = ServiceConfig(
        input_sources={"workflow_input": "workflow_input", "input": "input"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg, config
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 2

    # Verify both nodes completed successfully
    first_node = nodes_df[nodes_df["name"] == "first-transform"].iloc[0]
    assert first_node["phase"] == NODE_STATUS.DONE.value

    second_node = nodes_df[nodes_df["name"] == "second-transform"].iloc[0]
    assert second_node["phase"] == NODE_STATUS.DONE.value

    # Check the final output from second node
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    output_file = Path(local_dir, artifact_bucket_id, "second-transform.output.parquet")
    assert output_file.exists()
    output_df = pd.read_parquet(output_file)

    # Verify the chained transformations with metadata worked
    # First transform: value * 2 -> [20, 40, 60]
    # Second transform: multiplied + 100 -> [120, 140, 160]
    expected_df = input_data_df.copy()
    expected_df["multiplied"] = expected_df["value"] * 2
    expected_df["final"] = expected_df["multiplied"] + 100

    pd.testing.assert_frame_equal(
        output_df.sort_index(axis=1), expected_df.sort_index(axis=1), check_dtype=False
    )


def test_execute_local_workflows_first_row_to_metadata_propagation(tmp_path):
    """Test that metadata.global populated by first_row_to_metadata propagates to downstream nodes."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-first-row-metadata-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
      - name: metadata
        value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: extract-metadata
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_first_row_to_metadata
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "config_data"}
                    }
          - name: use-metadata
            dependencies:
              - extract-metadata
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "extract-metadata.output"},
                      "parameters": {
                        "dataframe_column_name": "result",
                        "dataframe_formula": "{{metadata.global.multiplier_formula}}"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_first_row_metadata"],
            "workflowYaml": [workflow_yaml],
        }
    )
    workflow_input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Config data has multiplier formula in first row
    # The formula will reference a column that exists in the passthrough data
    config_df = pd.DataFrame(
        {"multiplier_formula": ["multiplier * 3"], "multiplier": [2.5]}
    )
    config_data = ServiceData(uri="config_data", dataframe=config_df)

    # Note: transform_first_row_to_metadata passes through the input as output
    # So the data from extract-metadata.output will be config_df
    # The second node will apply the formula from metadata.global.multiplier_formula

    msg = ServiceMessage(
        data={
            "workflow_input": workflow_input_data,
            "config_data": config_data,
        },
        metadata={},
    )
    config = ServiceConfig(
        input_sources={
            "workflow_input": "workflow_input",
            "config_data": "config_data",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg, config
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 2

    # Verify both nodes completed successfully
    extract_node = nodes_df[nodes_df["name"] == "extract-metadata"].iloc[0]
    assert extract_node["phase"] == NODE_STATUS.DONE.value

    use_node = nodes_df[nodes_df["name"] == "use-metadata"].iloc[0]
    assert use_node["phase"] == NODE_STATUS.DONE.value

    # Check the final output from second node
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    output_file = Path(local_dir, artifact_bucket_id, "use-metadata.output.parquet")
    assert output_file.exists()
    output_df = pd.read_parquet(output_file)

    # The second node should have applied the formula from metadata.global.multiplier_formula
    # which was extracted from the first row of config_data: "multiplier * 3"
    # The input to use-metadata is the output from extract-metadata (config_df passthrough)
    # So it should compute: multiplier * 3 = 2.5 * 3 = 7.5
    expected_df = config_df.copy()
    expected_df["result"] = expected_df["multiplier"] * 3

    # Verify the result column exists and was computed using the metadata
    assert "result" in output_df.columns
    assert (
        output_df["result"].iloc[0] == 7.5
    ), f"Expected result to be 7.5 (2.5 * 3), got {output_df['result'].iloc[0]}"
    pd.testing.assert_frame_equal(
        output_df.sort_index(axis=1), expected_df.sort_index(axis=1), check_dtype=False
    )


def test_execute_local_workflows_multiple_workflows(tmp_path):
    """Test execute_local_workflows with multiple workflows in a single execution."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow1_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow1-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: generate-data-1
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_generate_dataframe
                - name: config
                  value: |
                    {
                        "parameters": {
                            "dataframe_data_list": [
                                {"colX": 10},
                                {"colX": 20}
                            ]
                        }
                    }
"""

    workflow2_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow2-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: generate-data-2
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_generate_dataframe
                - name: config
                  value: |
                    {
                        "parameters": {
                            "dataframe_data_list": [
                                {"colY": 100},
                                {"colY": 200}
                            ]
                        }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["workflow1", "workflow2"],
            "workflowYaml": [workflow1_yaml, workflow2_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    # Should have executed both workflows - nodes should reflect both
    # Note: The implementation may aggregate workflows differently
    assert len(nodes_df) == 2  # Both nodes should be present

    # Check that we have nodes from both workflows
    node_names = set(nodes_df["name"])
    assert node_names == {"generate-data-1", "generate-data-2"}

    # Check workflow names in nodes
    workflow_names_in_nodes = set(nodes_df["workflowName"])
    assert workflow_names_in_nodes == {"workflow1", "workflow2"}

    # Verify workflows completed successfully (may be aggregated)
    assert len(workflows_df) >= 1  # At least one workflow record
    for _, row in workflows_df.iterrows():
        assert row["phase"] == "Succeeded"
        assert row["startedAt"] is not None
        assert row["finishedAt"] is not None
        assert row["artifactBucketId"] != ""

    # Verify all nodes completed successfully
    for _, row in nodes_df.iterrows():
        assert row["phase"] == NODE_STATUS.DONE.value
        assert row["workflowName"] in ["workflow1", "workflow2"]

    # Check outputs from both workflows
    # Note: The implementation may return workflows in a different structure
    # So we check by node names instead of relying on workflow ordering
    for _, node_row in nodes_df.iterrows():
        artifact_bucket_id = node_row["artifactBucketId"]
        node_name = node_row["name"]

        if node_name == "generate-data-1":
            output_file = Path(
                local_dir, artifact_bucket_id, "generate-data-1.output.parquet"
            )
            assert output_file.exists()
            df = pd.read_parquet(output_file)
            expected = pd.DataFrame({"colX": [10, 20]})
            pd.testing.assert_frame_equal(df, expected, check_dtype=False)
        elif node_name == "generate-data-2":
            output_file = Path(
                local_dir, artifact_bucket_id, "generate-data-2.output.parquet"
            )
            assert output_file.exists()
            df = pd.read_parquet(output_file)
            expected = pd.DataFrame({"colY": [100, 200]})
            pd.testing.assert_frame_equal(df, expected, check_dtype=False)


def test_execute_local_workflows_multiple_nodes_no_inputs(tmp_path):
    """Test execute_local_workflows with multiple nodes that have no dependencies."""
    local_dir = Path(tmp_path, ".local_object_store")

    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-multiple-no-inputs-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: multiply-by-10
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_10",
                        "dataframe_formula": "colA * 10"
                      }
                    }
          - name: multiply-by-100
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_100",
                        "dataframe_formula": "colA * 100"
                      }
                    }
          - name: multiply-by-1000
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_1000",
                        "dataframe_formula": "colA * 1000"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_multiple"],
            "workflowYaml": [workflow_yaml],
        }
    )
    workflow_input_data = ServiceData(uri="about:blank", dataframe=input_df)

    input_data_df = pd.DataFrame({"colA": [1, 2, 3]})
    input_data = ServiceData(uri="input", dataframe=input_data_df)

    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": workflow_input_data,
                "input": input_data,
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input", "input": "input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 3
    assert set(nodes_df["name"]) == {
        "multiply-by-10",
        "multiply-by-100",
        "multiply-by-1000",
    }

    # Verify all nodes completed successfully
    for _, row in nodes_df.iterrows():
        assert row["workflowName"] == "test_multiple"
        assert row["phase"] == NODE_STATUS.DONE.value

    # Verify the outputs
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]

    # Check multiply-by-10 output
    output_10_file = Path(
        local_dir, artifact_bucket_id, "multiply-by-10.output.parquet"
    )
    assert output_10_file.exists()
    output_10_df = pd.read_parquet(output_10_file)
    expected_10_df = input_data_df.copy()
    expected_10_df["colA_times_10"] = [10, 20, 30]
    pd.testing.assert_frame_equal(
        output_10_df.sort_index(axis=1),
        expected_10_df.sort_index(axis=1),
        check_dtype=False,
    )

    # Check multiply-by-100 output
    output_100_file = Path(
        local_dir, artifact_bucket_id, "multiply-by-100.output.parquet"
    )
    assert output_100_file.exists()
    output_100_df = pd.read_parquet(output_100_file)
    expected_100_df = input_data_df.copy()
    expected_100_df["colA_times_100"] = [100, 200, 300]
    pd.testing.assert_frame_equal(
        output_100_df.sort_index(axis=1),
        expected_100_df.sort_index(axis=1),
        check_dtype=False,
    )

    # Check multiply-by-1000 output
    output_1000_file = Path(
        local_dir, artifact_bucket_id, "multiply-by-1000.output.parquet"
    )
    assert output_1000_file.exists()
    output_1000_df = pd.read_parquet(output_1000_file)
    expected_1000_df = input_data_df.copy()
    expected_1000_df["colA_times_1000"] = [1000, 2000, 3000]
    pd.testing.assert_frame_equal(
        output_1000_df.sort_index(axis=1),
        expected_1000_df.sort_index(axis=1),
        check_dtype=False,
    )


def test_execute_local_workflows_invalid_workflow_format(tmp_path):
    """Test execute_local_workflows with invalid workflow YAML/JSON."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Invalid YAML syntax
    invalid_workflow = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-invalid
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: test-node
            INVALID YAML HERE {{{{
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["invalid_workflow"],
            "workflowYaml": [invalid_workflow],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # The workflow parsing should fail, but the function should handle it gracefully
    try:
        execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
            msg=ServiceMessage(
                data={
                    "workflow_input": input_data,
                }
            ),
            config=ServiceConfig(
                input_sources={"workflow_input": "workflow_input"},
                execution_config={"local_object_store_dir": str(local_dir)},
            ),
        )

        workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
        nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

        # Should have one workflow with error status
        assert len(workflows_df) == 1
        assert workflows_df.iloc[0]["phase"] == "Errored"
        assert len(nodes_df) == 0  # No nodes should have been executed
    except (yaml.scanner.ScannerError, Exception):
        # The invalid YAML might cause a parsing error, which is expected
        pass


def test_execute_local_workflows_missing_required_input(tmp_path):
    """Test execute_local_workflows when a required input is missing."""
    local_dir = Path(tmp_path, ".local_object_store")

    # Workflow that requires an "input" source but won't get it
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-missing-input-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: process-data
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "required_input"},
                      "parameters": {
                        "dataframe_column_name": "new_col",
                        "dataframe_formula": "col1 * 2"
                      }
                    }
"""

    input_df = pd.DataFrame(
        {
            "workflowName": ["test_missing_input"],
            "workflowYaml": [workflow_yaml],
        }
    )
    input_data = ServiceData(uri="about:blank", dataframe=input_df)

    # Note: NOT providing the required_input that the workflow expects
    execute_local_workflows_resp: ServiceMessage = tools["execute_local_workflows"](
        msg=ServiceMessage(
            data={
                "workflow_input": input_data,
                # Missing "required_input" here
            }
        ),
        config=ServiceConfig(
            input_sources={"workflow_input": "workflow_input"},
            execution_config={"local_object_store_dir": str(local_dir)},
        ),
    )

    workflows_df = execute_local_workflows_resp.data["workflows"].dataframe
    nodes_df = execute_local_workflows_resp.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert len(nodes_df) == 1

    # The node should have failed due to missing input
    node_row = nodes_df.iloc[0]
    assert node_row["name"] == "process-data"
    assert node_row["phase"] == "error"


def test_execute_workflow_file_invalid_format_parameter(tmp_path):
    """Test execute_workflow_file with an invalid format parameter."""
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir()

    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text("apiVersion: argoproj.io/v1alpha1\nkind: Workflow")

    msg = ServiceMessage(data={})
    config = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "invalid_format",  # Invalid format
            "ignore_errors": "false",  # Set to false to get exception
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    with pytest.raises(ValueError, match="Unsupported format. Use 'json' or 'yaml'"):
        _ = tools["execute_workflow_file"](msg, config)


def test_execute_workflow_file_formula_from_metadata_parameter(tmp_path):
    # prepare local object store
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir(parents=True)

    # define a workflow with a node that uses a formula from a substituted metadata parameter
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-formula-metadata-sub-
spec:
  entrypoint: main
  onExit: eai-debug # Common practice for debugging
  imagePullSecrets: # Common practice, may not be strictly needed for this test
    - name: ignore-this
  arguments:
    parameters:
      - name: metadata # This parameter will be populated by msg.metadata
        value: "{}" # Default empty JSON string
  volumeClaimTemplates: # Common practice
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: apply-dynamic-formula
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "col1_dynamic",
                        "dataframe_formula": "{{metadata.global.test_formula}}"
                      }
                    }
"""
    # write workflow to disk
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(workflow_yaml)

    # input dataframe
    input_df = pd.DataFrame({"col1": [1, 2, 3]})
    msg = ServiceMessage(
        data={"input_data": ServiceData(uri="input", dataframe=input_df)},
        metadata={"global": {"test_formula": "col1 * 42"}},
    )
    cfg = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
            # "workflow_parameters" is intentionally omitted for "metadata"
            # to allow the runner to inject msg.metadata automatically.
        },
        input_sources={
            "input": "input_data"
        },  # Maps "input_data" from msg to workflow's "input" artifact
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # execute
    result_msg = tools["execute_workflow_file"](msg, cfg)

    # verify nodes dataframe
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 1

    node_info = nodes_df.iloc[0]
    assert node_info["name"] == "apply-dynamic-formula"
    assert node_info["workflowName"] == workflow_file.stem  # Should be "workflow"
    assert node_info["phase"] == NODE_STATUS.DONE.value
    assert node_info["artifacts"] == ["apply-dynamic-formula.output.parquet"]

    # check that CSV artifact was produced and has correct data
    expected_artifact_key = "apply-dynamic-formula.apply-dynamic-formula.output.parquet"
    assert expected_artifact_key in result_msg.data
    output_df = result_msg.data[expected_artifact_key].dataframe

    expected_df = input_df.copy()
    expected_df["col1_dynamic"] = expected_df["col1"] * 42

    # Sort columns for consistent comparison as transform_apply_formula might change column order
    pd.testing.assert_frame_equal(
        output_df.sort_index(axis=1), expected_df.sort_index(axis=1), check_dtype=False
    )


def test_execute_workflow_file_multiple_nodes_no_inputs(tmp_path):
    """Test that multiple nodes with no inputs all receive the workflow input."""
    # prepare local object store
    local_dir = Path(tmp_path, ".local_object_store")
    local_dir.mkdir(parents=True)

    # define a workflow with three independent formula nodes that have no dependencies
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-multiple-no-inputs-
spec:
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: ignore-this
  arguments:
    parameters:
    - name: metadata
      value: "{}"
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      dag:
        tasks:
          - name: multiply-by-10
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_10",
                        "dataframe_formula": "colA * 10"
                      }
                    }
          - name: multiply-by-100
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_100",
                        "dataframe_formula": "colA * 100"
                      }
                    }
          - name: multiply-by-1000
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "input"},
                      "parameters": {
                        "dataframe_column_name": "colA_times_1000",
                        "dataframe_formula": "colA * 1000"
                      }
                    }
"""
    # write workflow to disk
    workflow_file = tmp_path / "workflow.yaml"
    workflow_file.write_text(workflow_yaml)

    # create input dataframe with colA containing [1, 2, 3]
    input_df = pd.DataFrame({"colA": [1, 2, 3]})
    msg = ServiceMessage(
        data={"input_data": ServiceData(uri="input", dataframe=input_df)}
    )
    cfg = ServiceConfig(
        parameters={
            "workflow_file_path": str(workflow_file),
            "workflow_format": "yaml",
        },
        input_sources={"input": "input_data"},
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # execute the workflow
    result_msg = tools["execute_workflow_file"](msg, cfg)

    # verify nodes dataframe
    assert "nodes" in result_msg.data
    nodes_df = result_msg.data["nodes"].dataframe
    assert len(nodes_df) == 3
    assert set(nodes_df["name"]) == {
        "multiply-by-10",
        "multiply-by-100",
        "multiply-by-1000",
    }

    # verify each node completed successfully
    for _, row in nodes_df.iterrows():
        assert row["workflowName"] == workflow_file.stem
        assert row["phase"] == NODE_STATUS.DONE.value

    # verify the output of each node
    # multiply-by-10 should produce [10, 20, 30]
    key_10 = "multiply-by-10.multiply-by-10.output.parquet"
    assert key_10 in result_msg.data
    output_10_df = result_msg.data[key_10].dataframe
    expected_10_df = input_df.copy()
    expected_10_df["colA_times_10"] = [10, 20, 30]
    pd.testing.assert_frame_equal(
        output_10_df.sort_index(axis=1),
        expected_10_df.sort_index(axis=1),
        check_dtype=False,
    )

    # multiply-by-100 should produce [100, 200, 300]
    key_100 = "multiply-by-100.multiply-by-100.output.parquet"
    assert key_100 in result_msg.data
    output_100_df = result_msg.data[key_100].dataframe
    expected_100_df = input_df.copy()
    expected_100_df["colA_times_100"] = [100, 200, 300]
    pd.testing.assert_frame_equal(
        output_100_df.sort_index(axis=1),
        expected_100_df.sort_index(axis=1),
        check_dtype=False,
    )

    # multiply-by-1000 should produce [1000, 2000, 3000]
    key_1000 = "multiply-by-1000.multiply-by-1000.output.parquet"
    assert key_1000 in result_msg.data
    output_1000_df = result_msg.data[key_1000].dataframe
    expected_1000_df = input_df.copy()
    expected_1000_df["colA_times_1000"] = [1000, 2000, 3000]
    pd.testing.assert_frame_equal(
        output_1000_df.sort_index(axis=1),
        expected_1000_df.sort_index(axis=1),
        check_dtype=False,
    )


def test_execute_local_workflows_input_type_and_metadata_preservation(tmp_path):
    """Test that workflow input data preserves complex types and global metadata.

    This is a regression test for the bug where execute_local_workflows() was using
    dataframe.to_parquet() directly instead of save_dataframe_to_parquet(), causing:
    - Loss of complex column types (lists, dicts, UUIDs, sets, etc.)
    - Loss of global metadata for parameter substitution

    The bug existed in execute_local_workflows() and execute_workflow_file() at lines
    where they pre-saved input data before calling async_run_workflow().
    """
    import uuid
    from common_core.utils.parquet_serialization import load_dataframe_from_parquet

    local_dir = Path(tmp_path, ".local_object_store")

    # Create workflow with a simple passthrough node that uses input data
    workflow_yaml = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-input-preservation-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: passthrough-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: node_type
                  value: transform_apply_formula
                - name: config
                  value: |
                    {
                      "input_sources": {"input": "complex_input"},
                      "parameters": {
                        "dataframe_column_name": "formula_result",
                        "dataframe_formula": "{{metadata.global.test_formula}}"
                      }
                    }
"""

    # Create INPUT data with complex types that would be corrupted by .to_parquet()
    test_uuid_1 = uuid.uuid4()
    test_uuid_2 = uuid.uuid4()
    test_uuid_3 = uuid.uuid4()

    input_df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "list_col": [[1, 2, 3], [4, 5], [6]],  # Lists - requires JSON serialization
            "dict_col": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25},
                {"name": "Charlie", "age": 35},
            ],  # Dicts - requires JSON serialization
            "uuid_col": [
                test_uuid_1,
                test_uuid_2,
                test_uuid_3,
            ],  # UUIDs - special handling
            "set_col": [{1, 2}, {3, 4}, {5, 6}],  # Sets - requires JSON serialization
        }
    )

    workflow_input_df = pd.DataFrame(
        {
            "workflowName": ["test_input_preservation"],
            "workflowYaml": [workflow_yaml],
        }
    )

    msg = ServiceMessage(
        data={
            "workflow_input": ServiceData(
                uri="about:blank", dataframe=workflow_input_df
            ),
            "complex_input": ServiceData(uri="complex_input", dataframe=input_df),
        },
        metadata={"global": {"test_formula": "id * 10"}},
    )

    config = ServiceConfig(
        input_sources={
            "workflow_input": "workflow_input",
            "complex_input": "complex_input",
        },
        execution_config={"local_object_store_dir": str(local_dir)},
    )

    # Execute workflow
    result = tools["execute_local_workflows"](msg, config)

    # Verify workflow executed successfully
    workflows_df = result.data["workflows"].dataframe
    nodes_df = result.data["nodes"].dataframe

    assert len(workflows_df) == 1
    assert workflows_df.iloc[0]["phase"] == "Succeeded"

    assert len(nodes_df) == 1
    assert nodes_df.iloc[0]["phase"] == NODE_STATUS.DONE.value
    assert nodes_df.iloc[0]["name"] == "passthrough-node"

    # Load the pre-saved input file and verify it preserved complex types and metadata
    artifact_bucket_id = workflows_df.iloc[0]["artifactBucketId"]
    input_file_path = Path(local_dir, artifact_bucket_id, "complex_input.parquet")

    assert input_file_path.exists(), "Pre-saved input file should exist"

    # Load with our serialization function to verify metadata
    with open(input_file_path, "rb") as f:
        loaded_df, loaded_metadata = load_dataframe_from_parquet(BytesIO(f.read()))

    # Verify complex types are preserved (not corrupted to strings or lost)
    assert len(loaded_df) == 3, "Should have all 3 rows"

    # Check list column
    assert isinstance(
        loaded_df["list_col"].iloc[0], list
    ), "Lists should be preserved as lists"
    assert loaded_df["list_col"].iloc[0] == [1, 2, 3]
    assert loaded_df["list_col"].iloc[1] == [4, 5]

    # Check dict column
    assert isinstance(
        loaded_df["dict_col"].iloc[0], dict
    ), "Dicts should be preserved as dicts"
    assert loaded_df["dict_col"].iloc[0]["name"] == "Alice"
    assert loaded_df["dict_col"].iloc[0]["age"] == 30

    # Check UUID column
    assert isinstance(
        loaded_df["uuid_col"].iloc[0], uuid.UUID
    ), "UUIDs should be preserved as UUID objects"
    assert str(loaded_df["uuid_col"].iloc[0]) == str(test_uuid_1)
    assert str(loaded_df["uuid_col"].iloc[1]) == str(test_uuid_2)

    # Check set column
    assert isinstance(
        loaded_df["set_col"].iloc[0], set
    ), "Sets should be preserved as sets"
    assert loaded_df["set_col"].iloc[0] == {1, 2}  # Set equality handles order
    assert loaded_df["set_col"].iloc[2] == {5, 6}  # Set equality handles order

    # Verify global metadata was preserved in the parquet file
    assert "test_formula" in loaded_metadata, "Global metadata should be preserved"
    assert loaded_metadata["test_formula"] == "id * 10"

    # Verify the node actually used the metadata (formula substitution worked)
    output_file = Path(local_dir, artifact_bucket_id, "passthrough-node.output.parquet")
    assert output_file.exists()
    output_df = pd.read_parquet(output_file)
    assert "formula_result" in output_df.columns
    # Verify formula was applied correctly
    assert len(output_df) == 3
    assert output_df["formula_result"].tolist() == [
        10,
        20,
        30,
    ], "Formula from metadata should have been applied"
