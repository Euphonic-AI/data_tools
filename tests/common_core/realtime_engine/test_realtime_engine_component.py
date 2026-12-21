import asyncio
import copy
import datetime
import io
import pytest
from pathlib import Path
import numpy as np
import pandas as pd

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.realtime_engine.component import run_tool_node, load_and_run_workflow
from common_core.interfaces.object_store.local_object_store import LocalObjectStore


@pytest.mark.asyncio
async def test_run_tool_node():
    data_path = "./tests/data/simple.csv"
    message = ServiceMessage(
        data={"input": ServiceData(uri="test_uri", dataframe=pd.DataFrame())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"}, parameters={"uri": data_path}
    )
    resp = await run_tool_node("retrieve_uris", config, message)
    print("OUTPUT")
    print(resp)
    assert resp.data["output"].dataframe.shape == (3, 2)
    df = pd.read_csv(data_path)
    assert resp.data["output"].dataframe.equals(df)


@pytest.mark.asyncio
async def test_run_workflow_one_node(tmp_path, workflow_one_node):
    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_one_node)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )

    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    for idx, row in final_state.iterrows():
        name = row["name"]
        status = row["status"]
        assert status == "done", f"Node {name} had unexpected status {status}"
        artifacts = row["artifacts"]
        assert artifacts == [f"{name}.output.parquet"]

    # the bucket id is the first folder in the tmp_path
    bucket_dir = next(local_dir.iterdir())
    assert run_id == bucket_dir.name

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 10
    output_file = Path(local_dir, bucket_dir, "multiply-data-by-10.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


@pytest.fixture
def workflow_two_nodes():
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: simple-test-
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
    - name: main
      dag:
        tasks:
          - name: multiply-data-by-10
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 * 10"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
          - name: multiply-data-by-10-again
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "multiply-data-by-10.output"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 * 10"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
                - name: dependencies
                  value: '["multiply-data-by-10"]'
            dependencies: [multiply-data-by-10]
"""


@pytest.mark.asyncio
async def test_run_workflow_two_nodes(tmp_path, workflow_two_nodes):
    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_two_nodes)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )

    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    for idx, row in final_state.iterrows():
        name = row["name"]
        status = row["status"]
        assert status == "done", f"Node {name} had unexpected status {status}"
        artifacts = row["artifacts"]
        assert artifacts == [f"{name}.output.parquet"]

    # the bucket id is the first folder in the tmp_path
    bucket_dir = next(local_dir.iterdir())
    assert run_id == bucket_dir.name

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 10
    output_file = Path(local_dir, bucket_dir, "multiply-data-by-10.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 100
    output_file = Path(
        local_dir, bucket_dir, "multiply-data-by-10-again.output.parquet"
    )
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


@pytest.mark.asyncio
async def test_run_workflow_multi_nodes(tmp_path, workflow_multi_nodes):
    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_multi_nodes)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "original_input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )

    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    for idx, row in final_state.iterrows():
        name = row["name"]
        status = row["status"]
        assert status == "done", f"Node {name} had unexpected status {status}"
        artifacts = row["artifacts"]
        assert artifacts == [f"{name}.output.parquet"]

    # the bucket id is the first folder in the tmp_path
    bucket_dir = next(local_dir.iterdir())
    assert run_id == bucket_dir.name

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 10
    output_file = Path(local_dir, bucket_dir, "multiply-data-by-10.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 100
    output_file = Path(
        local_dir, bucket_dir, "multiply-data-by-10-again.output.parquet"
    )
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 100
    expected_df = expected_df.rename(columns={"col1": "colA"})
    output_file = Path(local_dir, bucket_dir, "rename-col1-to-colA.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)

    # Build expected dataframe with new column naming pattern
    # With source prefixes for duplicate columns
    df0 = pd.read_csv("tests/data/simple.csv")
    df0.columns = ["input_orig.col1", "input_orig.col2"]  # Prefixed due to duplicates

    df1 = pd.read_csv("tests/data/simple.csv")
    df1["col1"] *= 10
    df1.columns = ["input_step1.col1", "input_step1.col2"]  # Prefixed due to duplicates

    df2 = pd.read_csv("tests/data/simple.csv")
    df2["col1"] *= 10 * 10
    df2.columns = ["input_step2.col1", "input_step2.col2"]  # Prefixed due to duplicates

    df3 = pd.read_csv("tests/data/simple.csv")
    df3["col1"] *= 10 * 10
    df3 = df3.rename(columns={"col1": "colA"})
    df3.columns = ["colA", "input_step3.col2"]  # colA is unique, col2 is prefixed

    expected_df = pd.concat([df0, df1, df2, df3], axis=1)
    output_file = Path(local_dir, bucket_dir, "zip-orig-input-with-new.output.parquet")
    actual_df = pd.read_parquet(output_file)
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(expected_df)
        print(actual_df)
    assert expected_df.equals(actual_df)

    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 10 / 2
    output_file = Path(local_dir, bucket_dir, "divide-10x-data-by-2.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


@pytest.mark.asyncio
async def test_run_workflow_multi_nodes_metadata_template(
    tmp_path, workflow_multi_nodes_with_template
):
    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_multi_nodes_with_template)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "original_input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        },
        # this multiplier value is referenced in the workflow as a template value
        metadata={
            "global": {
                "test_value": "col1 * 42",
            }
        },
    )

    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    for idx, row in final_state.iterrows():
        name = row["name"]
        status = row["status"]
        assert status == "done", f"Node {name} had unexpected status {status}"
        artifacts = row["artifacts"]
        assert artifacts == [f"{name}.output.parquet"]

    # the bucket id is the first folder in the tmp_path
    bucket_dir = next(local_dir.iterdir())
    assert run_id == bucket_dir.name

    # only need to check last node. applies template value on top of previous arbitrary formula.
    expected_df = pd.read_csv("tests/data/simple.csv")
    expected_df["col1"] *= 10 / 2 * 42
    output_file = Path(
        local_dir, bucket_dir, "override-data-with-template-constant.output.parquet"
    )
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)


# TODO: add a test for a node which contains multiple outputs

# TODO: add a test where a node raises an exception.
# verify that downstream nodes are marked as errored and no output is saved.


# ============================================================================
# TIMING AND LOG CAPTURE TESTS
# ============================================================================


@pytest.mark.asyncio
async def test_state_has_timing_and_execution_log(tmp_path, workflow_one_node):
    """Test that the state DataFrame has timing and execution_log columns populated after execution."""
    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_one_node)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )

    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)

    # Verify columns exist
    assert "started_at" in final_state.columns
    assert "finished_at" in final_state.columns
    assert "execution_log" in final_state.columns

    for idx, row in final_state.iterrows():
        assert row["status"] == "done", f"Node {row['name']} had unexpected status"

        # Verify timing values are valid ISO timestamps
        started = row["started_at"]
        finished = row["finished_at"]
        assert started is not None, "started_at should not be None for a completed node"
        assert (
            finished is not None
        ), "finished_at should not be None for a completed node"

        # Parse to verify they are valid ISO format
        started_dt = datetime.datetime.fromisoformat(started)
        finished_dt = datetime.datetime.fromisoformat(finished)
        assert started_dt <= finished_dt, "started_at should be <= finished_at"

        # execution_log should be a string (empty for successful nodes when
        # only INFO/DEBUG logs are emitted, since root logger level filters them)
        assert isinstance(row["execution_log"], str)


@pytest.mark.asyncio
async def test_state_records_timing_on_error(tmp_path):
    """Test that errored nodes have timing and execution_log populated."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    @define_tool(
        required_input_sources=["input"],
        register=False,
    )
    def error_timing_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("error_timing_tool"),
    ) -> ServiceMessage:
        """Tool that raises an error for testing timing capture."""
        raise RuntimeError("Intentional error for timing test")

    try:
        register_tool("error_timing_tool", error_timing_tool)

        workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: error-timing-test-
spec:
  entrypoint: main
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
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {}}
                - name: node_type
                  value: error_timing_tool
"""
        local_dir = Path(tmp_path, ".local_object_store")
        obj_store = LocalObjectStore(local_dir=str(local_dir))

        test_df = pd.DataFrame({"col1": [1, 2, 3]})
        svc_msg = ServiceMessage(
            data={"input": ServiceData(uri="input.csv", dataframe=test_df)}
        )

        buf = io.StringIO()
        buf.write(workflow_str)
        buf.seek(0)

        run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)

        # The node should be errored
        assert len(final_state) == 1
        row = final_state.iloc[0]
        assert row["status"] == "error"

        # Timing should be populated
        assert row["started_at"] is not None
        assert row["finished_at"] is not None

        started_dt = datetime.datetime.fromisoformat(row["started_at"])
        finished_dt = datetime.datetime.fromisoformat(row["finished_at"])
        assert started_dt <= finished_dt

        # execution_log should contain the error text and traceback
        assert row["execution_log"] is not None
        assert "Intentional error for timing test" in row["execution_log"]
        # Verify logger.error messages are captured (validates error path log ordering)
        assert "Error running node" in row["execution_log"]
        assert "Stack trace:" in row["execution_log"]
        # Verify traceback is appended
        assert "RuntimeError" in row["execution_log"]

    finally:
        unregister_tool("error_timing_tool")


@pytest.mark.asyncio
async def test_log_capture_isolates_concurrent_nodes(tmp_path):
    """Test that log capture isolates logs between concurrent nodes."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    @define_tool(
        required_input_sources=[],
        required_parameters=["marker"],
        register=False,
    )
    def log_marker_tool_a(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("log_marker_tool_a"),
    ) -> ServiceMessage:
        """Tool that logs a unique marker string."""
        marker = config.parameters["marker"]
        logger.warning(f"MARKER_A_{marker}")
        df = pd.DataFrame({"result": [marker]})
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    @define_tool(
        required_input_sources=[],
        required_parameters=["marker"],
        register=False,
    )
    def log_marker_tool_b(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("log_marker_tool_b"),
    ) -> ServiceMessage:
        """Tool that logs a different unique marker string."""
        marker = config.parameters["marker"]
        logger.warning(f"MARKER_B_{marker}")
        df = pd.DataFrame({"result": [marker]})
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    try:
        register_tool("log_marker_tool_a", log_marker_tool_a)
        register_tool("log_marker_tool_b", log_marker_tool_b)

        # Two independent root nodes that run concurrently
        workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: log-isolation-test-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: node-a
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {},
                    "parameters": {"marker": "ALPHA"}}
                - name: node_type
                  value: log_marker_tool_a
          - name: node-b
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {},
                    "parameters": {"marker": "BETA"}}
                - name: node_type
                  value: log_marker_tool_b
"""
        local_dir = Path(tmp_path, ".local_object_store")
        obj_store = LocalObjectStore(local_dir=str(local_dir))

        svc_msg = ServiceMessage(data={})

        buf = io.StringIO()
        buf.write(workflow_str)
        buf.seek(0)

        run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)

        assert len(final_state) == 2
        for _, row in final_state.iterrows():
            assert row["status"] == "done", f"Node {row['name']} had unexpected status"

        # Get logs for each node
        node_a_row = final_state[final_state["name"] == "node-a"].iloc[0]
        node_b_row = final_state[final_state["name"] == "node-b"].iloc[0]

        log_a = node_a_row["execution_log"]
        log_b = node_b_row["execution_log"]

        # Node A's log should contain its marker but not node B's
        assert "MARKER_A_ALPHA" in log_a
        assert "MARKER_B_BETA" not in log_a

        # Node B's log should contain its marker but not node A's
        assert "MARKER_B_BETA" in log_b
        assert "MARKER_A_ALPHA" not in log_b

    finally:
        unregister_tool("log_marker_tool_a")
        unregister_tool("log_marker_tool_b")


@pytest.mark.asyncio
async def test_run_workflow_auto_inputs():
    # Tests the auto input generation feature of the workflow engine.

    workflow_str = """
---
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: Test Auto Inputs
  annotations:
    description: ''
spec:
  onExit: display-debug
  ttlStrategy:
    secondsAfterCompletion: 86400
  imagePullSecrets:
  - name: github-argo
  arguments:
    parameters:
    - name: base-image
      value: example.com/common_core
    - name: config
      value: "{}"
    - name: metadata
      value: "{}"
    - name: logging_level
      value: INFO
  volumeClaimTemplates:
  - metadata:
      name: workdir
    spec:
      accessModes:
      - ReadWriteOnce
      resources:
        requests:
          storage: 1Gi
  entrypoint: main
  templates:
  - name: display-debug
    dag:
      tasks:
      - name: display-debug
        templateRef:
          name: eai-views
          template: eai-debug
  - name: main
    dag:
      tasks:
      - name: gen_input
        templateRef:
          name: eai-tools
          template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters": {"dataframe_data_list": {"col1": ["Hello World!"]}},
              "input_sources": {}}'
          - name: node_type
            value: transform_generate_dataframe
          - name: dependencies
            value: "[]"
        dependencies: []
      - name: test_formula
        templateRef:
          name: eai-tools
          template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters": {"dataframe_column_name": "Formula1", "dataframe_formula":
              "''Another Value''"}, "input_sources": {}}'
          - name: node_type
            value: transform_apply_formula
          - name: dependencies
            value: '["gen_input"]'
        dependencies:
        - gen_input
"""
    local_dir = Path("./.local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_str)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )
    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    for idx, row in final_state.iterrows():
        name = row["name"]
        status = row["status"]
        assert status == "done", f"Node {name} had unexpected status {status}"
        artifacts = row["artifacts"]
        assert artifacts == [f"{name}.output.parquet"]

    bucket_dir = run_id

    # only need to check last node. applies template value on top of previous arbitrary formula.
    expected_df = pd.DataFrame(
        {"col1": ["Hello World!"], "Formula1": ["Another Value"]}
    )

    output_file = Path(local_dir, bucket_dir, "test_formula.output.parquet")
    actual_df = pd.read_parquet(output_file)
    assert expected_df.equals(actual_df)
    pass


@pytest.mark.asyncio
async def test_run_workflow_auto_inputs_multi_input():
    # Tests the auto input generation feature of the workflow engine.
    # Verifies that it failes with multiple input sources.

    workflow_str = """
---
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: Test Auto Inputs
  annotations:
    description: ''
spec:
  onExit: display-debug
  ttlStrategy:
    secondsAfterCompletion: 86400
  imagePullSecrets:
  - name: github-argo
  arguments:
    parameters:
    - name: base-image
      value: example.com/common_core
    - name: config
      value: "{}"
    - name: metadata
      value: "{}"
    - name: logging_level
      value: INFO
  volumeClaimTemplates:
  - metadata:
      name: workdir
    spec:
      accessModes:
      - ReadWriteOnce
      resources:
        requests:
          storage: 1Gi
  entrypoint: main
  templates:
  - name: display-debug
    dag:
      tasks:
      - name: display-debug
        templateRef:
          name: eai-views
          template: eai-debug
  - name: main
    dag:
      tasks:
      - name: gen_input_1
        templateRef:
          name: eai-tools
          template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters": {"dataframe_data_list": {"col1": ["Hello World!"]}},
              "input_sources": {}}'
          - name: node_type
            value: transform_generate_dataframe
          - name: dependencies
            value: "[]"
        dependencies: []
      - name: gen_input_2
        templateRef:
          name: eai-tools
          template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters": {"dataframe_data_list": {"col1": ["Hello World!"]}},
              "input_sources": {}}'
          - name: node_type
            value: transform_generate_dataframe
          - name: dependencies
            value: "[]"
        dependencies: []
      - name: test_formula
        templateRef:
          name: eai-tools
          template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters": {"dataframe_column_name": "Formula1", "dataframe_formula":
              "''Another Value''"}, "input_sources": {}}'
          - name: node_type
            value: transform_apply_formula
          - name: dependencies
            value: '["gen_input_1", "gen_input_2"]'
        dependencies:
        - gen_input_1
        - gen_input_2
"""
    local_dir = Path("./.local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)
    buf = io.StringIO()
    buf.write(workflow_str)
    buf.seek(0)
    svc_msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="simple.csv", dataframe=pd.read_csv("tests/data/simple.csv")
            )
        }
    )
    run_id, final_state = await load_and_run_workflow(buf, svc_msg, obj_store)
    # Expect the workflow to fail due to multiple input sources
    assert (
        final_state.iloc[2]["status"] == "error"
    ), f"Expected error status for node 'test_formula', got {final_state.iloc[2]['status']}"
    pass


# ============================================================================
# ASYNC TOOL TESTS - Testing async tool support in realtime engine
# ============================================================================


@pytest.mark.asyncio
async def test_async_tool_with_run_tool_node():
    """Test that async tools work correctly with run_tool_node."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    # Define an async tool for testing
    @define_tool(
        required_input_sources=["input"],
        required_parameters=["column_name"],
        register=False,  # Don't auto-register
    )
    async def async_mul_2x(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("async_mul_2x"),
    ) -> ServiceMessage:
        """Async tool that multiplies a column by 2."""

        # Add small delay to ensure it's truly async
        await asyncio.sleep(0.01)

        df = msg.data[config.input_sources["input"]].dataframe.copy()
        column_name = config.parameters["column_name"]

        if column_name not in df.columns:
            raise ValueError(f"Column '{column_name}' not found in dataframe")

        df[column_name] = df[column_name] * 2

        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    try:
        # Register the async tool
        register_tool("async_mul_2x", async_mul_2x)

        # Create test data
        test_df = pd.DataFrame({"values": [10, 20, 30], "other": ["a", "b", "c"]})
        msg = ServiceMessage(
            data={"test_input": ServiceData(uri="test.csv", dataframe=test_df)}
        )
        config = ServiceConfig(
            input_sources={"input": "test_input"}, parameters={"column_name": "values"}
        )

        # Run the async tool through run_tool_node
        result = await run_tool_node("async_mul_2x", config, msg)

        # Verify results
        assert result is not None
        assert "output" in result.data
        result_df = result.data["output"].dataframe

        # Check that values were multiplied by 2
        assert list(result_df["values"]) == [20, 40, 60]
        assert list(result_df["other"]) == ["a", "b", "c"]

    finally:
        # Clean up registry
        unregister_tool("async_mul_2x")


@pytest.mark.asyncio
async def test_async_tool_in_workflow(tmp_path):
    """Test that async tools work correctly within workflows."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    # Define an async tool for testing
    @define_tool(
        required_input_sources=["input"],
        required_parameters=["multiplier"],
        register=False,
    )
    async def async_multiply(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("async_multiply"),
    ) -> ServiceMessage:
        """Async tool that multiplies col1 by a parameter."""

        await asyncio.sleep(0.01)  # Ensure async behavior

        df = msg.data[config.input_sources["input"]].dataframe.copy()
        multiplier = config.parameters.get("multiplier", 1)

        if "col1" in df.columns:
            df["col1"] = df["col1"] * multiplier

        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    try:
        # Register the async tool
        register_tool("async_multiply", async_multiply)

        # Define workflow using async tool
        workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: async-tool-test-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: multiply-async
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {"multiplier": 5}}
                - name: node_type
                  value: async_multiply
"""

        # Setup and run workflow
        local_dir = Path(tmp_path, ".local_object_store")
        obj_store = LocalObjectStore(local_dir=str(local_dir))

        # Write workflow to a temp file
        workflow_file = tmp_path / "workflow.yaml"
        workflow_file.write_text(workflow_str)

        test_df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        svc_msg = ServiceMessage(
            data={"input": ServiceData(uri="input.csv", dataframe=test_df)}
        )

        run_id, final_state = await load_and_run_workflow(
            str(workflow_file), svc_msg, obj_store
        )

        # Verify workflow completed successfully
        assert len(final_state) == 1
        assert final_state.iloc[0]["status"] == "done"
        assert final_state.iloc[0]["name"] == "multiply-async"

        # Verify output
        bucket_dir = next(local_dir.iterdir())
        output_file = Path(local_dir, bucket_dir, "multiply-async.output.parquet")
        result_df = pd.read_parquet(output_file)

        assert list(result_df["col1"]) == [5, 10, 15]
        assert list(result_df["col2"]) == [4, 5, 6]

    finally:
        unregister_tool("async_multiply")


@pytest.mark.asyncio
async def test_mixed_sync_async_tools_in_workflow(tmp_path):
    """Test workflow with both sync and async tools."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    # Define a sync tool
    @define_tool(
        required_input_sources=["input"],
        required_parameters=["add_value"],
        register=False,
    )
    def sync_add(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("sync_add"),
    ) -> ServiceMessage:
        """Sync tool that adds a value to col1."""
        df = msg.data[config.input_sources["input"]].dataframe.copy()
        add_value = config.parameters.get("add_value", 0)

        if "col1" in df.columns:
            df["col1"] = df["col1"] + add_value

        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    # Define an async tool
    @define_tool(
        required_input_sources=["input"],
        required_parameters=["multiply_value"],
        register=False,
    )
    async def async_multiply_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("async_multiply_tool"),
    ) -> ServiceMessage:
        """Async tool that multiplies col1."""

        await asyncio.sleep(0.01)

        df = msg.data[config.input_sources["input"]].dataframe.copy()
        multiply_value = config.parameters.get("multiply_value", 1)

        if "col1" in df.columns:
            df["col1"] = df["col1"] * multiply_value

        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    try:
        # Register both tools
        register_tool("sync_add", sync_add)
        register_tool("async_multiply_tool", async_multiply_tool)

        # Workflow: sync -> async -> sync
        workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: mixed-sync-async-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: step1-sync-add
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {"add_value": 10}}
                - name: node_type
                  value: sync_add
          - name: step2-async-multiply
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "step1-sync-add.output"},
                    "parameters": {"multiply_value": 3}}
                - name: node_type
                  value: async_multiply_tool
                - name: dependencies
                  value: '["step1-sync-add"]'
            dependencies: [step1-sync-add]
          - name: step3-sync-add-again
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "step2-async-multiply.output"},
                    "parameters": {"add_value": 2}}
                - name: node_type
                  value: sync_add
                - name: dependencies
                  value: '["step2-async-multiply"]'
            dependencies: [step2-async-multiply]
"""

        local_dir = Path(tmp_path, ".local_object_store")
        obj_store = LocalObjectStore(local_dir=str(local_dir))

        # Write workflow to a temp file
        workflow_file = tmp_path / "workflow.yaml"
        workflow_file.write_text(workflow_str)

        test_df = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
        svc_msg = ServiceMessage(
            data={"input": ServiceData(uri="input.csv", dataframe=test_df)}
        )

        run_id, final_state = await load_and_run_workflow(
            str(workflow_file), svc_msg, obj_store
        )

        # Verify all steps completed
        assert len(final_state) == 3
        for idx, row in final_state.iterrows():
            assert row["status"] == "done", f"Step {row['name']} failed"

        # Verify final output: (1+10)*3+2=35, (2+10)*3+2=38, (3+10)*3+2=41
        bucket_dir = next(local_dir.iterdir())
        output_file = Path(local_dir, bucket_dir, "step3-sync-add-again.output.parquet")
        result_df = pd.read_parquet(output_file)

        assert list(result_df["col1"]) == [35, 38, 41]

    finally:
        unregister_tool("sync_add")
        unregister_tool("async_multiply_tool")


@pytest.mark.asyncio
async def test_async_tool_error_handling():
    """Test error handling for async tools."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    @define_tool(
        required_input_sources=["input"],
        required_parameters=["error_type"],
        register=False,
    )
    async def async_error_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("async_error_tool"),
    ) -> ServiceMessage:
        """Async tool that raises an error."""

        await asyncio.sleep(0.01)

        error_type = config.parameters.get("error_type", "value")

        if error_type == "value":
            raise ValueError("Test async error")
        elif error_type == "key":
            raise KeyError("Test async key error")
        else:
            raise RuntimeError("Test async runtime error")

    try:
        register_tool("async_error_tool", async_error_tool)

        test_df = pd.DataFrame({"col1": [1, 2, 3]})
        msg = ServiceMessage(
            data={"input": ServiceData(uri="test.csv", dataframe=test_df)}
        )
        config = ServiceConfig(
            input_sources={"input": "input"}, parameters={"error_type": "value"}
        )

        # Verify error is properly raised
        with pytest.raises(ValueError, match="Test async error"):
            await run_tool_node("async_error_tool", config, msg)

        # Test with different error type
        config.parameters["error_type"] = "key"
        with pytest.raises(KeyError, match="Test async key error"):
            await run_tool_node("async_error_tool", config, msg)

    finally:
        unregister_tool("async_error_tool")


@pytest.mark.asyncio
async def test_async_tool_with_multiple_outputs():
    """Test async tool that returns multiple outputs."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger

    @define_tool(
        required_input_sources=["input"],
        optional_parameters=["split_column"],
        register=False,
    )
    async def async_split_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("async_split_tool"),
    ) -> ServiceMessage:
        """Async tool that splits data into multiple outputs."""

        await asyncio.sleep(0.01)

        df = msg.data[config.input_sources["input"]].dataframe

        # Split into even and odd rows
        df_even = df.iloc[::2].copy()
        df_odd = df.iloc[1::2].copy()

        # Also create a summary
        summary_df = pd.DataFrame(
            {
                "total_rows": [len(df)],
                "even_rows": [len(df_even)],
                "odd_rows": [len(df_odd)],
            }
        )

        return ServiceMessage(
            metadata=msg.metadata,
            data={
                "even": ServiceData(uri="about:blank", dataframe=df_even),
                "odd": ServiceData(uri="about:blank", dataframe=df_odd),
                "summary": ServiceData(uri="about:blank", dataframe=summary_df),
            },
        )

    try:
        register_tool("async_split_tool", async_split_tool)

        test_df = pd.DataFrame({"id": [1, 2, 3, 4, 5], "value": [10, 20, 30, 40, 50]})
        msg = ServiceMessage(
            data={"input": ServiceData(uri="test.csv", dataframe=test_df)}
        )
        config = ServiceConfig(input_sources={"input": "input"}, parameters={})

        result = await run_tool_node("async_split_tool", config, msg)

        # Verify all outputs exist
        assert "even" in result.data
        assert "odd" in result.data
        assert "summary" in result.data

        # Verify even rows (indices 0, 2, 4)
        even_df = result.data["even"].dataframe
        assert list(even_df["id"]) == [1, 3, 5]
        assert list(even_df["value"]) == [10, 30, 50]

        # Verify odd rows (indices 1, 3)
        odd_df = result.data["odd"].dataframe
        assert list(odd_df["id"]) == [2, 4]
        assert list(odd_df["value"]) == [20, 40]

        # Verify summary
        summary_df = result.data["summary"].dataframe
        assert summary_df["total_rows"].iloc[0] == 5
        assert summary_df["even_rows"].iloc[0] == 3
        assert summary_df["odd_rows"].iloc[0] == 2

    finally:
        unregister_tool("async_split_tool")


@pytest.mark.asyncio
async def test_dtype_preservation_complex_types(tmp_path):
    """Test that complex types (JSON strings, dicts, lists) are preserved through Parquet."""
    from common_core.tools.tool_decorator import define_tool
    from common_core.utils.tool_registry import register_tool, unregister_tool
    from common_core.utils.parquet_serialization import load_dataframe_from_parquet
    from logging import Logger
    from common_core.tools.tool_utilities import get_logger
    import json

    # Define a simple passthrough tool
    @define_tool(
        required_input_sources=["input"],
        register=False,
    )
    def passthrough_tool(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: Logger = get_logger("passthrough_tool"),
    ) -> ServiceMessage:
        """Simple tool that passes through the data unchanged."""
        df = msg.data[config.input_sources["input"]].dataframe.copy()
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=df)},
        )

    try:
        register_tool("passthrough_tool", passthrough_tool)

        # Create test data with various complex types
        # Note: Parquet doesn't support mixed-type lists (e.g., ["a", 1, True])
        # Such data should be serialized to JSON strings before saving to Parquet
        test_data = {
            "id": [1, 2, 3],
            "json_string": [
                '{"key": "value1"}',
                '{"key": "value2"}',
                '{"key": "value3"}',
            ],
            "dict_col": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25},
                {"name": "Charlie", "age": 35},
            ],
            "list_int": [
                [1, 2, 3],
                [4, 5, 6],
                [7, 8, 9],
            ],
            "list_str": [
                ["a", "b", "c"],
                ["d", "e", "f"],
                ["g", "h", "i"],
            ],
            "nested_dict": [
                {"user": {"name": "Alice", "id": 1}},
                {"user": {"name": "Bob", "id": 2}},
                {"user": {"name": "Charlie", "id": 3}},
            ],
        }
        test_df = pd.DataFrame(test_data)

        # Store original types
        original_dtypes = test_df.dtypes.to_dict()
        original_json_strings = test_df["json_string"].tolist()
        original_dicts = test_df["dict_col"].tolist()
        original_list_int = test_df["list_int"].tolist()
        original_list_str = test_df["list_str"].tolist()
        original_nested = test_df["nested_dict"].tolist()

        # Define workflow
        workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: dtype-test-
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
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {}}
                - name: node_type
                  value: passthrough_tool
"""

        # Setup and run workflow
        local_dir = Path(tmp_path, ".local_object_store")
        obj_store = LocalObjectStore(local_dir=str(local_dir))

        workflow_file = tmp_path / "workflow.yaml"
        workflow_file.write_text(workflow_str)

        svc_msg = ServiceMessage(
            data={"input": ServiceData(uri="input", dataframe=test_df)}
        )

        run_id, final_state = await load_and_run_workflow(
            str(workflow_file), svc_msg, obj_store
        )

        # Verify workflow completed successfully
        assert len(final_state) == 1
        assert final_state.iloc[0]["status"] == "done"

        # Read output and verify types are preserved
        bucket_dir = next(local_dir.iterdir())
        output_file = Path(local_dir, bucket_dir, "passthrough-node.output.parquet")
        result_df, _ = load_dataframe_from_parquet(str(output_file))

        # Check that dtypes match (object type for complex types)
        assert result_df.dtypes.to_dict() == original_dtypes

        # Verify JSON strings are still strings and can be parsed
        result_json_strings = result_df["json_string"].tolist()
        assert result_json_strings == original_json_strings
        for json_str in result_json_strings:
            assert isinstance(json_str, str)
            # Verify it's valid JSON
            parsed = json.loads(json_str)
            assert isinstance(parsed, dict)
            assert "key" in parsed

        # Verify dicts are preserved
        result_dicts = result_df["dict_col"].tolist()
        assert result_dicts == original_dicts
        for d in result_dicts:
            assert isinstance(d, dict)
            assert "name" in d and "age" in d

        # Verify integer lists are perfectly preserved (type AND values)
        result_list_int = result_df["list_int"].tolist()
        assert result_list_int == original_list_int
        for lst in result_list_int:
            # With JSON serialization, lists stay as lists!
            assert isinstance(lst, list)
            assert len(lst) == 3
            assert all(isinstance(x, int) for x in lst)

        # Verify string lists are perfectly preserved (type AND values)
        result_list_str = result_df["list_str"].tolist()
        assert result_list_str == original_list_str
        for lst in result_list_str:
            # With JSON serialization, lists stay as lists!
            assert isinstance(lst, list)
            assert len(lst) == 3
            assert all(isinstance(x, str) for x in lst)

        # Verify nested dicts are preserved
        result_nested = result_df["nested_dict"].tolist()
        assert result_nested == original_nested
        for d in result_nested:
            assert isinstance(d, dict)
            assert "user" in d
            assert isinstance(d["user"], dict)
            assert "name" in d["user"] and "id" in d["user"]

        # Verify integer column maintains int type
        assert result_df["id"].dtype == test_df["id"].dtype
        assert list(result_df["id"]) == [1, 2, 3]

    finally:
        unregister_tool("passthrough_tool")


@pytest.mark.asyncio
async def test_join_operations_preserve_complex_types(tmp_path):
    """Test that complex types are preserved through various join operations and Parquet serialization."""
    from common_core.utils.parquet_serialization import load_dataframe_from_parquet
    from pathlib import Path

    local_dir = Path(tmp_path, ".local_object_store")
    obj_store = LocalObjectStore(local_dir=local_dir)

    # Create left DataFrame with complex types
    left_df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "list_int": [
                [10, 20, 30],
                [40, 50, 60],
                [70, 80, 90],
            ],
            "dict_col": [
                {"name": "Alice", "age": 30},
                {"name": "Bob", "age": 25},
                {"name": "Charlie", "age": 35},
            ],
        }
    )

    # Create right DataFrame with complex types
    right_df = pd.DataFrame(
        {
            "id": [2, 3, 4],
            "list_str": [
                ["a", "b", "c"],
                ["d", "e", "f"],
                ["g", "h", "i"],
            ],
            "nested_col": [
                {"user": {"name": "User2", "id": 2}, "tags": ["tag1", "tag2"]},
                {"user": {"name": "User3", "id": 3}, "tags": ["tag3", "tag4"]},
                {"user": {"name": "User4", "id": 4}, "tags": ["tag5", "tag6"]},
            ],
        }
    )

    # Test 1: ZIP (horizontal concatenation)
    workflow_zip = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-join-zip-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: join-zip-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"left": "left", "right": "right"},
                    "parameters": {}}
                - name: node_type
                  value: join_zip_dataframes
"""
    workflow_file = Path(tmp_path, "workflow_zip.yaml")
    with open(workflow_file, "w") as f:
        f.write(workflow_zip)

    svc_msg = ServiceMessage(
        data={
            "left": ServiceData(uri="left", dataframe=left_df),
            "right": ServiceData(uri="right", dataframe=right_df),
        }
    )

    run_id, final_state = await load_and_run_workflow(
        str(workflow_file), svc_msg, obj_store
    )

    # Verify zip join preserves types
    assert final_state.iloc[0]["status"] == "done"
    bucket_dir = next(local_dir.iterdir())
    output_file = Path(local_dir, bucket_dir, "join-zip-node.output.parquet")
    result_df, _ = load_dataframe_from_parquet(str(output_file))

    # Verify lists are still lists (not numpy arrays)
    assert all(isinstance(lst, list) for lst in result_df["list_int"].tolist())
    # Verify dicts are still dicts
    assert all(isinstance(d, dict) for d in result_df["dict_col"].tolist())
    # Verify nested structures preserved
    assert all(isinstance(d, dict) for d in result_df["nested_col"].tolist())

    # Test 2: INNER JOIN (on id column)
    workflow_inner = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-join-inner-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: join-inner-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"left": "left", "right": "right"},
                    "parameters": {"dataframe_left_on_list": "id", "dataframe_right_on_list": "id"}}
                - name: node_type
                  value: join_inner_dataframes
"""
    workflow_file_inner = Path(tmp_path, "workflow_inner.yaml")
    with open(workflow_file_inner, "w") as f:
        f.write(workflow_inner)

    # Clear the object store for new workflow
    import shutil

    shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    obj_store = LocalObjectStore(local_dir=local_dir)

    # Re-create the service message with fresh data for the new workflow
    svc_msg_inner = ServiceMessage(
        data={
            "left": ServiceData(uri="left", dataframe=left_df),
            "right": ServiceData(uri="right", dataframe=right_df),
        }
    )

    run_id, final_state = await load_and_run_workflow(
        str(workflow_file_inner), svc_msg_inner, obj_store
    )

    # Verify inner join preserves types
    assert final_state.iloc[0]["status"] == "done"
    bucket_dir = next(local_dir.iterdir())
    output_file = Path(local_dir, bucket_dir, "join-inner-node.output.parquet")
    result_df, _ = load_dataframe_from_parquet(str(output_file))

    # Inner join should have 2 rows (id 2 and 3)
    assert len(result_df) == 2
    # Verify list VALUES preserved (pandas merge may convert list→ndarray, but values should match)
    result_lists = result_df["list_int"].tolist()
    # Convert any ndarrays to lists for comparison
    result_lists = [
        lst.tolist() if hasattr(lst, "tolist") else lst for lst in result_lists
    ]
    assert result_lists == [[40, 50, 60], [70, 80, 90]]
    # Verify dicts preserved
    result_dicts = result_df["dict_col"].tolist()
    assert all(isinstance(d, dict) for d in result_dicts)
    assert result_dicts[0] == {"name": "Bob", "age": 25}
    assert result_dicts[1] == {"name": "Charlie", "age": 35}
    # Verify nested VALUES from right side preserved
    result_nested = result_df["nested_col"].tolist()
    # Nested dicts may have nested arrays, verify structure
    assert len(result_nested) == 2
    for nested in result_nested:
        assert isinstance(nested, dict)
        assert "user" in nested
        assert isinstance(nested["user"], dict)

    # Test 3: LEFT JOIN (tests NaN handling in complex types)
    workflow_left = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-join-left-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: join-left-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"left": "left", "right": "right"},
                    "parameters": {"dataframe_left_on_list": "id", "dataframe_right_on_list": "id"}}
                - name: node_type
                  value: join_left_dataframes
"""
    workflow_file_left = Path(tmp_path, "workflow_left.yaml")
    with open(workflow_file_left, "w") as f:
        f.write(workflow_left)

    # Clear the object store for new workflow
    shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    obj_store = LocalObjectStore(local_dir=local_dir)

    # Re-create the service message with fresh data for the new workflow
    svc_msg_left = ServiceMessage(
        data={
            "left": ServiceData(uri="left", dataframe=left_df),
            "right": ServiceData(uri="right", dataframe=right_df),
        }
    )

    run_id, final_state = await load_and_run_workflow(
        str(workflow_file_left), svc_msg_left, obj_store
    )

    # Verify left join preserves types
    assert final_state.iloc[0]["status"] == "done"
    bucket_dir = next(local_dir.iterdir())
    output_file = Path(local_dir, bucket_dir, "join-left-node.output.parquet")
    result_df, _ = load_dataframe_from_parquet(str(output_file))

    # Left join should have 3 rows (all from left)
    assert len(result_df) == 3
    # Verify list VALUES preserved (pandas merge may convert list→ndarray)
    result_lists = result_df["list_int"].tolist()
    # Convert any ndarrays to lists for comparison
    result_lists = [
        lst.tolist() if hasattr(lst, "tolist") else lst for lst in result_lists
    ]
    assert result_lists == [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
    # Verify dicts preserved
    result_dicts = result_df["dict_col"].tolist()
    non_null_dicts = [d for d in result_dicts if not pd.isna(d)]
    assert all(isinstance(d, dict) for d in non_null_dicts)
    assert len(non_null_dicts) == 3  # All 3 dict values should be preserved

    # Test 4: UNION (vertical concatenation)
    workflow_union = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: test-join-union-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: join-union-node
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input1": "input1", "input2": "input2"},
                    "parameters": {}}
                - name: node_type
                  value: join_union_dataframes
"""
    workflow_file_union = Path(tmp_path, "workflow_union.yaml")
    with open(workflow_file_union, "w") as f:
        f.write(workflow_union)

    # Create two DataFrames with same schema for union
    union_df1 = pd.DataFrame(
        {
            "id": [1, 2],
            "list_col": [[1, 2], [3, 4]],
            "dict_col": [{"a": 1}, {"b": 2}],
        }
    )
    union_df2 = pd.DataFrame(
        {
            "id": [3, 4],
            "list_col": [[5, 6], [7, 8]],
            "dict_col": [{"c": 3}, {"d": 4}],
        }
    )

    # Clear the object store for new workflow
    shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    obj_store = LocalObjectStore(local_dir=local_dir)

    svc_msg_union = ServiceMessage(
        data={
            "input1": ServiceData(uri="input1", dataframe=union_df1),
            "input2": ServiceData(uri="input2", dataframe=union_df2),
        }
    )

    run_id, final_state = await load_and_run_workflow(
        str(workflow_file_union), svc_msg_union, obj_store
    )

    # Verify union preserves types
    assert final_state.iloc[0]["status"] == "done"
    bucket_dir = next(local_dir.iterdir())
    output_file = Path(local_dir, bucket_dir, "join-union-node.output.parquet")
    result_df, _ = load_dataframe_from_parquet(str(output_file))

    # Union should have 4 rows
    assert len(result_df) == 4
    # Verify list VALUES preserved (union may preserve lists better than merge)
    result_lists = result_df["list_col"].tolist()
    # Convert any ndarrays to lists for comparison
    result_lists = [
        lst.tolist() if hasattr(lst, "tolist") else lst for lst in result_lists
    ]
    assert result_lists == [[1, 2], [3, 4], [5, 6], [7, 8]]
    # Verify dicts preserved
    result_dicts = result_df["dict_col"].tolist()
    assert all(isinstance(d, dict) for d in result_dicts)
    expected_dicts = [{"a": 1}, {"b": 2}, {"c": 3}, {"d": 4}]
    assert result_dicts == expected_dicts
