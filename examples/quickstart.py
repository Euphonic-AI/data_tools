"""Quickstart demo for common_core.

Runs entirely offline: no database, cloud account or API key is needed.

It shows the two main ways to use the library:

1. Calling individual tools from Python (generate -> filter -> aggregate).
2. Running a multi-step workflow (a DAG of tools described in YAML) with the
   local workflow engine.

Run it from the repository root:

    pdm run python examples/quickstart.py
"""

# standard library
import tempfile
from pathlib import Path

# third party
import pandas as pd

# local
from common_core.data_classes.base_classes import ServiceConfig, ServiceData, ServiceMessage
from common_core.utils.logging_config import configure_logging
from common_core.utils.tool_registry import get_all_tools, get_tool

SALES = {
    "region": ["north", "north", "south", "south", "east", "east", "west"],
    "rep": ["ana", "ben", "cai", "dee", "eli", "fay", "gus"],
    "deals": [12, 7, 3, 15, 9, 4, 11],
    "revenue": [120_000, 64_000, 21_000, 180_000, 95_000, 30_000, 99_000],
}


def part_1_call_tools_directly() -> None:
    """Chain three tools by passing each tool's output to the next."""
    print("=" * 72)
    print("Part 1: calling tools directly")
    print("=" * 72)
    # Every tool has the same signature: tool(msg: ServiceMessage, config: ServiceConfig)
    # and returns a ServiceMessage whose data["output"] wraps a pandas DataFrame.
    generate = get_tool("transform_generate_dataframe")
    print(f"{len(get_all_tools())} tools are registered.\n")
    result = generate(
        ServiceMessage(),
        ServiceConfig(parameters={"dataframe_data_list": SALES}),
    )
    print("Generated input:")
    print(result.data["output"].dataframe, "\n")

    filter_tool = get_tool("transform_filter_dataframe")
    result = filter_tool(
        ServiceMessage(data={"input": result.data["output"]}),
        ServiceConfig(
            input_sources={"input": "input"},
            parameters={"dataframe_formula": "deals >= 5"},
        ),
    )
    print("Filtered with formula 'deals >= 5':")
    print(result.data["output"].dataframe, "\n")

    aggregate = get_tool("transform_aggregate_dataframe")
    result = aggregate(
        ServiceMessage(data={"input": result.data["output"]}),
        ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "dataframe_groupby_column_names_list": ["region"],
                "dataframe_aggregation_functions_dict": {"revenue": "sum", "deals": "sum"},
            },
        ),
    )
    print("Aggregated by region:")
    print(result.data["output"].dataframe, "\n")


# A workflow is an Argo-Workflows-style DAG. Each task names a registered tool
# in its `node_type` parameter and passes the tool's ServiceConfig as JSON.
# `input_sources` wire a task to the outputs of upstream tasks.
WORKFLOW_YAML = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: quickstart-
spec:
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: add-revenue-per-deal
            templateRef: {name: eai-tools, template: eai-tools}
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                     "parameters": {"dataframe_column_name": "revenue_per_deal",
                                    "dataframe_formula": "revenue / deals"}}
                - name: node_type
                  value: transform_apply_formula
          - name: top-performers
            dependencies: [add-revenue-per-deal]
            templateRef: {name: eai-tools, template: eai-tools}
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "add-revenue-per-deal.output"},
                     "parameters": {"dataframe_formula": "revenue_per_deal > 10000"}}
                - name: node_type
                  value: transform_filter_dataframe
"""


def part_2_run_a_workflow() -> None:
    """Run a two-step workflow with the local workflow engine."""
    print("=" * 72)
    print("Part 2: running a workflow locally")
    print("=" * 72)

    with tempfile.TemporaryDirectory() as tmp:
        workflow_path = Path(tmp, "quickstart.yaml")
        workflow_path.write_text(WORKFLOW_YAML)

        run_workflow = get_tool("execute_workflow_file")
        result = run_workflow(
            ServiceMessage(
                data={
                    "input": ServiceData(
                        uri="about:blank", dataframe=pd.DataFrame(SALES)
                    )
                }
            ),
            ServiceConfig(
                input_sources={"input": "input"},
                parameters={
                    "workflow_file_path": str(workflow_path),
                    "workflow_format": "yaml",
                    "ignore_errors": False,
                },
                execution_config={"local_object_store_dir": str(Path(tmp, "store"))},
            ),
        )

    nodes = result.data["nodes"].dataframe
    print("Node status:")
    print(nodes[["name", "nodeType", "phase"]], "\n")
    print("Workflow output (top-performers):")
    # Outputs of terminal nodes are returned under keys prefixed with the node name.
    for key, data in result.data.items():
        if key.startswith("top-performers."):
            print(data.dataframe)


if __name__ == "__main__":
    configure_logging(level="ERROR")
    part_1_call_tools_directly()
    part_2_run_a_workflow()
