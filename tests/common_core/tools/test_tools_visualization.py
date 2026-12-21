# standard library
import pytest
import time
import datetime

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools import tools


def test_transform_render_chart_line(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "render_chart_type": "line",
            "dataframe_x_axis_column_name": "col2",
        },
    )
    results = tools["transform_render_chart"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open("tests/test_results/test_transform_render_chart_line.html", "w") as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_chart_bar(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "render_chart_type": "bar",
            "dataframe_x_axis_column_name": "category",
            "dataframe_y_axis_column_name": "value",
        },
    )
    results = tools["transform_render_chart"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open("tests/test_results/test_transform_render_chart_bar.html", "w") as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_chart_scatter(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple-scatter.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "render_chart_type": "scatter",
            "dataframe_x_axis_column_name": "x",
            "dataframe_y_axis_column_name": "y",
        },
    )
    results = tools["transform_render_chart"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open(
            "tests/test_results/test_transform_render_chart_scatter.html", "w"
        ) as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


# TODO: add additional tests for nodes and edges and missing columns
# TODO: add tests for different layouts
# TODO: verify output more rigorously
def test_transform_render_graph_defaults(output: bool = False):
    msg = ServiceMessage(
        data={
            "input_nodes": ServiceData.from_uri("./tests/data/simple-graph-nodes.csv"),
            "input_edges": ServiceData.from_uri("./tests/data/simple-graph-edges.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input_nodes": "input_nodes", "input_edges": "input_edges"},
        parameters={
            "render_graph_title": "Defaults",
            "render_graph_subtitle": "Euphonic-AI, Inc.",
        },
    )
    results = tools["transform_render_graph"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open(
            "tests/test_results/test_transform_render_graph_defaults.html", "w"
        ) as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_graph_planar(output: bool = False):
    msg = ServiceMessage(
        data={
            "input_nodes": ServiceData.from_uri("./tests/data/simple-graph-nodes.csv"),
            "input_edges": ServiceData.from_uri("./tests/data/simple-graph-edges.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input_nodes": "input_nodes", "input_edges": "input_edges"},
        parameters={
            "render_graph_title": "Planar",
            "render_graph_subtitle": "Euphonic-AI, Inc.",
            "render_graph_layout": "planar",
        },
    )
    results = tools["transform_render_graph"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open(
            "tests/test_results/test_transform_render_graph_planar.html", "w"
        ) as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_graph_multipartite(output: bool = False):
    msg = ServiceMessage(
        data={
            "input_nodes": ServiceData.from_uri("./tests/data/simple-graph-nodes.csv"),
            "input_edges": ServiceData.from_uri("./tests/data/simple-graph-edges.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input_nodes": "input_nodes", "input_edges": "input_edges"},
        parameters={
            "render_graph_title": "Multipartite",
            "render_graph_subtitle": "Euphonic-AI, Inc.",
            "render_graph_layout": "multipartite",
        },
    )
    results = tools["transform_render_graph"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open(
            "tests/test_results/test_transform_render_graph_multipartite.html", "w"
        ) as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_table_html(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"render_format_type": "html"},
    )
    results = tools["transform_render_table"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open("tests/test_results/test_transform_render_table_html.html", "w") as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_table_html_groupby(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank",
                dataframe=pd.DataFrame(
                    {
                        "product": ["Pizza", "Pizza", "Burger", "Burger"],
                        "store": ["Store A", "Store B", "Store A", "Store B"],
                        "sales": [100, 150, 200, 250],
                    }
                ),
            ),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"render_format_type": "html", "group_by_columns_list": ["store"]},
    )
    results = tools["transform_render_table"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (2, 2)
    assert results.data["output"].dataframe.iloc[0, 0] == "Store A"
    assert results.data["output"].dataframe.iloc[1, 0] == "Store B"
    assert "<th>store</th>" not in results.data["output"].dataframe.iloc[0, 1]


def test_transform_render_table_markdown(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"render_format_type": "markdown"},
    )
    results = tools["transform_render_table"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open(
            "tests/test_results/test_transform_render_table_markdown.md", "w"
        ) as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


def test_transform_render_table_markdown_groupby(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData(
                uri="about:blank",
                dataframe=pd.DataFrame(
                    {
                        "product": ["Pizza", "Pizza", "Burger", "Burger"],
                        "store": ["Store A", "Store B", "Store A", "Store B"],
                        "sales": [100, 150, 200, 250],
                    }
                ),
            ),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "render_format_type": "markdown",
            "group_by_columns_list": ["store"],
        },
    )
    results = tools["transform_render_table"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (2, 2)
    assert results.data["output"].dataframe.iloc[0, 0] == "Store A"
    assert results.data["output"].dataframe.iloc[1, 0] == "Store B"


def test_transform_render_table_json(output: bool = False):
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"render_format_type": "json"},
    )
    results = tools["transform_render_table"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open("tests/test_results/test_transform_render_table_json.json", "w") as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


# TODO: Add test for non-unique input nodes
def test_transform_render_sankey(output: bool = False):
    msg = ServiceMessage(
        data={
            "input_nodes": ServiceData.from_uri("./tests/data/simple-graph-nodes.csv"),
            "input_edges": ServiceData.from_uri("./tests/data/simple-graph-edges.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input_nodes": "input_nodes", "input_edges": "input_edges"},
        parameters={
            "render_graph_title": "Sankey",
            "render_graph_subtitle": "Euphonic-AI, Inc.",
            "dataframe_node_value_column_name": "node_group",
            "dataframe_edge_value_column_name": "edge_weight",
        },
    )
    results = tools["transform_render_sankey"](msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 1)

    if output:
        with open("tests/test_results/test_transform_render_sankey.html", "w") as f:
            f.write(results.data["output"].dataframe.iloc[0, 0])


if __name__ == "__main__":
    pass
    test_transform_render_chart_line(True)
    test_transform_render_chart_bar(True)
    test_transform_render_chart_scatter(True)
    test_transform_render_graph_defaults(True)
    test_transform_render_table_html(True)
    test_transform_render_table_markdown(True)
    test_transform_render_graph_multipartite(True)
    test_transform_render_graph_planar(True)
    test_transform_render_sankey(True)
