"""Visualization tools for the common core package."""

# Standard Libraries
from logging import Logger
import base64
from io import BytesIO, StringIO
import uuid

# Third Party Libraries
import pandas as pd
import networkx as nx
import plotly.graph_objects as go

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import column_exists
from common_core.utils.logger_utils import get_logger
from common_core.global_config import theme as global_config_theme


@define_tool(
    required_input_sources=["input"],
    required_parameters=["render_chart_type", "dataframe_x_axis_column_name"],
    optional_parameters=["dataframe_y_axis_column_name"],
    category="render",
    display_name="Render Chart",
    parameter_types={
        "render_chart_type": "str",
        "dataframe_x_axis_column_name": "str",
        "dataframe_y_axis_column_name": "str",
    },
    parameter_enums={
        "render_chart_type": ["line", "bar", "scatter"],
    },
)
def transform_render_chart(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_render_chart"),
) -> ServiceMessage:
    r"""
    Render a chart from a dataframe to HTML.

    ## Function Description
    This function renders a chart from a DataFrame in the input source specified in the 'input' key of the
    `config.input_sources` dictionary.
    It supports line, bar, and scatter charts.

    ### Required Input Sources:
    - input: DataFrame to render as a chart

    ### Required Parameters:
    - render_chart_type: String specifying the type of chart to render.
        - line: renders a line chart.
        - bar: renders a bar chart.
        - scatter: renders a scatter chart.
    - dataframe_x_axis_column_name: String specifying the column name to use for the x-axis.

    ### Optional Parameters:
    - dataframe_y_axis_column_name: String specifying the column name to use for the y-axis.
        Only required for bar and scatter charts.

    ### Returns:
        ServiceMessage: A new message containing the chart as a base64 encoded HTML image in the 'output' key of the
        `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    ### Node Configuration:
    ```json
        [
            {
              "name": "render-chart",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"render_chart_type\": \"line\",\n        \"dataframe_x_axis_column_name\": \"email\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_render_chart"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |output|
    |---|
    |<img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgA..."/>|
    """  # noqa: E501
    output_format: str = config.parameters.get("render_chart_type", "html")
    x_column_name: str = config.parameters.get("dataframe_x_axis_column_name", "")
    y_column_name: str = config.parameters.get("dataframe_y_axis_column_name", "")

    if output_format not in ["line", "bar", "scatter"]:
        logger.critical(f"Invalid output format: {output_format}")
        raise ValueError(f"Invalid output format: {output_format}")

    # Select the columns to display from the input dataframe
    df = msg.data[config.input_sources["input"]].dataframe

    # create chart to image then base64 encode to html
    if output_format == "line":
        chart = df.plot.line(x=x_column_name).get_figure()
    if output_format == "bar":
        chart = df.plot.bar(x=x_column_name, y=y_column_name).get_figure()
    if output_format == "scatter":
        chart = df.plot.scatter(x=x_column_name, y=y_column_name).get_figure()

    # Save the chart to a file then return the base64 encoded image as html string

    buffer = BytesIO()
    chart.savefig(buffer, format="png")
    buffer.seek(0)
    img_str = base64.b64encode(buffer.read()).decode("utf-8")
    buffer.close()

    # Create HTML image tag with base64 encoded image
    img_html = f'<img src="data:image/png;base64,{img_str}" />'

    output_df = pd.DataFrame([img_html], columns=["output"])
    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


# Render Node Graph from Dataframe using plotly and networkx
@define_tool(
    required_input_sources=["input_nodes", "input_edges"],
    optional_parameters=[
        "render_graph_layout",
        "render_graph_title",
        "render_graph_subtitle",
        "render_graph_show_legend",
        "dataframe_node_id_column_name",
        "dataframe_node_label_column_name",
        "dataframe_node_group_column_name",
        "dataframe_edge_source_column_name",
        "dataframe_edge_target_column_name",
        "dataframe_edge_label_column_name",
    ],
    category="render",
    display_name="Render Graph",
    parameter_types={
        "render_graph_layout": "str",
        "render_graph_title": "str",
        "render_graph_subtitle": "str",
        "render_graph_show_legend": "bool",
        "dataframe_node_id_column_name": "str",
        "dataframe_node_label_column_name": "str",
        "dataframe_node_group_column_name": "str",
        "dataframe_edge_source_column_name": "str",
        "dataframe_edge_target_column_name": "str",
        "dataframe_edge_label_column_name": "str",
    },
    parameter_enums={
        "render_graph_layout": ["spring", "circular", "random", "shell"],
    },
)
def transform_render_graph(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_render_graph"),
) -> ServiceMessage:
    r"""
    Render a graph from a DataFrame to HTML.

    ## Function Description
    This function renders a graph from a DataFrame in the input source specified in the 'input' key of the
    `config.input_sources` dictionary.
    It supports rendering a graph with nodes and edges using plotly and networkx.

    ### Required Input Sources:
    - input_nodes: DataFrame containing the nodes of the graph.
    - input_edges: DataFrame containing the edges of the graph.

    ### Optional Parameters:
    - render_graph_layout: String specifying the layout of the graph. Default is "spring".
      *Note:* Available layouts are: "spring", "planar", "random", "circular", "shell", "spectral", "multipartite".
    - render_graph_title: String specifying the title of the graph.
    - render_graph_subtitle: String specifying the subtitle of the graph.
    - render_graph_show_legend: Boolean specifying whether to show the legend. Default is False.
    - dataframe_node_id_column_name: String specifying the column name to use for the node id. Default is "node_id".
    - dataframe_node_label_column_name: String specifying the column name to use for the node label. Default is "node_label".
    - dataframe_node_group_column_name: String specifying the column name to use for the node group. Default is "node_group".
    - dataframe_edge_source_column_name: String specifying the column name to use for the edge source. Default is "edge_source".
    - dataframe_edge_target_column_name: String specifying the column name to use for the edge target. Default is "edge_target".
    - dataframe_edge_label_column_name: String specifying the column name to use for the edge label. Default is "edge_label".
    - dataframe_response_column_name: String specifying the column name to use for the response. Default is "render".

    *Note:* The input dataframes should contain the specified columns for the function to work correctly.

    ### Returns:
        ServiceMessage: A new message containing the graph as a base64 encoded HTML image in the 'output' key of the
        `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### input_nodes
    |node_id|node_label|node_group|
    |---|---|---|
    |1|Node 1|0|
    |2|Node 2|0|

    #### input_edges
    |edge_source|edge_target|edge_label|
    |---|---|---|
    |1|2|Edge 1|

    ### Node Configuration:
    ```json
        [
            {
              "name": "render-graph",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": "{\n    \"input_sources\": {\"input_nodes\": \"input_nodes.output\", \"input_edges\": \"input_edges.output\"},\n    \"parameters\": {\n        \"render_graph_layout\": \"spring\",\n        \"render_graph_title\": \"Graph Title\",\n        \"render_graph_subtitle\": \"Graph Subtitle\",\n        \"render_graph_show_legend\": true,\n        \"dataframe_node_id_column_name\": \"node_id\",\n        \"dataframe_node_label_column_name\": \"node_label\",\n        \"dataframe_node_group_column_name\": \"node_group\",\n        \"dataframe_edge_source_column_name\": \"edge_source\",\n        \"dataframe_edge_target_column_name\": \"edge_target\",\n        \"dataframe_edge_label_column_name\": \"edge_label\"\n    }\n}\n"
                    },
                    {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                        "name": "node_type",
                        "value": "transform_render_graph"
                    },
                    {
                        "name": "dependencies",
                        "value": "[\"input_nodes\", \"input_edges\"]"
                    }
                ]
                },
                "dependencies": [
                    "input_nodes",
                    "input_edges"
                ]
            }
        ]
    ```
    ### Results:
    #### output
    |render|
    |---|
    |<html>...</html>|
    """  # noqa: E501
    # TODO: Add support for node color and edge color from dataframe
    # TODO: Add support for node size and edge width from dataframe
    # TODO: Add support for node and edge hover text from dataframe

    layout: str = config.parameters.get("render_graph_layout", "spring")
    title: str = config.parameters.get("render_graph_title", "")
    subtitle: str = config.parameters.get("render_graph_subtitle", "")
    show_legend: bool = config.parameters.get("render_graph_show_legend", False)
    node_id_column: str = config.parameters.get(
        "dataframe_node_id_column_name", "node_id"
    )
    node_label_column: str = config.parameters.get(
        "dataframe_node_label_column_name", "node_label"
    )
    node_group_column: str = config.parameters.get(
        "dataframe_node_group_column_name", "node_group"
    )
    edge_source_column: str = config.parameters.get(
        "dataframe_edge_source_column_name", "edge_source"
    )
    edge_target_column: str = config.parameters.get(
        "dataframe_edge_target_column_name", "edge_target"
    )
    edge_label_column: str = config.parameters.get(
        "dataframe_edge_label_column_name", "edge_label"
    )
    response_column: str = config.parameters.get(
        "dataframe_response_column_name", "render"
    )

    # Select the columns to display from the input dataframe
    nodes = msg.data[config.input_sources["input_nodes"]].dataframe
    edges = msg.data[config.input_sources["input_edges"]].dataframe

    # Check if required columns exist in the input dataframes
    for column in [node_id_column, node_label_column, node_group_column]:
        if not column_exists(nodes, column):
            logger.critical(
                f"Column {column} not found in input_nodes dataframe. Did you forget to specify the column names?"
            )
            raise ValueError(f"Column {column} not found in input_nodes dataframe")

    for column in [edge_source_column, edge_target_column, edge_label_column]:
        if not column_exists(edges, column):
            logger.critical(
                f"Column {column} not found in input_edges dataframe. Did you forget to specify the column names?"
            )
            raise ValueError(f"Column {column} not found in input_edges dataframe")

    # Create graph from nodes and edges
    graph = nx.DiGraph()

    for node in nodes.iterrows():
        graph.add_node(
            node[1][node_id_column],
            label=node[1][node_label_column],
            group=node[1][node_group_column],
        )

    for edge in edges.iterrows():
        graph.add_edge(
            edge[1][edge_source_column],
            edge[1][edge_target_column],
            label=edge[1][edge_label_column],
        )

    # Create plotly figure
    fig = go.Figure()

    match layout:
        case "spring":
            positions = nx.spring_layout(graph)
            fig.update_yaxes(autorange="reversed")
            # fig.update_xaxes(autorange="reversed")
        case "planar":
            positions = nx.layout.planar_layout(graph)
            fig.update_yaxes(autorange="reversed")
        case "random":
            positions = nx.layout.random_layout(graph)
        case "circular":
            positions = nx.circular_layout(graph)
        case "shell":
            positions = nx.shell_layout(graph)
        case "spectral":
            positions = nx.spectral_layout(graph)
        case "multipartite":
            positions = nx.multipartite_layout(
                graph, subset_key="group", align="horizontal"
            )
            fig.update_yaxes(autorange="reversed")
        case _:
            logger.warning(f"Invalid layout: {layout}. Using default layout: spring")
            positions = nx.spring_layout(graph)

    # Invert y-axis to match networkx layout

    for edge in graph.edges(data=True):
        x0, y0 = positions[edge[0]]
        x1, y1 = positions[edge[1]]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines+text",
                line=dict(width=2, color=global_config_theme.QUINARY),
                name=edge[2]["label"],
            )
        )

    for node in graph.nodes(data=True):
        x, y = positions[node[0]]
        fig.add_trace(
            go.Scatter(
                x=[x],
                y=[y],
                mode="markers+lines+text",
                marker=dict(
                    size=20,
                    color=global_config_theme.calculate_color_scale(node[1]["group"]),
                    line=dict(width=2, color=global_config_theme.QUINARY),
                ),
                hovertemplate=f"<b>{node[1]['label']}</b><br>Group: {node[1]['group']}",
                textposition="bottom center",
                text=node[1]["label"],
                name=node[1]["label"],
            )
        )

    fig.update_layout(
        showlegend=show_legend,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor=global_config_theme.BACKGROUND,
    )

    fig.update_layout(
        title_text=title,
        font_size=10,
        font_family=global_config_theme.FONT,
        font_color=global_config_theme.TEXT,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=40))

    fig.add_annotation(
        x=0.005,
        y=-0.05,
        xref="paper",
        yref="paper",
        showarrow=False,
        text=subtitle,
        font=dict(
            size=12, color=global_config_theme.TEXT, family=global_config_theme.FONT
        ),
    )
    buffer = StringIO()
    fig.write_html(buffer)
    buffer.seek(0)
    html_str = buffer.getvalue()
    buffer.close()

    output_df = pd.DataFrame([html_str], columns=[response_column])
    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


@define_tool(
    required_input_sources=["input"],
    optional_parameters=[
        "render_format_type",
        "dataframe_column_names_list",
        "dataframe_display_index_bool",
    ],
    category="render",
    display_name="Render Table",
    parameter_types={
        "render_format_type": "str",
        "dataframe_column_names_list": "list",
        "dataframe_display_index_bool": "bool",
    },
    parameter_enums={
        "render_format_type": ["html", "markdown", "json"],
    },
)
def transform_render_table(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_render_table"),
) -> ServiceMessage:
    r"""
    Render a DataFrame as an HTML or markdown table.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then renders the DataFrame as an HTML or markdown table based on the specified output format.
    The function can optionally take a list of column names to display, and a flag indicating whether to include the
    index in the output.

    ### Required Input Sources:
    - input: DataFrame to render as a table.

    ### Optional Parameters:
    - render_format_type: The format to render the table in. Valid values are "html", "markdown", and "json". Default is "html".
    - dataframe_column_names_list: List of column names to display in the table. If not specified, all columns will be displayed.
    - dataframe_display_index_bool: Boolean flag indicating whether to include the index in the table. Default is False.
    - group_by_columns_list: List of column names to group the DataFrame by. If specified, the function will group by these
      columns and take the first row of each group before rendering. Default is an empty list (no grouping).

    ### Returns:
        ServiceMessage: A new message containing the rendered table in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|

    ### Node Configuration:
    ```json
        [
            {
              "name": "render-table",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"render_format_type\": \"html\",\n        \"dataframe_column_names_list\": [\"firstname\", \"lastname\"],\n        \"dataframe_display_index_bool\": true\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_render_table"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |output|
    |---|
    |<table>
        <thead>
            <tr>
                <th></th>
                <th>firstname</th>
                <th>lastname</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <th>0</th>
                <td>Aiden</td>
                <td>Kelly</td>
            </tr>
        </tbody>
    </table>|
    """  # noqa: E501
    output_format: str = config.parameters.get("render_format_type", "html")
    column_names: list = config.parameters.get("dataframe_column_names_list", [])
    index_flag: bool = config.parameters.get("dataframe_display_index_bool", False)
    group_by_columns: list = config.parameters.get("group_by_columns_list", [])

    if output_format not in ["html", "markdown", "json"]:
        logger.critical(f"Invalid output format: {output_format}")
        raise ValueError(f"Invalid output format: {output_format}")

    if column_names == []:
        column_names = msg.data[
            config.input_sources["input"]
        ].dataframe.columns.tolist()

    # Select the columns to display from the input dataframe
    df = msg.data[config.input_sources["input"]].dataframe[column_names].copy()

    # to keep code common if no grouping is specified, add a system column to group by
    uu_group_by_column = uuid.uuid4().hex

    if group_by_columns == []:
        group_by_columns = [uu_group_by_column]
        df[uu_group_by_column] = 1

    grouped_df = df.groupby(group_by_columns)
    results = []

    for name, group in grouped_df:
        group = group.drop(columns=group_by_columns)
        if output_format == "html":
            result = group.to_html(index=index_flag)

        if output_format == "markdown":
            result = group.to_markdown(index=index_flag)

        if output_format == "json":
            result = group.to_json(orient="records")

        if isinstance(name, tuple):
            name = list(name)
        else:
            name = [name]

        results.append(name + [result])

    output_df = pd.DataFrame(results, columns=group_by_columns + ["output"])

    if uu_group_by_column in output_df.columns:
        output_df.drop(columns=[uu_group_by_column], inplace=True)

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )


# Sankey Node Graph from Dataframe using plotly
@define_tool(
    required_input_sources=["input_nodes", "input_edges"],
    optional_parameters=[
        "render_graph_title",
        "render_graph_subtitle",
        "dataframe_node_id_column_name",
        "dataframe_node_label_column_name",
        "dataframe_node_value_column_name",
        "dataframe_edge_source_column_name",
        "dataframe_edge_target_column_name",
        "dataframe_edge_value_column_name",
    ],
    category="render",
    display_name="Render Sankey",
    parameter_types={
        "render_graph_title": "str",
        "render_graph_subtitle": "str",
        "dataframe_node_id_column_name": "str",
        "dataframe_node_label_column_name": "str",
        "dataframe_node_value_column_name": "str",
        "dataframe_edge_source_column_name": "str",
        "dataframe_edge_target_column_name": "str",
        "dataframe_edge_value_column_name": "str",
    },
)
def transform_render_sankey(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_render_sankey"),
) -> ServiceMessage:
    r"""
    Render a Sankey graph from a DataFrame to HTML.

    ## Function Description
    This function renders a Sankey graph from a DataFrame in the input source specified in the 'input' key of the
    `config.input_sources` dictionary.
    It supports rendering a Sankey graph with nodes and edges using plotly.

    ### Required Input Sources:
    - input_nodes: DataFrame containing the nodes of the graph.
    - input_edges: DataFrame containing the edges of the graph.

    ### Optional Parameters:
    - render_graph_title: String specifying the title of the graph.
    - render_graph_subtitle: String specifying the subtitle of the graph.
    - dataframe_node_id_column_name: String specifying the column name to use for the node id. Default is "node_id".
    - dataframe_node_label_column_name: String specifying the column name to use for the node label. Default is "node_label".
    - dataframe_node_value_column_name: String specifying the column name to use for the node value. Default is "node_value".
    - dataframe_edge_source_column_name: String specifying the column name to use for the edge source. Default is "edge_source".
    - dataframe_edge_target_column_name: String specifying the column name to use for the edge target. Default is "edge_target".
    - dataframe_edge_value_column_name: String specifying the column name to use for the edge value. Default is "edge_value".
    - dataframe_response_column_name: String specifying the column name to use for the response. Default is "render".

    *Note:* The input dataframes should contain the specified columns for the function to work correctly.

    ### Returns:
        ServiceMessage: A new message containing the graph as a base64 encoded HTML image in the 'output' key of the
        `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    #### input_nodes
    |node_id|node_label|node_value|
    |---|---|---|
    |1|Node 1|10|
    |2|Node 2|20|

    #### input_edges
    |edge_source|edge_target|edge_value|
    |---|---|---|
    |1|2|10|

    ### Node Configuration:
    ```json
        [
            {
              "name": "render-sankey",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": "{\n    \"input_sources\": {\"input_nodes\": \"input_nodes.output\", \"input_edges\": \"input_edges.output\"},\n    \"parameters\": {\n        \"render_graph_title\": \"Sankey Title\",\n        \"render_graph_subtitle\": \"Sankey Subtitle\",\n        \"dataframe_node_id_column_name\": \"node_id\",\n        \"dataframe_node_label_column_name\": \"node_label\",\n        \"dataframe_node_value_column_name\": \"node_value\",\n        \"dataframe_edge_source_column_name\": \"edge_source\",\n        \"dataframe_edge_target_column_name\": \"edge_target\",\n        \"dataframe_edge_value_column_name\": \"edge_value\"\n    }\n}\n"
                    },
                    {
                        "name": "metadata",
                        "value": "{{workflow.parameters.metadata}}"
                    },
                    {
                        "name": "node_type",
                        "value": "transform_render_sankey"
                    },
                    {
                        "name": "dependencies",
                        "value": "[\"input_nodes\", \"input_edges\"]"
                    }
                ]
                },
                "dependencies": [
                    "input_nodes",
                    "input_edges"
                ]
            }
        ]
    ```
    ### Results:
    #### output
    |render|
    |---|
    |<html>...</html>|
    """  # noqa: E501
    title: str = config.parameters.get("render_graph_title", "")
    subtitle: str = config.parameters.get("render_graph_subtitle", "")
    node_id_column: str = config.parameters.get(
        "dataframe_node_id_column_name", "node_id"
    )
    node_label_column: str = config.parameters.get(
        "dataframe_node_label_column_name", "node_label"
    )
    node_value_column: str = config.parameters.get(
        "dataframe_node_value_column_name", "node_value"
    )
    edge_source_column: str = config.parameters.get(
        "dataframe_edge_source_column_name", "edge_source"
    )
    edge_target_column: str = config.parameters.get(
        "dataframe_edge_target_column_name", "edge_target"
    )
    edge_value_column: str = config.parameters.get(
        "dataframe_edge_value_column_name", "edge_value"
    )
    response_column: str = config.parameters.get(
        "dataframe_response_column_name", "render"
    )

    edges = msg.data[config.input_sources["input_edges"]].dataframe
    nodes = msg.data[config.input_sources["input_nodes"]].dataframe

    # check if required columns exist in the input dataframes
    for column in [node_id_column, node_label_column, node_value_column]:
        if not column_exists(nodes, column):
            logger.critical(
                f"Column {column} not found in input_nodes dataframe. Did you forget to specify the column names?"
            )
            raise ValueError(f"Column {column} not found in input_nodes dataframe")

    for column in [edge_source_column, edge_target_column, edge_value_column]:
        if not column_exists(edges, column):
            logger.critical(
                f"Column {column} not found in input_edges dataframe. Did you forget to specify the column names?"
            )
            raise ValueError(f"Column {column} not found in input_edges dataframe")

    # Verify that the node_id_column is unique
    if len(nodes[node_id_column].unique()) != len(nodes):
        logger.critical(
            f"Column {node_id_column} in input_nodes dataframe is not unique. It should be unique."
        )
        raise ValueError(
            f"Column {node_id_column} in input_nodes dataframe is not unique. It should be unique."
        )

    # convert dataframe into format for plotly sankey
    node_ids: list[str] = nodes[node_id_column].tolist()
    node_labels: list[str] = nodes[node_label_column].tolist()
    node_colors: list[str] = [
        global_config_theme.calculate_color_scale(color)
        for color in nodes[node_value_column]
    ]
    source_list: list[int] = [
        node_ids.index(node) for node in edges[edge_source_column]
    ]
    target_list: list[int] = [
        node_ids.index(node) for node in edges[edge_target_column]
    ]
    value_list: list[int] = edges[edge_value_column].tolist()

    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(
                    pad=15,
                    thickness=20,
                    line=dict(color="black", width=0.5),
                    label=node_labels,
                    color=node_colors,
                ),
                link=dict(
                    source=source_list,
                    target=target_list,
                    value=value_list,
                    color=global_config_theme.QUINARY,
                ),
            )
        ]
    )

    fig.update_layout(
        title_text=title,
        font_size=10,
        font_family=global_config_theme.FONT,
        font_color=global_config_theme.TEXT,
    )
    fig.update_layout(margin=dict(l=0, r=0, t=40, b=40))

    fig.add_annotation(
        x=0.005,
        y=-0.05,
        xref="paper",
        yref="paper",
        showarrow=False,
        text=subtitle,
        font=dict(
            size=12, color=global_config_theme.TEXT, family=global_config_theme.FONT
        ),
    )

    buffer = StringIO()
    fig.write_html(buffer)
    buffer.seek(0)
    html_str = buffer.getvalue()
    buffer.close()

    output_df = pd.DataFrame([html_str], columns=[response_column])
    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )
