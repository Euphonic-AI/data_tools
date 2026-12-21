# Using Common Core Tools Directly

This guide explains how to call common_core tools directly from Python code, bypassing the REST API layer.

## Core Imports

```python
from common_core.data_classes.base_classes import ServiceMessage, ServiceData, ServiceConfig
from common_core.utils.tool_registry import get_tool
```

## Data Classes

### ServiceData

Wraps a pandas DataFrame with URI and type information.

```python
# From file
data = ServiceData.from_uri("./path/to/file.csv")      # CSV
data = ServiceData.from_uri("./path/to/file.parquet")  # Parquet

# From DataFrame directly
data = ServiceData(uri="about:blank", dataframe=my_df)

# From JSON string
data = ServiceData.from_parameter('{"col1": [1, 2, 3]}')
```

### ServiceMessage

Container for data and metadata passed between tools.

```python
msg = ServiceMessage(
    data={
        "input": ServiceData.from_uri("./data.csv"),
        "other": ServiceData(uri="about:blank", dataframe=df2)
    },
    metadata={"global": {"project_id": "123"}}  # Optional
)
```

### ServiceConfig

Tool configuration specifying inputs, parameters, and execution settings.

```python
config = ServiceConfig(
    input_sources={"input": "input"},  # Maps tool's expected input -> key in msg.data
    parameters={"param_name": "value"},
    execution_config={}  # Rarely needed
)
```

## Calling Tools

### Using the Tool Registry (Recommended)

Use `get_tool()` to retrieve tools by name:

```python
from common_core.utils.tool_registry import get_tool

# Get the tool
filter_tool = get_tool("transform_filter_dataframe")

# Prepare inputs
msg = ServiceMessage(
    data={"input": ServiceData.from_uri("./data.csv")}
)
config = ServiceConfig(
    input_sources={"input": "input"},
    parameters={"dataframe_formula": "col1 > 10"}
)

# Call the tool
result = filter_tool(msg, config)
```

### Sync vs Async Tools

Tools can be either synchronous or asynchronous. Async tools must be awaited:

```python
import asyncio
from common_core.utils.tool_registry import get_tool

# Sync tool - call directly
sync_tool = get_tool("transform_filter_dataframe")
result = sync_tool(msg, config)

# Async tool - must be awaited
async_tool = get_tool("make_http_request")

# Option 1: In an async context
async def my_async_function():
    result = await async_tool(msg, config)
    return result

# Option 2: From sync code using asyncio.run()
result = asyncio.run(async_tool(msg, config))
```

**Known async tools:** `make_http_request`, `calculate_llm_predictions`

### Alternative: Direct Import

You can also import tools directly from their modules:

```python
from common_core.tools.transform_filter_dataframe import transform_filter_dataframe

result = transform_filter_dataframe(msg, config)
```

### Alternative: Tools Dictionary

The `tools` dictionary provides access to all registered tools:

```python
from common_core.tools import tools

result = tools["transform_filter_dataframe"](msg, config)
```

## Reading Output

Tools return a `ServiceMessage`. Output data is typically in `result.data["output"]`:

```python
result = my_tool(msg, config)

# Get output DataFrame
output_df = result.data["output"].dataframe

# Get metadata (includes execution timing)
global_meta = result.metadata.get("global", {})
exec_time = result.metadata.get("execution", {}).get("execution_time")
```

## Complete Example

```python
import pandas as pd
from common_core.data_classes.base_classes import ServiceMessage, ServiceData, ServiceConfig
from common_core.utils.tool_registry import get_tool

# 1. Create input
df = pd.DataFrame({
    "name": ["Alice", "Bob", "Charlie"],
    "score": [85, 92, 78]
})
msg = ServiceMessage(
    data={"input": ServiceData(uri="about:blank", dataframe=df)}
)

# 2. Configure tool
config = ServiceConfig(
    input_sources={"input": "input"},
    parameters={"dataframe_formula": "score >= 80"}
)

# 3. Get and call tool
filter_tool = get_tool("transform_filter_dataframe")
result = filter_tool(msg, config)

# 4. Read output
filtered_df = result.data["output"].dataframe
print(filtered_df)  # Alice and Bob only
```

## Generating Data from Scratch

Use `transform_generate_dataframe` to create a DataFrame directly from parameters (no input data required):

```python
from common_core.data_classes.base_classes import ServiceMessage, ServiceConfig
from common_core.utils.tool_registry import get_tool

msg = ServiceMessage()  # Empty message - no input data needed
config = ServiceConfig(
    parameters={
        "dataframe_data_list": {
            "name": ["Alice", "Bob"],
            "email": ["alice@example.com", "bob@example.com"],
            "age": [25, 30]
        }
    }
)

generate_tool = get_tool("transform_generate_dataframe")
result = generate_tool(msg, config)

df = result.data["output"].dataframe
print(df)
#     name              email  age
# 0  Alice  alice@example.com   25
# 1    Bob    bob@example.com   30
```

## Multi-Input Tools

Some tools (like joins) require multiple inputs:

```python
from common_core.utils.tool_registry import get_tool

msg = ServiceMessage(
    data={
        "left_data": ServiceData(uri="about:blank", dataframe=df_left),
        "right_data": ServiceData(uri="about:blank", dataframe=df_right)
    }
)
config = ServiceConfig(
    input_sources={"left": "left_data", "right": "right_data"},
    parameters={
        "dataframe_left_on_list": "id",
        "dataframe_right_on_list": "id"
    }
)

# Use the appropriate join tool for your use case:
# - join_inner_dataframes: Only matching rows from both sides
# - join_outer_dataframes: All rows from both sides
# - join_left_dataframes: All rows from left, matching from right
# - join_right_dataframes: All rows from right, matching from left
join_tool = get_tool("join_inner_dataframes")
result = join_tool(msg, config)
```

## Metadata Substitution

Parameters can reference `metadata.global` values using `{{metadata.path}}` syntax:

```python
msg = ServiceMessage(
    data={"input": ServiceData(uri="about:blank", dataframe=df)},
    metadata={"global": {"threshold": 80}}
)
config = ServiceConfig(
    input_sources={"input": "input"},
    parameters={"dataframe_formula": "score >= {{metadata.global.threshold}}"}
)
# The decorator substitutes {{metadata.global.threshold}} -> 80
```

## Discovering Available Tools

```python
from common_core.utils.tool_registry import get_all_tools, tool_exists

# List all registered tool names
tools = get_all_tools()
print(list(tools.keys()))

# Check if a tool exists
if tool_exists("my_tool"):
    tool = get_tool("my_tool")
```

## Error Handling

The `@define_tool` decorator validates config before execution:

```python
from common_core.utils.tool_registry import get_tool

try:
    tool = get_tool("transform_filter_dataframe")
    result = tool(msg, config)
except KeyError as e:
    # Tool not found in registry
    print(f"Tool not found: {e}")
except ValueError as e:
    # Missing required input_sources or parameters
    print(f"Config error: {e}")
```
