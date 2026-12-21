# Per-Node Execution Timing and Log Capture

## Status
Accepted

## Context
When workflows execute via the realtime engine, the state DataFrame returned by `run_workflow()` is the sole structured output available to callers. Before this change:

1. **No per-node timestamps** — `_init_state()` had no timing columns, so `execute_local_workflows()` used workflow-level timestamps for every node, making it impossible to determine how long individual nodes took.
2. **No log capture** — Logs emitted during node execution went to stdout and were lost. The FIXME at `component.py:397` acknowledged this gap.
3. **`error_message` column never populated** — The column referenced by `getattr(row, "error_message", None)` in `execute_local_workflows()` did not exist in the state DataFrame, so it always returned `None`.

## Decision
### State columns
Add three new columns to the state DataFrame initialized in `_init_state()`:
- `started_at` (ISO 8601 string) — recorded when `_run_node` begins execution
- `finished_at` (ISO 8601 string) — recorded when `_run_node` completes (success or error)
- `execution_log` (string) — captured log output for the node, including traceback on error

### Column rename
Rename the `error_message` column in `workflow_execution_integrations.py` output DataFrames to `execution_log`. This column now carries both success logs and error information, making the old name misleading.

### Log capture mechanism
Use Python's `contextvars.ContextVar` combined with `logging.Filter` and `logging.Handler` to isolate logs per node during concurrent execution:

- **`_current_node_name` ContextVar** — Tracks which node is currently executing in each async task.
- **`_NodeLogFilter`** — A `logging.Filter` that reads the ContextVar and tags each `LogRecord` with the current node name.
- **`_NodeLogHandler`** — A `logging.Handler` that only captures records matching its assigned node name into an in-memory buffer.
- **`_setup_node_log_capture` / `_teardown_node_log_capture`** — Setup and teardown functions that manage the handler lifecycle around node execution.

This approach works correctly with `asyncio` because `ContextVar` values are automatically inherited by and isolated between async tasks.

### Per-node timestamps in execute_local_workflows
The node loop in `execute_local_workflows()` now reads `started_at` and `finished_at` from the state DataFrame (falling back to workflow-level timestamps for backwards compatibility).

### execute_workflow_file mapping
The column rename mapping in `execute_workflow_file()` was updated from `start_time`/`end_time` to `started_at`/`finished_at` to match the new state column names.

## Consequences

### Positive
- **Accurate per-node telemetry** — Each node gets its own timestamps, enabling performance analysis and bottleneck identification.
- **Debuggable logs** — Execution logs are captured per node and available in the state DataFrame, eliminating the need to search through aggregated stdout.
- **Concurrent log isolation** — The ContextVar+Filter pattern ensures logs from concurrent nodes don't leak into each other's buffers.
- **Error context** — On failure, the `execution_log` column contains both the node's log output and the full traceback.

### Negative
- **Small handler overhead** — Each node execution adds/removes a logging handler on the root logger. This is negligible for typical workflow sizes.
- **Memory for log buffers** — Log text is accumulated in memory per node. For extremely verbose tools, this could be significant, but is freed after node completion.
- **Breaking change** — The `error_message` → `execution_log` column rename is a breaking change for any downstream code that references the old column name.
