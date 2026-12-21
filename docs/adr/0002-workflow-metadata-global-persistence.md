# Workflow Metadata Global Persistence in Parquet Files

## Status
Accepted

## Context

### The Problem

The workflow execution system uses `metadata.global` to pass runtime configuration across workflow nodes via parameter substitution. For example, a workflow might specify:

```yaml
parameters:
  dataframe_formula: "{{metadata.global.multiplier}}"
```

When `execute_local_workflow` runs multi-node workflows, nodes store their intermediate outputs as Parquet files in an object store. Downstream nodes then load these artifacts as inputs. However, the `metadata.global` was **not being persisted** alongside the Parquet files, causing it to be lost between nodes.

### Data Flow Before Fix

```
Initial ServiceMessage (metadata.global: {formula: "x * 2"})
  └─> Node A executes ✅ (has metadata)
       └─> Saves output.parquet ❌ (metadata NOT saved)
            └─> Node B loads output.parquet ❌ (NO metadata available)
                 └─> Parameter substitution fails ❌
```

### Root Cause

The issue occurred at the object store persistence layer:

1. **`_save_node_output`** (component.py:417-427): Only saved the DataFrame, not metadata
   ```python
   save_dataframe_to_parquet(svc_data.dataframe, buffer)  # metadata lost
   ```

2. **`_load_node_output`** (component.py:381-414): Only loaded the DataFrame
   ```python
   dataframe = load_dataframe_from_parquet(buffer)  # no metadata returned
   ```

3. **`_run_node`** (component.py:331): Started with original metadata but didn't merge loaded metadata
   ```python
   svc_msg = ServiceMessage(metadata=svc_msg_orig.metadata)  # original only
   ```

This meant that while single-node workflows worked (metadata came directly from the initial ServiceMessage), multi-node workflows failed because downstream nodes couldn't access `metadata.global` from their inputs.

## Decision

**We will embed `metadata.global` in Parquet files using a dedicated metadata field: `b"euphonic_global_metadata"`**

### Why Parquet Metadata?

We chose to embed metadata within Parquet files because:

1. **Atomic operations**: Metadata travels with the data file automatically
2. **Existing infrastructure**: Parquet schema metadata already used for type preservation (ADR-0001)
3. **Backward compatible**: Files without `euphonic_global_metadata` load normally (empty dict)
4. **No additional I/O**: Single file read/write operation
5. **Consistent with existing approach**: Follows same pattern as `euphonic_json_columns`

### Alternatives Considered

| Approach | Pros | Cons | Decision |
|----------|------|------|----------|
| **Separate JSON files** | Clean separation, flexible | Extra I/O, file management overhead | ❌ Rejected |
| **Centralized metadata store** | Easy to query all metadata | Race conditions, matching outputs to metadata | ❌ Rejected |
| **Embed in Parquet metadata** | Atomic, travels with data, backward compatible | Coupled to Parquet format | ✅ **Chosen** |

### Implementation Details

#### 1. Extended Parquet Serialization (parquet_serialization.py)

**`save_dataframe_to_parquet`** signature update:
```python
def save_dataframe_to_parquet(
    df: pd.DataFrame,
    buffer: io.BytesIO,
    global_metadata: Optional[Dict[str, Any]] = None
) -> None:
```

**Storage in Parquet schema metadata:**
```python
existing_metadata = table.schema.metadata or {}

# Existing type preservation (ADR-0001)
if type_map:
    existing_metadata[b"euphonic_json_columns"] = json.dumps(type_map).encode("utf-8")

# NEW: Global metadata for workflows
if global_metadata:
    existing_metadata[b"euphonic_global_metadata"] = json.dumps(global_metadata).encode("utf-8")
```

**`load_dataframe_from_parquet`** return type update:
```python
def load_dataframe_from_parquet(
    source: Union[io.BytesIO, str]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    # Returns (dataframe, global_metadata)
```

**Loading from Parquet:**
```python
global_metadata = {}
if metadata and b"euphonic_global_metadata" in metadata:
    global_metadata = json.loads(metadata[b"euphonic_global_metadata"].decode("utf-8"))

return df, global_metadata
```

#### 2. Workflow Engine Integration (component.py)

**`_save_node_output`** modification:
```python
async def _save_node_output(
    run_id: str,
    output_uri: str,
    svc_data: ServiceData,
    object_store: ObjectStoreInterface,
    global_metadata: Optional[Dict[str, Any]] = None,  # NEW parameter
) -> None:
    buffer = io.BytesIO()
    save_dataframe_to_parquet(svc_data.dataframe, buffer, global_metadata)  # Pass metadata
    object_store.save(run_id, output_uri, buffer.getvalue())
```

**`_load_node_output`** modification:
```python
async def _load_node_output(
    run_id: str, output_uri: str, object_store: ObjectStoreInterface
) -> Tuple[ServiceData, Dict[str, Any]]:  # NEW return type
    # ...
    dataframe, global_metadata = load_dataframe_from_parquet(buffer)
    result = ServiceData(uri=output_uri, dataframe=dataframe)
    return result, global_metadata  # Return both
```

**`_run_node`** modification with union merge strategy:
```python
# Start with original workflow metadata
svc_msg = ServiceMessage(metadata=copy.deepcopy(svc_msg_orig.metadata))
accumulated_global_metadata = svc_msg.metadata.get("global", {}).copy()

for input_name, input_uri in input_sources.items():
    if input_uri in svc_msg_orig.data.keys():
        # Original workflow input - already has metadata
        svc_data = svc_msg_orig.data[input_uri]
    else:
        # Node output - load with metadata
        svc_data, global_metadata = await _load_node_output(run_id, input_uri, object_store)
        # Union merge: later sources override earlier ones
        if global_metadata:
            accumulated_global_metadata.update(global_metadata)
    svc_msg.data[input_uri] = svc_data

# Apply merged metadata
if accumulated_global_metadata:
    if svc_msg.metadata is None:
        svc_msg.metadata = {}
    svc_msg.metadata["global"] = accumulated_global_metadata
```

### Metadata Merge Strategy

When a node has multiple input sources, we use a **union merge strategy**:
- Start with the original workflow `metadata.global`
- For each loaded input, merge its `metadata.global`
- Later sources override earlier sources (Python dict `.update()` behavior)

This allows workflows to:
1. Start with initial metadata from the workflow invocation
2. Accumulate metadata from intermediate nodes
3. Resolve conflicts by preferring the most recent data

## Consequences

### Positive

✅ **Multi-node workflows work correctly**: `metadata.global` now propagates through dependent nodes
✅ **Backward compatible**: Old Parquet files without metadata load normally (return empty dict)
✅ **Consistent with ADR-0001**: Uses same Parquet metadata mechanism as type preservation
✅ **No breaking changes**: Updated function signatures use optional parameters with defaults
✅ **Atomic operations**: Metadata and data saved/loaded together
✅ **Tool decorator compatibility**: Works seamlessly with existing `metadata.global` preservation in tools

### Negative

⚠️ **Parquet coupling**: Metadata persistence tied to Parquet format
⚠️ **Metadata size limits**: Very large metadata might hit Parquet metadata size limits (rare in practice)
⚠️ **External tool compatibility**: Third-party Parquet readers won't automatically understand `euphonic_global_metadata`

### Neutral

ℹ️ **Multiple metadata fields**: Parquet files now contain both `euphonic_json_columns` (types) and `euphonic_global_metadata` (workflow state)
ℹ️ **Dictionary return types**: Functions returning tuples (e.g., `load_dataframe_from_parquet`) require callers to unpack or ignore metadata

### Migration Path

1. **Existing code**: All existing usages of `load_dataframe_from_parquet` updated to unpack tuple:
   - `base_classes.py`: ServiceData loading (ignores metadata: `df, _ = load_dataframe_from_parquet(...)`)
   - `component.py`: Workflow engine (uses metadata: `df, metadata = load_dataframe_from_parquet(...)`)
   - Test files: All test usages updated

2. **Backward compatibility**:
   - Old Parquet files load successfully (global_metadata returns `{}`)
   - New code can still save without global_metadata (`global_metadata=None` is default)
   - Gradual rollout: New workflows automatically get metadata persistence

3. **No data migration required**: Existing workflow artifacts work as-is

## Testing

### Unit Tests (test_parquet_serialization.py)

1. **`test_global_metadata_roundtrip`**: Verifies metadata survives save/load cycle
2. **`test_global_metadata_backward_compatibility`**: Old files without metadata load correctly
3. **`test_global_metadata_with_complex_types`**: Metadata works alongside type preservation

### Integration Tests (test_workflow_execution_integrations.py)

1. **`test_execute_local_workflows_metadata_parameter_substitution`**: Single-node workflow (existing test, still passes)
2. **`test_execute_local_workflows_multinode_metadata_propagation`**: NEW - Two-node dependent workflow
   - Node A: Uses `{{metadata.global.multiplier}}`
   - Node B: Depends on Node A, uses `{{metadata.global.final_formula}}`
   - Verifies both substitutions work correctly

### Test Results

All tests pass ✅:
- 3 new unit tests for global metadata persistence
- 1 new integration test for multi-node propagation
- All existing tests still pass (no regressions)

## Data Flow After Fix

```
Initial ServiceMessage (metadata.global: {formula: "x * 2"})
  └─> Node A executes ✅ (has metadata)
       └─> Saves output.parquet with metadata ✅
            └─> Node B loads output.parquet with metadata ✅
                 └─> Parameter substitution works ✅
```

## References

- **Related ADR**: ADR-0001 (Parquet Type Preservation) - established Parquet metadata pattern
- **Tool decorator**: `src/common_core/utils/tool_decorator.py` - preserves `metadata.global` in tool outputs
- **Workflow execution**: `src/common_core/tools/workflow_execution_integrations.py` - entry point
- **Realtime engine**: `src/common_core/realtime_engine/component.py` - node execution logic
- **Parquet utils**: `src/common_core/utils/parquet_serialization.py` - storage layer
- **Tests**:
  - `tests/common_core/utils/test_parquet_serialization.py`
  - `tests/common_core/tools/test_workflow_execution_integrations.py`
