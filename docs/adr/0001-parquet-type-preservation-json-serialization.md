# Parquet Type Preservation Using JSON Serialization

## Status
Accepted

## Context

As part of migrating workflow intermediate artifacts from CSV to Parquet format, we encountered challenges with Python type preservation. While Parquet offers superior performance, compression, and native type support compared to CSV, it has limitations with complex Python data types commonly used in our workflows.

### The Problem

Our workflow system processes DataFrames containing various Python data types:
- **Primitive types**: int, float, bool, string
- **Complex types**: lists, dicts, tuples
- **Nested structures**: dicts containing lists, nested dicts
- **JSON strings**: Pre-serialized JSON data

When round-tripping data through Parquet, we observed the following behavior:

**Types Preserved Correctly:**
- ✅ Primitive numeric types (int64, float64, etc.)
- ✅ Strings
- ✅ Booleans
- ✅ JSON strings (already strings, so naturally preserved)

**Type Conversions:**
- ❌ **Python lists → numpy arrays** - Values preserved, but type changes from `list` to `np.ndarray`
- ❌ **Python tuples → numpy arrays** - Type information lost
- ❌ **Dicts with varying keys per row** - Parquet normalizes to common schema, adding null values
- ❌ **Mixed-type lists** - Not supported, causes serialization errors

This became apparent after fixing a critical bug in `transform_apply_formula` that was converting all values to strings (masked by CSV's text-only nature).

## Research

We investigated Parquet's metadata capabilities to solve this problem. Parquet supports custom schema metadata that persists through save/load cycles.

### Approach 1: Metadata + Type Conversion ⚠️
Store a type map in Parquet metadata, convert types back after loading.

**Implementation:**
```python
# On save: Detect types, store in metadata
type_map = {"list_col": "python_list", "tuple_col": "python_tuple"}
# Add to Parquet schema metadata

# On load: Read metadata, convert arrays back to lists/tuples
df[col] = df[col].apply(lambda x: x.tolist())
```

**Results:**
- Lists/tuples: Successfully converted back ✓
- Dicts: Schema normalization caused data loss ✗
- Nested structures: Partial success
- Overall accuracy: ~90%

### Approach 2: JSON Serialization + Metadata ✅ (Chosen)
Serialize complex types to JSON strings before saving, deserialize on load using metadata hints.

**Implementation:**
```python
# On save: Detect complex types, serialize to JSON
for col in complex_columns:
    df[col] = df[col].apply(json.dumps)
# Store column names in metadata

# On load: Read metadata, deserialize JSON columns
for col in json_columns:
    df[col] = df[col].apply(json.loads)
```

**Results:**
- Lists: Perfect preservation ✓
- Dicts (varying keys): Perfect preservation ✓
- Nested structures: Perfect preservation ✓
- Mixed-type lists: Perfect preservation ✓
- Overall accuracy: 100%

**Test Results:**
```
id: types_match=True, all_values_match=True
list_col: types_match=True, all_values_match=True
dict_col: types_match=True, all_values_match=True
nested: types_match=True, all_values_match=True
mixed_dict: types_match=True, all_values_match=True
json_str: types_match=True, all_values_match=True
```

## Decision

**We will implement Approach 2: JSON Serialization with Metadata**

### Implementation Plan

1. **Create wrapper functions in `ServiceData` class** (`base_classes.py`)
   - `_serialize_complex_types(df)` - Auto-detect and serialize lists/dicts to JSON
   - `_deserialize_complex_types(df, metadata)` - Restore original types from JSON

2. **Integration points:**
   - `component.py`: Wrap `to_parquet()` / `read_parquet()` calls
   - Any other locations using Parquet serialization

3. **Metadata format:**
   ```python
   {
       "euphonic_json_columns": {
           "list_col": "list",
           "dict_col": "dict",
           "nested_col": "dict"
       }
   }
   ```

4. **Auto-detection logic:**
   - Check first row of each column
   - If `isinstance(value, (list, dict))`, mark for JSON serialization
   - Store original type in metadata for proper deserialization

### Trade-offs Accepted

**Pros:**
- 100% type fidelity for complex Python types
- Handles dicts with different keys per row
- Supports arbitrary nesting depth
- Works with existing Parquet infrastructure
- Still get Parquet benefits for primitive columns
- Backward compatible (metadata is ignored if not present)

**Cons:**
- Complex columns stored as strings (slightly larger than native Parquet structures)
- Minor serialization/deserialization overhead
- When viewing Parquet files in external tools, complex columns appear as JSON strings (not native structures)

## Consequences

### Positive
- **Exact type preservation**: No more surprises with list→array conversions
- **Data integrity**: Complex structures preserved perfectly
- **Debugging**: Type preservation makes data inspection easier
- **Flexibility**: Can handle any JSON-serializable Python object
- **Performance**: Still significantly better than CSV for large datasets

### Negative
- **Storage overhead**: JSON serialization adds ~10-30% overhead for complex columns vs native Parquet structures
- **External compatibility**: Third-party tools won't see native Parquet lists/structs
- **Performance**: Minor overhead for serialize/deserialize operations

### Neutral
- Requires wrapper functions around all Parquet I/O operations
- Adds dependency on JSON serialization (already available in Python stdlib)

### Migration Path
- Existing Parquet files without metadata will load normally (degraded but functional)
- New files will automatically use JSON serialization for complex types
- No breaking changes to existing code
- Tests verify behavior with comprehensive type coverage

## Update: REST API Dtype Preservation (2025-10-27)

While the Parquet migration successfully preserves dtypes for **file-based node-to-node communication**, a separate issue existed for **REST API serialization**. When `ServiceMessage.to_json()` is called (for API responses), the `dataframe.to_dict()` method loses all dtype metadata.

### REST API Solution

We extended the dtype preservation approach to REST API by:

1. **Added `dtypes` field to `ServiceData`**:
   ```python
   class ServiceData(BaseModel):
       uri: str
       dataframe: pd.DataFrame = None
       dtypes: dict[str, str] = {}  # Auto-inferred or explicitly provided
   ```

2. **Modified `ServiceMessage.to_json()`** to capture dtypes:
   ```python
   dtypes_dict = {col: str(dtype) for col, dtype in data_value.dataframe.dtypes.items()}
   response["data"][data_key] = {
       "uri": data_value.uri,
       "dataframe": dataframe_dict,
       "dtypes": dtypes_dict,  # Now included in JSON response
   }
   ```

3. **Modified `ServiceData.__init__()`** to restore dtypes from JSON:
   - Uses `convert_column_dtype()` from `utils/dtype_utils.py`
   - Handles null string representations (`'None'`, `'null'`, etc.)
   - Converts them to `pd.NA` for nullable types

### Two Serialization Paths

| Path | Method | Dtype Preservation | Status |
|------|--------|-------------------|---------|
| **Node-to-node (file-based)** | Parquet + JSON serialization | ✅ **Preserved** | ✅ **Complete** |
| **REST API (in/out)** | `ServiceMessage.to_json()` + dtypes metadata | ✅ **Preserved** | ✅ **Complete** |

### Benefits

- **Consistent behavior**: Dtypes preserved across all communication channels
- **Backward compatible**: Auto-infers dtypes if not provided
- **Null handling**: String `'None'` properly converted to `pd.NA`
- **Comprehensive**: Supports all pandas nullable types (Int8-64, UInt8-64, Float32/64, boolean, string)

## References
- Research test: `test_dtype_preservation_complex_types`
- REST API tests: `test_service_message_to_json_preserves_dtypes`, `test_service_message_to_json_roundtrip_preserves_dtypes`
- Utility function: `src/common_core/utils/dtype_utils.py`
- PyArrow documentation on custom metadata
- Related commits:
  - refactor: Migrate realtime engine to Parquet and fix dtype preservation (5ec54d7)
  - refactor: Move dtype conversion to public utility function (7bd99ef)
  - feat: Add dtype preservation for REST API serialization (pending)
