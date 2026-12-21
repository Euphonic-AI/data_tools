# ADR-0003: Subprocess Isolation for Memory-Intensive Tools

## Status
Proposed

## Context

The `calculate_feature_importance_agent` tool was causing service crashes after approximately 10-20 API calls in production. Initial investigation suspected a memory leak, but testing revealed a different root cause.

### Investigation Findings

1. **Not a traditional memory leak**: Memory tests showed that explicit cleanup (`del` + `gc.collect()`) made no difference to memory retention. The tool itself does not leak memory in the traditional sense.

2. **High memory usage per invocation**: With production data (6K rows, 289 columns, high-cardinality categoricals expanding to ~13,000 features after one-hot encoding), each invocation requires:
   - ~2.3 GB peak memory during SHAP calculation
   - ~1.3 GB retained after completion (not returned to OS)

3. **Memory fragmentation**: Python's memory allocator (and underlying C libraries like numpy, XGBoost, SHAP) do not return memory to the operating system after deallocation. Instead, they keep it in their internal free lists for reuse. This is a known behavior documented in:
   - [XGBoost Issue #4843](https://github.com/dmlc/xgboost/issues/4843)
   - [SHAP Issue #142](https://github.com/shap/shap/issues/142)

4. **Cumulative effect**: After the first invocation allocates ~1.3 GB that isn't returned to the OS, subsequent runs reuse most of that memory but the process footprint remains high. With concurrent requests or multiple sequential calls, process memory grows until the 48 GiB limit is reached.

### Memory Profile Comparison

| Scenario | Memory after 10 runs |
|----------|---------------------|
| In-process execution | 2,298 MB |
| Subprocess isolation | 210 MB |

## Decision

Implement subprocess isolation for memory-intensive tools like `calculate_feature_importance_agent`. The heavy computation runs in a child process that:

1. Receives input data via temporary parquet file
2. Executes the memory-intensive computation (XGBoost training, SHAP values)
3. Writes results to a temporary parquet file
4. Exits - OS reclaims ALL memory

The parent process:
1. Serializes input `ServiceMessage` data to temp files
2. Spawns subprocess and waits for completion
3. Deserializes results back into `ServiceMessage`
4. Cleans up temp files

### Implementation Approach

```python
import multiprocessing as mp
import tempfile

def _run_feature_importance_subprocess(input_path: str, output_path: str, config_path: str):
    """Runs in isolated subprocess - all memory freed on exit."""
    # Import heavy libraries only in subprocess
    import xgboost as xgb
    import shap
    # ... perform computation ...
    # Write results and exit

def calculate_feature_importance_agent(svc_msg, config, logger):
    with tempfile.TemporaryDirectory() as tmpdir:
        # Serialize inputs
        input_path = os.path.join(tmpdir, "input.parquet")
        # ... serialize svc_msg.data ...

        # Run in subprocess
        p = mp.Process(target=_run_feature_importance_subprocess, args=(...))
        p.start()
        p.join()

        # Deserialize results
        # ... read output parquet ...
        return ServiceMessage(data={...}, metadata={...})
```

### Applicability

This pattern should be applied to tools that:
- Use XGBoost, SHAP, or similar C-extension libraries with known memory retention
- Process high-cardinality data that expands significantly (e.g., one-hot encoding)
- Have peak memory usage exceeding 500 MB per invocation

## Consequences

### Positive

1. **Guaranteed memory cleanup**: OS reclaims all subprocess memory on exit, regardless of Python/C allocator behavior
2. **Predictable memory footprint**: Parent process stays at ~200 MB regardless of number of invocations
3. **No code changes to core algorithm**: The feature importance logic remains unchanged
4. **Enables higher concurrency**: With lower per-request memory retention, more concurrent requests can be handled

### Negative

1. **Serialization overhead**: Input/output data must be serialized to disk (parquet), adding I/O latency
2. **Process spawn overhead**: Creating a new process has ~100-200ms overhead
3. **Increased complexity**: Error handling must account for subprocess failures, timeouts
4. **Debugging difficulty**: Stack traces from subprocess errors require additional handling to propagate

### Performance Impact

For production workloads (6K rows, 289 columns):
- Serialization overhead: ~50-100ms (parquet is efficient)
- Process spawn: ~100-200ms
- Total overhead: ~200-300ms per invocation
- Computation time: ~30-60 seconds (dominates total time)

The overhead is <1% of total execution time, making it negligible for this use case.

### Alternatives Considered

1. **Uvicorn `--limit-max-requests`**: Restarts workers periodically but doesn't solve concurrent request memory pressure
2. **Explicit cleanup with `gc.collect()`**: Tested and proven ineffective - C allocators don't return memory to OS
3. **Reduce data cardinality**: Would require changes to business logic and may not be acceptable
4. **Increase memory limits**: Treats symptom, not cause; expensive and doesn't scale

## References

- [XGBoost Memory Leak Discussion](https://github.com/dmlc/xgboost/issues/4843)
- [SHAP TreeExplainer Memory Issues](https://github.com/shap/shap/issues/142)
- [Python Memory Allocator Behavior](https://docs.python.org/3/c-api/memory.html)
