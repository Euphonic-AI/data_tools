# ProcessingContext Pattern for Async Tools

## Status
Proposed

## Context

Multiple tools in `common_core` implement similar patterns for async processing with rate limiting, retry logic, and concurrency control. Currently, each tool duplicates parameter extraction from `ServiceConfig` and passes many parameters through function call chains.

### The Problem

Functions in async processing tools often have excessive parameter counts, violating Uncle Bob's guidance that *"Functions should have few arguments. Three is the maximum."*

**Example from `calculate_llm_predictions` (before refactor):**
```python
async def _process_row_async(
    genai_model: Any,
    prompt: str,
    json_schema: Union[str, None] = None,
    temperature: float = 0.0,
    llm_token_limit: int = -1,
    retry_attempts: int = 3,
    retry_wait_min_sec: float = 2.0,
    retry_wait_max_sec: float = 10.0,
    logger: Logger = ...,
    rate_limiter: Optional[AsyncLimiter] = None,
) -> Tuple[Optional[str], str]:
```

This creates several problems:
1. **Cognitive overhead**: 10 parameters are difficult to reason about
2. **Call site verbosity**: Every call must pass all parameters explicitly
3. **Fragile interfaces**: Adding a new parameter requires updating all call sites
4. **Testing burden**: Tests must construct many mock parameters

### Tools With Similar Patterns

| Tool | Async | Rate Limit | Retry | Max Concurrent |
|------|-------|------------|-------|----------------|
| `calculate_llm_predictions` | Yes | Yes (3000 rpm) | Yes (3) | Yes (10) |
| `make_http_request` | Yes | Yes (configurable) | Yes (3) | Yes (10) |

Both tools duplicate the same parameter extraction pattern:
```python
retry_attempts: int = config.parameters.get("retry_attempts", 3)
retry_wait_min_sec: float = config.parameters.get("retry_wait_min_sec", 2.0)
retry_wait_max_sec: float = config.parameters.get("retry_wait_max_sec", 10.0)
rate_limit_rpm: int = config.parameters.get("rate_limit_requests_per_minute", default)
max_concurrent: int = config.parameters.get("max_concurrent_requests", 10)
```

## Decision

### Phase 1: Tool-Specific ProcessingContext (Implemented)

Refactor `calculate_llm_predictions` to use an immutable `ProcessingContext` dataclass consistently:

```python
@dataclass(frozen=True)
class ProcessingContext:
    """Immutable context containing all dependencies for processing."""
    model: Any
    consensus_model: Optional[Any]
    model_name: str
    consensus_config: ConsensusConfig
    retry_config: RetryConfig
    json_schema_value: Optional[str]
    token_limit: int
    logger: Logger
    rate_limiter: Optional[AsyncLimiter] = None
```

**Refactored function signatures:**

| Function | Before | After |
|----------|--------|-------|
| `_process_row_async` | 10 params | 3 params (`context`, `prompt`, `temperature`) |
| `_select_consensus_async` | 10 params | 4 params (`context`, `original_prompt`, `candidate_responses`, `temperature`) |
| `process_row_with_consensus` | 4 params | 3 params (`context`, `index`, `prompt`) |

### Phase 2: Shared Base Class (Future)

Extract common configuration into a shared `ProcessingContext` base class:

```
src/common_core/
├── contexts/                          # NEW: Shared context classes
│   ├── __init__.py
│   ├── base.py                        # ProcessingContext base class
│   ├── retry_config.py                # RetryConfig (extracted)
│   └── rate_limit_config.py           # RateLimitConfig (new)
├── tools/
│   ├── calculate_llm_predictions.py   # Uses LLMProcessingContext
│   ├── make_http_request.py           # Uses HTTPProcessingContext
│   └── ...
```

**Proposed Base Class:**
```python
@dataclass(frozen=True)
class RetryConfig:
    """Immutable retry configuration."""
    attempts: int = 3
    wait_min_sec: float = 2.0
    wait_max_sec: float = 10.0


@dataclass(frozen=True)
class ProcessingContext:
    """Base context for async processing tools."""
    logger: Logger
    retry_config: RetryConfig
    rate_limiter: Optional[AsyncLimiter] = None
    max_concurrent: int = 10

    @classmethod
    def from_config(
        cls,
        config: ServiceConfig,
        logger: Logger,
        default_rate_limit: int = 0,
    ) -> "ProcessingContext":
        """Extract common processing parameters from ServiceConfig."""
        retry_config = RetryConfig(
            attempts=config.parameters.get("retry_attempts", 3),
            wait_min_sec=config.parameters.get("retry_wait_min_sec", 2.0),
            wait_max_sec=config.parameters.get("retry_wait_max_sec", 10.0),
        )
        rate_limit_rpm = config.parameters.get(
            "rate_limit_requests_per_minute", default_rate_limit
        )
        rate_limiter = AsyncLimiter(rate_limit_rpm, 60) if rate_limit_rpm > 0 else None
        return cls(
            logger=logger,
            retry_config=retry_config,
            rate_limiter=rate_limiter,
            max_concurrent=config.parameters.get("max_concurrent_requests", 10),
        )
```

**Tool-Specific Extensions:**
```python
@dataclass(frozen=True)
class LLMProcessingContext(ProcessingContext):
    """Extended context for LLM prediction tools."""
    model: Any = None
    consensus_model: Optional[Any] = None
    model_name: str = ""
    consensus_config: Optional[ConsensusConfig] = None
    json_schema_value: Optional[str] = None
    token_limit: int = -1


@dataclass(frozen=True)
class HTTPProcessingContext(ProcessingContext):
    """Extended context for HTTP request tools."""
    session: Any = None
    base_url: str = ""
    default_headers: Dict[str, str] = field(default_factory=dict)
```

### Migration Path

1. **Phase 1** (this PR): Refactor `calculate_llm_predictions` with tool-specific `ProcessingContext`
2. **Phase 2**: Extract `ProcessingContext` and `RetryConfig` to `contexts/` module
3. **Phase 3**: Refactor `make_http_request` to use `HTTPProcessingContext`
4. **Phase 4**: Consider refactoring other tools as needed

## Consequences

### Positive

1. **Reduced parameter count**: Functions now have 3-4 parameters instead of 10
2. **Improved testability**: Tests construct one `ProcessingContext` instead of many parameters
3. **Consistent patterns**: All async functions use the same context-passing pattern
4. **Maintainability**: Adding new config requires updating `ProcessingContext`, not multiple function signatures
5. **Immutability**: Frozen dataclasses prevent accidental state mutation
6. **Uncle Bob approved**: Clean, explicit dependencies, max 3 arguments for primary calls
7. **DRY**: Shared configuration extraction eliminates duplication (Phase 2)

### Negative

1. **Additional abstraction layer**: One more concept to understand
2. **Migration effort**: Existing tools need refactoring
3. **Inheritance complexity**: Base class pattern adds hierarchy (Phase 2)

### Neutral

- Context objects created once at tool entry, passed through call chain
- No performance impact (frozen dataclasses are efficient)
- Backward compatible (internal refactoring only)

## Implementation Details

### Design Principles

1. **Context as first parameter**: `context` is always the first parameter for consistency
2. **Row-specific values stay as parameters**: `prompt`, `temperature`, `index` vary per call
3. **Immutable contexts**: Use `frozen=True` to prevent mutation
4. **Composition over inheritance**: Use nested config objects (`RetryConfig`, `ConsensusConfig`)

### What Goes in ProcessingContext

| Category | Examples |
|----------|----------|
| **External dependencies** | `model`, `logger`, `rate_limiter` |
| **Configuration** | `retry_config`, `consensus_config`, `token_limit` |
| **Shared state** | `json_schema_value`, `model_name` |

### What Stays as Function Parameters

| Category | Examples |
|----------|----------|
| **Per-row values** | `prompt`, `index` |
| **Per-call variations** | `temperature` |
| **Results from previous calls** | `candidate_responses` |

## References

- Clean Code by Robert C. Martin (Uncle Bob) - Chapter 3: Functions
- Original `calculate_llm_predictions` refactoring PR
- Related tools: `make_http_request.py`, `database_integrations.py`
