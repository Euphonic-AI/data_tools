# data_tools (`common_core`)

> **Status: Unmaintained; provided as is.** This code was developed at Euphonic AI
> between 2024 and 2026 and is released under the MIT license. There are no
> releases, no support and no plans for further development. Issues and pull
> requests may not be answered.

`common_core` is a Python library of **composable data tools**: about 70
functions that load, transform, join, analyse, visualise and export tabular data
(pandas DataFrames). It also includes a **local workflow engine** that runs
pipelines of those tools described as DAGs.

At Euphonic AI, we use this library as the execution layer underneath our AI
analytics platform. It is part of our neuro-symbolic approach to agentic
reasoning over data assets drawn from disparate systems. An LLM agent (or a
person) decides what to compute, and expresses it as a workflow of well-defined,
deterministic operations that the engine runs. To answer a business question,
for example, an agent might pull opportunities from a CRM database, join them to
marketing activity from another CRM database, compute conversion rates by
segment, and render a chart to describe the data. The platform services that
build and serve those workflows are not part of this repository, along with most
of our datasource-specific connectors. What is here is the self-contained
library we build them on, and an extensible framework for adding
datasource-specific connectors.

You'll find data_tools useful if you want:

- a catalogue of well-documented, uniformly shaped DataFrame operations that an
  LLM agent can call as tools;
- a small engine for running DAGs of those operations locally, without a
  scheduler or cluster;
- reference implementations of SQL generation and validation, formula
  evaluation, feature importance (XGBoost and SHAP), deep feature synthesis
  over a relational schema, and LLM-per-row predictions with Gemini.

## Quickstart

Requirements: Python 3.12, [PDM](https://pdm-project.org), and the unixODBC
system library, which `pyodbc` needs at import time.

```bash
# Debian/Ubuntu: unixODBC (required) and the PostgreSQL ODBC driver (only for Postgres tools/tests)
sudo apt-get install -y unixodbc odbc-postgresql
```

On macOS, use `brew install unixodbc psqlodbc`.

```bash
git clone https://github.com/Euphonic-AI/data_tools.git
```

```bash
cd data_tools && pip install pdm && make setup
```

Run the demo. It needs no database, cloud account or API key:

```bash
pdm run python examples/quickstart.py
```

The demo builds a small sales table and runs it through the tools two ways:

1. **Direct calls:** `transform_generate_dataframe` → `transform_filter_dataframe`
   → `transform_aggregate_dataframe`, printing each intermediate DataFrame.
2. **As a workflow:** a two-node YAML DAG (`transform_apply_formula` →
   `transform_filter_dataframe`) run by the local engine through the
   `execute_workflow_file` tool.

`examples/api_retrieval_demo.py` shows `make_http_request` against a free public
test API (jsonplaceholder.typicode.com). It needs network access but no account or key.

### Which features need credentials

Everything except the tools below runs locally with no account or key:

| Feature | Needs |
|---|---|
| `retrieve_database_data`, `store_database_data`, `calculate_deep_feature_synthesis` | A PostgreSQL server |
| `calculate_llm_predictions`, `calculate_embeddings` | A Gemini API key (`LLM_API_KEY`) or a GCP project with Vertex AI |
| `find_relevant_data_objects` | PostgreSQL with pgvector, and Gemini as above |
| `retrieve_search_context` | A GCP project with Vertex AI Search |
| `make_http_request` | Whatever the target API needs |
| Salesforce and Marketo clients | Credentials for those services |
| `SECRET_SOURCE=gcp` | A GCP project with Secret Manager |

A [devcontainer](.devcontainer/devcontainer.json) is included for VS Code and
GitHub Codespaces. It uses the public `mcr.microsoft.com/devcontainers/python:1-3.12-bookworm`
image and runs `make setup` for you.

### Example: which channel wins enterprise deals?

This workflow joins three tables, keeps the enterprise accounts, and computes
the win rate and total deal value for each marketing channel. It needs no
database or API key. To use live data, replace the in-memory tables with
`retrieve_database_data` tasks.

```python
import json
import tempfile
from pathlib import Path

import pandas as pd
from common_core.data_classes.base_classes import ServiceConfig, ServiceData, ServiceMessage
from common_core.utils.tool_registry import get_tool

tables = {
    "accounts": pd.DataFrame({
        "account_id": [1, 2, 3, 4, 5],
        "segment": ["enterprise", "enterprise", "smb", "enterprise", "enterprise"],
    }),
    "opportunities": pd.DataFrame({
        "opp_account_id": [1, 2, 3, 4, 5],
        "won": [1, 1, 1, 0, 0],
        "amount": [90_000, 60_000, 8_000, 75_000, 40_000],
    }),
    "touches": pd.DataFrame({
        "touch_account_id": [1, 2, 3, 4, 5],
        "channel": ["webinar", "webinar", "email", "webinar", "email"],
    }),
}

def task(name, tool, inputs, **parameters):
    """One DAG node: a tool, where its inputs come from, and its parameters."""
    config = {"input_sources": inputs, "parameters": parameters}
    return {
        "name": name,
        "dependencies": [src.split(".")[0] for src in inputs.values() if "." in src],
        "templateRef": {"name": "eai-tools", "template": "eai-tools"},
        "arguments": {"parameters": [
            {"name": "node_type", "value": tool},
            {"name": "config", "value": json.dumps(config)},
        ]},
    }

tasks = [
    task("add-segment", "join_inner_dataframes",
         {"left": "opportunities", "right": "accounts"},
         dataframe_left_on_list=["opp_account_id"], dataframe_right_on_list=["account_id"]),
    task("add-channel", "join_inner_dataframes",
         {"left": "add-segment.output", "right": "touches"},
         dataframe_left_on_list=["account_id"], dataframe_right_on_list=["touch_account_id"]),
    task("enterprise-only", "transform_filter_dataframe",
         {"input": "add-channel.output"},
         dataframe_formula="segment == 'enterprise'"),
    task("win-rate-by-channel", "transform_aggregate_dataframe",
         {"input": "enterprise-only.output"},
         dataframe_groupby_column_names_list=["channel"],
         dataframe_aggregation_functions_dict={"won": "mean", "amount": "sum"}),
]
workflow = {
    "apiVersion": "argoproj.io/v1alpha1",
    "kind": "Workflow",
    "metadata": {"generateName": "win-rate-"},
    "spec": {"entrypoint": "main", "templates": [{"name": "main", "dag": {"tasks": tasks}}]},
}

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp, "win_rate.json")
    path.write_text(json.dumps(workflow))
    result = get_tool("execute_workflow_file")(
        ServiceMessage(data={
            name: ServiceData(uri="about:blank", dataframe=df) for name, df in tables.items()
        }),
        ServiceConfig(
            input_sources={name: name for name in tables},
            parameters={"workflow_file_path": str(path), "workflow_format": "json"},
            execution_config={"local_object_store_dir": str(Path(tmp, "store"))},
        ),
    )

key = "win-rate-by-channel.win-rate-by-channel.output.parquet"  # <node>.<artifact>
print(result.data[key].dataframe)
```

Output:

```
   channel       won    amount
0    email  0.000000   40000.0
1  webinar  0.666667  225000.0
```

## Core concepts and interfaces

Every tool has the same shape:

```python
def some_tool(msg: ServiceMessage, config: ServiceConfig) -> ServiceMessage
```

| Type | Module | What it is |
|---|---|---|
| `ServiceData` | `common_core.data_classes.base_classes` | A pandas DataFrame plus a `uri`. Can be built from a CSV/Parquet path (`ServiceData.from_uri`), a JSON string, or an in-memory DataFrame. |
| `ServiceMessage` | same | The envelope passed between tools: `data` (a dict of named `ServiceData`) and `metadata` (a free-form dict carried through a workflow). |
| `ServiceConfig` | same | How to run a tool: `input_sources` maps the tool's input names to keys in `msg.data`; `parameters` holds tool arguments; `execution_config` holds runtime settings such as the local object-store directory. |

Tools register themselves through the `@define_tool` decorator
(`common_core.tools.tool_decorator`) and are looked up by name:

```python
import pandas as pd
from common_core.data_classes.base_classes import ServiceConfig, ServiceData, ServiceMessage
from common_core.utils.tool_registry import get_tool, get_all_tools

df = pd.DataFrame({"name": ["Alice", "Bob", "Charlie"], "score": [85, 92, 78]})

filter_tool = get_tool("transform_filter_dataframe")
result = filter_tool(
    ServiceMessage(data={"input": ServiceData(uri="about:blank", dataframe=df)}),
    ServiceConfig(input_sources={"input": "input"}, parameters={"dataframe_formula": "score >= 80"}),
)
print(result.data["output"].dataframe)   # Alice and Bob
print(sorted(get_all_tools()))           # every registered tool name
```

Results are returned in `result.data["output"]` unless a tool documents other
output names. A few tools are `async` (for example `make_http_request` and
`calculate_llm_predictions`) and must be awaited. Each tool's docstring
describes its parameters, inputs, outputs and an example workflow node, and
the docstrings are also what an LLM agent sees. `retrieve_eai_tool_docstrings`
returns all of them as a table.

More examples: [docs/using-common-core-tools.md](docs/using-common-core-tools.md).

### Tool catalogue

| Category | Tools (prefix) | Purpose |
|---|---|---|
| Transform | `transform_*` | Filter, select, rename, sort, sample, pivot, transpose, explode and aggregate DataFrames; add computed columns with safe formula evaluation (`transform_apply_formula`); generate data from parameters; fix SQL dialects and workflow syntax. |
| Join / set ops | `join_*`, `intersect_dataframes`, `except_dataframes` | Inner, left, right, outer and cross joins, unions, zip, and set operations between DataFrames. |
| SQL generation | `calculate_*_statement`, `calculate_*_clause` | Build and validate SQL (`SELECT`, joins, `WHERE`, `GROUP BY`, `ORDER BY`, set operations) from structured parameters. |
| Retrieve | `retrieve_database_data`, `make_http_request`, `retrieve_uris`, `retrieve_search_context`, `find_relevant_data_objects` | Read from PostgreSQL (with optional on-disk query caching), call HTTP APIs with bearer, basic or OAuth auth, load files, query Vertex AI Search, and do semantic lookup of tables and columns with pgvector. |
| Analyse | `calculate_feature_importance_agent`, `calculate_deep_feature_synthesis`, `inspect_columns_info`, `calculate_computed_column` | XGBoost and SHAP feature importance, automated feature engineering over a Postgres schema, column profiling. |
| LLM | `calculate_llm_predictions`, `calculate_embeddings` | Per-row Gemini prompts with rate limiting, retries and region failover; text embeddings. |
| Render / export | `transform_render_*`, `export_output_artifacts`, `store_database_data` | Plotly charts, network graphs, Sankey diagrams, HTML and Markdown tables; write results to files or Postgres. |
| Workflows | `execute_workflow_file`, `execute_local_workflows`, `validate_workflow_syntax`, `retrieve_local_workflow_artifacts` | Validate and run tool DAGs locally and collect their outputs. |

There are also standalone REST clients for Salesforce
(`common_core.clients.salesforce_client`) and Marketo bulk extract
(`common_core.clients.marketo_client`), plus a secret fetcher that reads
environment variables or GCP Secret Manager (`SECRET_SOURCE=local|gcp`).

## Architecture

```
            ┌──────────────────────────────────────────────────────┐
 workflow   │ realtime_engine.component                            │
 YAML/JSON ─▶  parse DAG (utils.workflow_utils) → validate         │
            │  (tools.validation) → topological run of each node    │
            │  → node outputs persisted as Parquet in the           │
            │    object store (interfaces.object_store)             │
            └───────────────┬──────────────────────────────────────┘
                            │ node_type = tool name
                            ▼
 your code ─▶ utils.tool_registry.get_tool(name) ──▶ tools/*  (@define_tool)
                                                     │  ServiceMessage in/out
                         ┌───────────────────────────┼──────────────────────┐
                         ▼                           ▼                      ▼
              interfaces.llm (Gemini,     clients (Salesforce,     database_integrations
              region rotation),           Marketo, GCP secrets)    (Postgres via ODBC,
              interfaces.search (Vertex)                           query cache)
                                                              │
                                                        connectors (type → ODBC
                                                        connection string)
```

| Package | Responsibility |
|---|---|
| `data_classes/` | `ServiceMessage`, `ServiceData`, `ServiceConfig`, plus the workflow and feature-synthesis models. |
| `tools/` | The tools. `tool_decorator.py` handles registration, input resolution, metadata substitution, timing and error capture. `validation/` checks formulas, node references and workflow structure. |
| `realtime_engine/` | Runs a workflow DAG in-process: resolves each task's `input_sources` from upstream outputs, runs the tool, and records status, timing and logs per node. |
| `utils/` | Tool registry, Parquet serialization that preserves dtypes, OAuth token helper, workflow models and parsing, logging setup. |
| `interfaces/` | Thin adapters: LLM provider (Gemini), object store (local filesystem), search (Vertex AI Search). |
| `connectors/` | Registry mapping a connection's `type` to an ODBC connection string; built-in `postgres`. See [docs/adding-a-data-connector.md](docs/adding-a-data-connector.md). |
| `clients/` | REST clients for Salesforce, Marketo and GCP Secret Manager. |
| `global_config/` | `pydantic-settings` configuration. Every setting can be overridden by an environment variable (see `settings.py`). |
| `reports/` | JSON-Schema definitions, examples and validation for structured analysis reports. |

Workflows use the [Argo Workflows](https://argoproj.github.io/workflows/) YAML
format. Each DAG task names a registered tool in its `node_type` parameter and
passes that tool's `ServiceConfig` as JSON in its `config` parameter. In
production these DAGs ran on Argo/Kubernetes. The local engine here runs the
same files in a single Python process. Design decisions are recorded in
[docs/adr/](docs/adr/).

## Configuration

Settings live in `common_core.global_config.settings.Settings` and can be set
through environment variables or a `.env` file. The ones you are most likely to
need:

| Variable | Used for |
|---|---|
| `LLM_API_KEY` | Gemini API key for the LLM tools (with `LLM_USE_VERTEX=false`) |
| `LLM_USE_VERTEX`, `GOOGLE_PROJECT`, `LLM_VERTEX_REGIONS` | Run LLM calls through Vertex AI instead of an API key |
| `SECRET_SOURCE` | `local` (environment variables, the default) or `gcp` (Secret Manager) |
| `LOCAL_OBJECT_STORE` | Where workflow node outputs are written |
| `LOGGING_LEVEL` | Log level (default `INFO`) |

Database connections are passed to tools by **name**. The tool reads the
environment variable of that name, which holds base64-encoded JSON such as
`{"type": "postgres", "host": ..., "port": ..., "database": ..., "user": ..., "password": ...}`.

### Data connectors

The JSON's `type` selects a registered ODBC connector (`common_core.connectors`).
Built in: `postgres`. Adding another database takes one small registered
function. REST APIs work through `make_http_request` with bearer, API-key,
basic or OAuth auth, with no new code. See
[docs/adding-a-data-connector.md](docs/adding-a-data-connector.md) for how to
add a connector of each kind.

## Running the tests

```bash
make test        # unit tests
```

```bash
make lint        # flake8, mypy, black --check, pydocstyle
```

Tests that need external services skip themselves when those services aren't
configured:

- **PostgreSQL** tests need a server with the `pgvector` extension. Set
  `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER` and
  `POSTGRES_PASSWORD` (CI uses the `pgvector/pgvector:pg16` image).
- **LLM** tests (`--llm`) need `LLM_API_KEY` or Vertex credentials.
- **Integration** tests (`make test-integration`) need Vertex AI Search,
  Salesforce or Marketo credentials.

CI ([.github/workflows/ci.yaml](.github/workflows/ci.yaml)) runs lint, the unit
tests against a Postgres service container, and the quickstart demo.

## Repository layout

```
src/common_core/     the library
tests/               pytest suite and fixtures (tests/data, tests/workflows; see tests/data/README.md)
examples/            quickstart.py (offline demo), api_retrieval_demo.py (public test API)
docs/                usage guide, connector guide, ADRs, LLM prompt templates for building workflows
.devcontainer/       VS Code / Codespaces setup
```

## Naming

The repository is called `data_tools`, but the Python package keeps its original
name, `common_core`, for now.

## License

MIT. See [LICENSE](LICENSE).
