#!/usr/bin/env python3
"""Demo of the make_http_request tool against a free public test API.

Needs network access but no account or API key. It calls
https://jsonplaceholder.typicode.com, a public fake REST API. To point it at
another server with the same routes, set DEMO_BASE_URL.

Run it from the repository root:

    pdm run python examples/api_retrieval_demo.py

It shows three patterns:

1. A single GET request, with the JSON response parsed into a DataFrame.
2. One GET request per row of an input DataFrame (endpoint paths in a column).
3. One POST request per row, with JSON bodies in a column.

``make_http_request`` reads the connection (base URL and authentication) from
a named secret. With the default ``SECRET_SOURCE=local`` that secret is an
environment variable holding base64-encoded JSON, which this script sets.
"""

import asyncio
import base64
import json
import os

import pandas as pd

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.utils.tool_registry import get_tool

BASE_URL = os.getenv("DEMO_BASE_URL", "https://jsonplaceholder.typicode.com")
CONNECTION_NAME = "DEMO_PUBLIC_API"

make_http_request = get_tool("make_http_request")


def set_connection() -> None:
    """Store the connection JSON where the local secret source will find it."""
    connection = {"auth_type": "none", "base_url": BASE_URL}
    os.environ[CONNECTION_NAME] = base64.b64encode(
        json.dumps(connection).encode()
    ).decode()


def run(parameters: dict, input_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Run make_http_request and return its output DataFrame."""
    data = {}
    input_sources = {}
    if input_df is not None:
        data["input"] = ServiceData(uri="about:blank", dataframe=input_df)
        input_sources["input"] = "input"
    config = ServiceConfig(
        input_sources=input_sources,
        parameters={"api_connection_name": CONNECTION_NAME, **parameters},
    )
    result = asyncio.run(make_http_request(ServiceMessage(data=data), config))
    if "output" not in result.data:
        raise RuntimeError(f"make_http_request failed: {result.metadata}")
    return result.data["output"].dataframe


def demo_single_get() -> None:
    """GET /users and parse the JSON array into a DataFrame."""
    print("\n== 1. Single GET request ==")
    df = run({"api_method": "GET", "api_endpoint_path": "/users"})
    users = pd.json_normalize(json.loads(df["response_text"].iloc[0]))
    print(f"Retrieved {len(users)} users")
    print(users[["id", "name", "email", "address.city"]].head(3).to_string())


def demo_get_per_row() -> None:
    """GET one endpoint per DataFrame row."""
    print("\n== 2. One GET request per row ==")
    posts = pd.DataFrame({"endpoint": ["/posts/1", "/posts/2", "/posts/3"]})
    df = run(
        {
            "api_method": "GET",
            "dataframe_endpoint_column_name": "endpoint",
            "max_concurrent_requests": 3,
        },
        posts,
    )
    df["title"] = df["response_text"].map(lambda text: json.loads(text)["title"])
    print(df[["endpoint", "title"]].to_string())


def demo_post_per_row() -> None:
    """POST one JSON body per DataFrame row."""
    print("\n== 3. One POST request per row ==")
    bodies = pd.DataFrame(
        {
            "endpoint": ["/posts", "/posts"],
            "body": [
                json.dumps({"title": "first", "body": "hello", "userId": 1}),
                json.dumps({"title": "second", "body": "world", "userId": 2}),
            ],
        }
    )
    df = run(
        {
            "api_method": "POST",
            "dataframe_endpoint_column_name": "endpoint",
            "dataframe_body_column_name": "body",
            "api_headers": {"Content-Type": "application/json"},
            "response_column_name": "created",
        },
        bodies,
    )
    print(df[["body", "created"]].to_string())


def main() -> None:
    """Run all demos."""
    set_connection()
    print(f"Using {BASE_URL}")
    for demo in (demo_single_get, demo_get_per_row, demo_post_per_row):
        demo()


if __name__ == "__main__":
    main()
