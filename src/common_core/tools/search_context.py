"""Retrieve search context from a Vertex AI Search datastore."""

# Standard Libraries
import json
from logging import Logger

# Third Party Libraries
import pandas as pd

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger


def _format_retrieved_context(results: list) -> str:
    """Format search results as numbered plain-text context for prompt injection."""
    if not results:
        return ""
    return "\n\n".join(f"[Source {i + 1}] {r.content}" for i, r in enumerate(results))


def _build_citations_json(results: list) -> str:
    """Build a JSON array of citation metadata from search results."""
    if not results:
        return "[]"
    citations = []
    for r in results:
        snippet = r.content[:500] if r.content else ""
        citations.append(
            {
                "document_id": r.document_id,
                "title": r.metadata.get("title", ""),
                "relevance_score": r.relevance_score,
                "snippet": snippet,
                "author": r.metadata.get("author", ""),
                "date_created": r.metadata.get("date_created", ""),
                "conversation_id": r.metadata.get("conversation_id", ""),
            }
        )
    return json.dumps(citations)


@define_tool(
    required_input_sources=["input"],
    required_parameters=[
        "vertex_ai_search_serving_config",
        "dataframe_query_column_name",
    ],
    optional_parameters=["search_max_results"],
    parameter_types={
        "vertex_ai_search_serving_config": "str",
        "dataframe_query_column_name": "str",
        "search_max_results": "int",
    },
    category="retrieve",
    display_name="Retrieve Search Context",
)
def retrieve_search_context(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("retrieve_search_context"),
) -> ServiceMessage:
    r"""Retrieve relevant context from a Vertex AI Search datastore for each query row.

    Searches for each query in the input dataframe and returns formatted context
    ready for prompt injection, plus structured citation metadata.

    ### Required Input Sources:
    - input: DataFrame containing a query column.

    ### Required Parameters:
    - vertex_ai_search_serving_config (str): Full serving config resource path.
    - dataframe_query_column_name (str): Column containing search queries.

    ### Optional Parameters:
    - search_max_results (int): Maximum search results per query (default: 20).

    ### Returns:
        ServiceMessage: Input dataframe with two columns added:
        - retrieved_context (str): Formatted text with [Source N] numbering.
        - citations (str): JSON array of citation objects with document_id,
          title, relevance_score, snippet, author, date_created, conversation_id.
    """
    from common_core.interfaces.search.vertex_search import search_datastore

    serving_config = config.parameters["vertex_ai_search_serving_config"]
    query_col = config.parameters["dataframe_query_column_name"]
    default_max_results = 20
    raw_max_results = config.parameters.get("search_max_results", default_max_results)
    try:
        max_results = int(raw_max_results)
        if max_results <= 0 or max_results > 1000:
            logger.warning(
                "search_max_results value '%s' out of bounds; using default %d.",
                raw_max_results,
                default_max_results,
            )
            max_results = default_max_results
    except (TypeError, ValueError):
        logger.warning(
            "Cannot convert search_max_results '%s' to int; using default %d.",
            raw_max_results,
            default_max_results,
        )
        max_results = default_max_results

    input_df = msg.data[config.input_sources["input"]].dataframe
    result_df = input_df.copy(deep=True)

    retrieved_contexts = []
    citations_list = []

    for _, row in result_df.iterrows():
        query = row.get(query_col, "")

        if pd.isna(query) or not query:
            logger.debug("Skipping empty query row")
            retrieved_contexts.append("")
            citations_list.append("[]")
            continue

        try:
            results = search_datastore(
                serving_config=serving_config,
                query=str(query),
                max_results=max_results,
                logger=logger,
            )
            retrieved_contexts.append(_format_retrieved_context(results))
            citations_list.append(_build_citations_json(results))
        except Exception as e:
            logger.warning(f"Search failed for query '{str(query)[:100]}': {e}")
            retrieved_contexts.append("")
            citations_list.append("[]")

    result_df["retrieved_context"] = retrieved_contexts
    result_df["citations"] = citations_list

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=result_df)},
    )
