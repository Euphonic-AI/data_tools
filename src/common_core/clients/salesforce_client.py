"""Salesforce REST + Tooling API client (sync, functional).

Thin wrapper over ``simple-salesforce`` that reuses the OAuth token cache in
``common_core.utils.oauth_utils``. Each call resolves an ``OAuthConfig`` to a
session; the underlying access token is fetched once per TTL window and reused
from disk on subsequent calls.

API call accounting (assuming OAuth cache hit):

* ``query`` / ``tooling_query``: 1 call per page of results. Salesforce REST
  query results paginate at 2000 records per page by default. Override via the
  ``Sfdc-Query-Options: batchSize=N`` request header, range 200-2000. The
  ``query`` helper here follows ``nextRecordsUrl`` transparently, so callers
  see all rows. For flow listings, typical orgs return well under 2000 rows
  per query, so ``list_flow_definitions`` and ``list_flows`` are 1 call each.
* ``get_sobject`` / ``get_tooling_sobject`` / ``get_flow``: 1 call per record.
* First call within a token TTL window also incurs a 1-call OAuth login.
"""

# standard library
from typing import Any, Iterable, Optional, cast
from urllib.parse import quote

# third party
from simple_salesforce import Salesforce

# local
from common_core.utils.logger_utils import get_logger
from common_core.utils.oauth_utils import OAuthConfig, get_oauth_token


logger = get_logger("salesforce_client")

DEFAULT_API_VERSION = "60.0"

# Field projections used by the flow-convenience helpers. Kept here so the
# returned record shape is stable across callers without forcing them to write
# SOQL by hand.
_FLOW_DEFINITION_FIELDS = (
    "Id",
    "DeveloperName",
    "NamespacePrefix",
    "ActiveVersionId",
    "LatestVersionId",
)

_FLOW_VERSION_FIELDS = (
    "Id",
    "DefinitionId",
    "MasterLabel",
    "ApiVersion",
    "VersionNumber",
    "Status",
    "ProcessType",
    "Description",
)


def build_salesforce_oauth_config(
    *,
    consumer_key: str,
    consumer_secret: str,
    grant_type: str = "password",
    username: Optional[str] = None,
    password: Optional[str] = None,
    security_token: Optional[str] = None,
    login_url: str = "https://login.salesforce.com",
) -> OAuthConfig:
    """Build an ``OAuthConfig`` for Salesforce.

    Mirrors the password-grant logic used by the ODBC integration:
    when ``security_token`` is set, it is appended to ``password`` before
    being sent to the token endpoint.

    Args:
        consumer_key: Connected App consumer key (OAuth client_id).
        consumer_secret: Connected App consumer secret (OAuth client_secret).
        grant_type: ``password`` or ``client_credentials``.
        username: Required for password grant.
        password: Required for password grant.
        security_token: Optional. Appended to ``password`` if provided.
        login_url: Salesforce login URL (no trailing path).

    Returns:
        An ``OAuthConfig`` ready to hand to any function in this module.
    """
    if grant_type == "password":
        if not username or not password:
            raise ValueError(
                "username and password are required for the password grant"
            )
        if security_token:
            password = password + security_token
    # Build via dict + **kwargs because OAuthConfig has a number of
    # Optional fields that mypy treats as required-by-name with a direct
    # constructor call. The pattern matches database_integrations.py.
    config_kwargs: dict[str, Any] = {
        "grant_type": grant_type,
        "username": username,
        "password": password,
        "consumer_key": consumer_key,
        "consumer_secret": consumer_secret,
        "login_url": login_url,
    }
    return OAuthConfig(**config_kwargs)


def make_session(
    oauth: OAuthConfig, api_version: str = DEFAULT_API_VERSION
) -> Salesforce:
    """Return a ``simple_salesforce.Salesforce`` session bound to a cached token.

    The access token is fetched via ``get_oauth_token``, which is disk-cached
    on credentials hash with a TTL of ``expires_in - token_cache_buffer_seconds``.
    On a cache hit there is no network call; on miss, one POST to the token
    endpoint. The Salesforce session object itself is cheap (no auth handshake
    of its own) — it just wires the access token and instance URL into a
    requests-backed client.
    """
    token = get_oauth_token(oauth)
    access_token = token.get("access_token")
    instance_url = token.get("instance_url")
    if not access_token or not instance_url:
        raise ValueError(
            "Salesforce OAuth response is missing access_token or instance_url. "
            "Verify the Connected App has the requested OAuth flow enabled and "
            "the login_url points at a Salesforce token endpoint."
        )
    return Salesforce(
        instance_url=instance_url,
        session_id=access_token,
        version=api_version,
    )


# --- query primitives -----------------------------------------------------


def query(
    oauth: OAuthConfig,
    soql: str,
    *,
    include_deleted: bool = False,
    api_version: str = DEFAULT_API_VERSION,
) -> list[dict[str, Any]]:
    """Run a standard SOQL query against the REST API.

    Follows ``nextRecordsUrl`` transparently via simple-salesforce's
    ``query_all``. Returns the records with the synthetic ``attributes`` field
    stripped so callers see only the projected columns.
    """
    sf = make_session(oauth, api_version=api_version)
    result = sf.query_all(soql, include_deleted=include_deleted)
    return _strip_attrs(result["records"])


def tooling_query(
    oauth: OAuthConfig,
    soql: str,
    *,
    api_version: str = DEFAULT_API_VERSION,
) -> list[dict[str, Any]]:
    """Run a SOQL query against the Tooling API.

    Use for metadata-layer objects that aren't visible to the standard query
    endpoint: ``Flow``, ``FlowDefinition``, ``ApexClass``, ``ApexTrigger``,
    ``CustomField``, ``ValidationRule``, ``ProcessDefinition``, etc.

    Pagination follows ``nextRecordsUrl``; see module docstring for batch
    size details. The OAuth token is resolved once at the start of the call
    and reused across all pages — for the documented use cases (flow
    listings, typically well under 2000 rows = 1 page) this is fine. If you
    expect a result set large enough that pagination could span the token
    TTL, split the query or invoke ``tooling_query`` multiple times rather
    than relying on a single call to refresh the token mid-iteration.
    """
    sf = make_session(oauth, api_version=api_version)
    encoded = quote(soql, safe="")
    page = sf.toolingexecute(f"query/?q={encoded}", method="GET")
    records = list(page.get("records", []))
    while not page.get("done", True):
        next_url = page.get("nextRecordsUrl")
        if not next_url:
            break
        page = sf.toolingexecute(_tooling_path_from_next_url(next_url), method="GET")
        records.extend(page.get("records", []))
    return _strip_attrs(records)


def get_sobject(
    oauth: OAuthConfig,
    object_type: str,
    record_id: str,
    *,
    fields: Optional[Iterable[str]] = None,
    api_version: str = DEFAULT_API_VERSION,
) -> dict[str, Any]:
    """GET a standard sObject by Id.

    When ``fields`` is omitted, returns all fields the user can read; when
    provided, restricts the projection server-side via the ``fields``
    query-string parameter.
    """
    sf = make_session(oauth, api_version=api_version)
    path = f"sobjects/{object_type}/{record_id}"
    params = {"fields": ",".join(fields)} if fields else None
    result = sf.restful(path, params=params, method="GET")
    return _strip_attr(cast(dict[str, Any], result))


def get_tooling_sobject(
    oauth: OAuthConfig,
    object_type: str,
    record_id: str,
    *,
    fields: Optional[Iterable[str]] = None,
    api_version: str = DEFAULT_API_VERSION,
) -> dict[str, Any]:
    """GET a Tooling API sObject by Id (e.g. ``Flow``, ``FlowDefinition``).

    Pass ``fields=["Metadata"]`` on a ``Flow`` record to retrieve the full
    node graph; ``Metadata`` is heavy and is not returned by SOQL projections,
    so callers should only request it when actually inspecting flow contents.
    """
    sf = make_session(oauth, api_version=api_version)
    path = f"sobjects/{object_type}/{record_id}"
    if fields:
        path += f"?fields={','.join(fields)}"
    result = sf.toolingexecute(path, method="GET")
    return _strip_attr(cast(dict[str, Any], result))


# --- flow conveniences ----------------------------------------------------


def list_flow_definitions(
    oauth: OAuthConfig,
    *,
    namespace: Optional[str] = None,
    api_version: str = DEFAULT_API_VERSION,
) -> list[dict[str, Any]]:
    """List all ``FlowDefinition`` records (one row per flow, not per version).

    Each row carries ``ActiveVersionId`` and ``LatestVersionId``, which can be
    handed to ``get_flow`` for full inspection.
    """
    soql = f"SELECT {', '.join(_FLOW_DEFINITION_FIELDS)} FROM FlowDefinition"
    if namespace is not None:
        soql += f" WHERE NamespacePrefix = '{_escape_soql_literal(namespace)}'"
    return tooling_query(oauth, soql, api_version=api_version)


def list_flows(
    oauth: OAuthConfig,
    *,
    status: Optional[str] = None,
    process_type: Optional[str] = None,
    api_version: str = DEFAULT_API_VERSION,
) -> list[dict[str, Any]]:
    """List ``Flow`` version records.

    Args:
        oauth: OAuth config for the target org.
        status: Optional. One of ``Active``, ``Obsolete``, ``Draft``,
            ``InvalidDraft``.
        process_type: Optional. e.g. ``Flow`` (screen flow),
            ``AutoLaunchedFlow``, ``RecordTriggered``,
            ``PlatformEventTriggered``, ``Workflow``.
        api_version: Salesforce API version (default 60.0).
    """
    soql = f"SELECT {', '.join(_FLOW_VERSION_FIELDS)} FROM Flow"
    clauses = []
    if status is not None:
        clauses.append(f"Status = '{_escape_soql_literal(status)}'")
    if process_type is not None:
        clauses.append(f"ProcessType = '{_escape_soql_literal(process_type)}'")
    if clauses:
        soql += " WHERE " + " AND ".join(clauses)
    return tooling_query(oauth, soql, api_version=api_version)


def get_flow(
    oauth: OAuthConfig,
    flow_id: str,
    *,
    include_metadata: bool = False,
    api_version: str = DEFAULT_API_VERSION,
) -> dict[str, Any]:
    """Fetch a single flow version by Id.

    When ``include_metadata=True``, the response includes the ``Metadata``
    field, which is the full JSON node graph (decisions, actions, connectors,
    variables) — the same content the Metadata API serves as XML. Leave it
    off for cheap inspection of headers / status / version number.
    """
    fields = list(_FLOW_VERSION_FIELDS)
    if include_metadata:
        fields.append("Metadata")
    return get_tooling_sobject(
        oauth, "Flow", flow_id, fields=fields, api_version=api_version
    )


# --- internals ------------------------------------------------------------


def _strip_attrs(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_strip_attr(r) for r in records]


def _strip_attr(record: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in record.items() if k != "attributes"}


def _escape_soql_literal(value: str) -> str:
    # Per the SOQL string-literal grammar, backslash must be escaped first so
    # subsequent replacements don't double-escape its companion. The full set
    # is: \\ \" \' \n \r \t \b \f. We do not escape \", but include it for
    # completeness — Salesforce accepts double-quoted literals via REST.
    value = value.replace("\\", "\\\\")
    return (
        value.replace("'", "\\'")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
        .replace("\b", "\\b")
        .replace("\f", "\\f")
    )


def _tooling_path_from_next_url(next_url: str) -> str:
    # nextRecordsUrl for tooling queries looks like:
    #   /services/data/v60.0/tooling/query/01gXX0000004CAAQAS-2000
    # simple-salesforce's toolingexecute prepends base_url + 'tooling/',
    # so strip everything up to and including '/tooling/'.
    marker = "/tooling/"
    idx = next_url.find(marker)
    if idx == -1:
        raise ValueError(f"Unexpected Tooling API nextRecordsUrl: {next_url!r}")
    start = idx + len(marker)
    return next_url[start:]
