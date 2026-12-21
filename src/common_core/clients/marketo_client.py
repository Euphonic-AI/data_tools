"""Marketo REST + Bulk Extract API client (sync, functional).

Thin wrapper over ``requests`` that reuses the OAuth token cache in
``common_core.utils.oauth_utils``. Each call resolves an ``OAuthConfig`` to a
``MarketoSession`` (access token + base URL); the underlying access token is
fetched once per TTL window and reused from disk on subsequent calls.

The primary surface is the **Bulk Extract API** — an async create / enqueue
/ poll / download flow used to pull large volumes of activities, leads, or
program-member rows without burning the synchronous REST call quota. A
``run_export`` one-shot helper composes the four steps for the common case.

API call accounting (assuming OAuth cache hit):

* ``create_export``: 1 call.
* ``enqueue_export``: 1 call.
* ``get_export_status``: 1 call per poll. ``wait_for_export`` polls until
  the job reaches a terminal state (``Completed``, ``Failed``, ``Cancelled``).
* ``download_export_file``: 1 call. File downloads do **not** count against
  the per-day REST call quota — they count against the separate 500MB/day
  bulk-extract bandwidth quota.
* ``cancel_export``: 1 call.
* ``list_exports``: 1 call per page (~300 jobs/page).
* First call within an OAuth TTL window also incurs a 1-call token fetch.

Marketo's bulk endpoints have hard limits documented in the API:

* ``createdAt`` date range: max 31 days per job.
* ``activityTypeIds``: up to 10 per job.
* Concurrent jobs: 10 queued, 2 running (default subscription).
* Daily extract bandwidth: 500MB across all jobs (default subscription).
"""

# standard library
import csv
import io
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

# third party
import requests

# local
from common_core.utils.logger_utils import get_logger
from common_core.utils.oauth_utils import OAuthConfig, get_oauth_token


logger = get_logger("marketo_client")

DEFAULT_POLL_INTERVAL_SECONDS = 10
DEFAULT_TIMEOUT_SECONDS = 3600
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60

# Marketo REST endpoint limits (see Marketo Activities API docs).
MAX_ACTIVITY_TYPE_IDS_PER_CALL = 10
MAX_LEAD_IDS_PER_CALL = 30
# /rest/v1/leads.json?filterType=...&filterValues=... accepts up to 300 values
# per call (URL length limit), distinct from the activities cap above.
MAX_FILTER_VALUES_PER_CALL = 300

# Bulk export entities recognized by Marketo. The path segment is used as-is
# in the URL (``program/members`` is the actual endpoint name, slash and all).
VALID_BULK_ENTITIES = ("leads", "activities", "program/members")

# Terminal states for a bulk export job. ``wait_for_export`` stops polling
# once a job reaches any of these.
TERMINAL_STATUSES = frozenset({"Completed", "Failed", "Cancelled"})

# Reasons ``get_activities`` may stop paging early. ``cursor_exhausted`` is the
# natural-completion case (Marketo signalled ``moreResult: false``); the others
# are caller-imposed caps. ``last_record_date`` on the result describes how far
# the cursor we *kept* advanced — empty pages in between may have advanced the
# underlying cursor further, so callers re-running with that timestamp as
# ``sinceDatetime`` may see some overlap but will not miss records.
STOP_REASON_CURSOR_EXHAUSTED = "cursor_exhausted"
STOP_REASON_MAX_RECORDS = "max_records"
STOP_REASON_MAX_API_CALLS = "max_api_calls"
STOP_REASON_STOP_PREDICATE = "stop_predicate"
STOP_REASONS = frozenset(
    {
        STOP_REASON_CURSOR_EXHAUSTED,
        STOP_REASON_MAX_RECORDS,
        STOP_REASON_MAX_API_CALLS,
        STOP_REASON_STOP_PREDICATE,
    }
)


@dataclass(frozen=True)
class MarketoSession:
    """Resolved Marketo session: access token + base URL.

    Use ``make_session`` to construct one from an ``OAuthConfig``. Cheap to
    rebuild on each call — the underlying ``get_oauth_token`` is disk-cached.
    """

    access_token: str
    base_url: str


@dataclass(frozen=True)
class GetActivitiesResult:
    """Result of a paged activities pull.

    Carries both the records themselves and the cursor-coverage metadata a
    caller needs to reason about what was (and wasn't) fetched — specifically
    so a caller that stops early via ``max_records``, ``max_api_calls``, or a
    ``stop_predicate`` knows how far through the underlying activity stream
    the pull actually reached.

    Attributes:
        records: The activity records that survived all filters and caps,
            in the order Marketo returned them.
        api_calls_made: Total REST calls issued during the pull, including
            the initial ``/activities/pagingtoken.json`` seed call and every
            ``/activities.json`` page (empty pages included).
        last_record_date: ``activityDate`` of the latest record in
            ``records``, or ``None`` if no records were kept. This is a
            **lower bound** on the cursor position, not its exact location:
            Marketo's paging token advances through the underlying stream
            before applying ``activityTypeIds`` / ``leadIds`` filters, so
            empty pages between this date and the cursor's true end are
            invisible. Re-running with ``sinceDatetime=last_record_date``
            yields a few duplicates at worst, never gaps.
        stopped_reason: One of :data:`STOP_REASONS`. ``cursor_exhausted``
            means Marketo signalled ``moreResult: false`` — the natural
            end. The others mean the caller's cap was hit.
    """

    records: list[dict[str, Any]]
    api_calls_made: int
    last_record_date: Optional[str]
    stopped_reason: str


def build_marketo_oauth_config(
    *,
    client_id: str,
    client_secret: str,
    base_url: str,
) -> OAuthConfig:
    """Build an ``OAuthConfig`` for Marketo's client-credentials grant.

    Args:
        client_id: OAuth client ID from a Marketo LaunchPoint service.
        client_secret: OAuth client secret from a Marketo LaunchPoint service.
        base_url: Marketo REST endpoint host root, e.g.
            ``https://XXX-YYY-ZZZ.mktorest.com`` (no trailing ``/rest``).

    Returns:
        An ``OAuthConfig`` whose ``token_url`` is
        ``{base_url}/identity/oauth/token``.
    """
    token_url = _normalize_base_url(base_url) + "/identity/oauth/token"
    config_kwargs: dict[str, Any] = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "token_url": token_url,
    }
    return OAuthConfig(**config_kwargs)


def make_session(oauth: OAuthConfig, base_url: str) -> MarketoSession:
    """Return a ``MarketoSession`` bound to a cached access token.

    The access token is fetched via ``get_oauth_token``, which is disk-cached
    on credentials hash with a TTL of ``expires_in - token_cache_buffer_seconds``.
    On a cache hit there is no network call; on miss, one POST to
    ``{base_url}/identity/oauth/token``.
    """
    token = get_oauth_token(oauth)
    access_token = token.get("access_token")
    if not access_token:
        raise ValueError(
            "Marketo OAuth response is missing access_token. Verify the "
            "LaunchPoint service is active and client_id/client_secret match."
        )
    return MarketoSession(
        access_token=access_token, base_url=_normalize_base_url(base_url)
    )


# --- bulk export primitives ----------------------------------------------


def create_export(
    session: MarketoSession,
    entity: str,
    *,
    filter: dict[str, Any],
    fields: Optional[Iterable[str]] = None,
    format: str = "CSV",
    column_header_names: Optional[dict[str, str]] = None,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Create a bulk export job (does not start it — see ``enqueue_export``).

    Args:
        session: Authenticated Marketo session.
        entity: One of ``leads``, ``activities``, ``program/members``.
        filter: Marketo filter object. For ``activities``, typical keys are
            ``createdAt`` (``{"startAt": ISO8601, "endAt": ISO8601}``),
            ``activityTypeIds`` (max 10), and ``staticListId`` /
            ``smartListId`` / ``leadIds`` (max 30). For ``leads``, typical
            keys are ``createdAt`` / ``updatedAt`` / ``staticListId`` /
            ``smartListId``.
        fields: Optional. For ``leads`` only — list of lead-attribute API
            names to project. Activities have a fixed schema and ignore this.
        format: ``CSV`` (default), ``TSV``, or ``SSV``.
        column_header_names: Optional. Map of internal field name → output
            header. Use to rename columns in the produced file.
        request_timeout_seconds: Per-call HTTP timeout.

    Returns:
        The bulk job descriptor (``exportId``, ``status``, ``createdAt``,
        etc.). The ``exportId`` is the handle used by subsequent calls.
    """
    _validate_entity(entity)
    body: dict[str, Any] = {"filter": filter, "format": format}
    if fields is not None:
        body["fields"] = list(fields)
    if column_header_names is not None:
        body["columnHeaderNames"] = column_header_names

    url = _bulk_url(session, entity, "export/create.json")
    data = _post_json(session, url, body, timeout=request_timeout_seconds)
    return _first_result(data, op=f"create_export {entity}")


def enqueue_export(
    session: MarketoSession,
    entity: str,
    export_id: str,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Move a created export from ``Created`` → ``Queued`` so Marketo runs it."""
    _validate_entity(entity)
    url = _bulk_url(session, entity, f"export/{export_id}/enqueue.json")
    data = _post_json(session, url, body=None, timeout=request_timeout_seconds)
    return _first_result(data, op=f"enqueue_export {entity}/{export_id}")


def get_export_status(
    session: MarketoSession,
    entity: str,
    export_id: str,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Return the current job descriptor (includes ``status`` and ``fileSize``)."""
    _validate_entity(entity)
    url = _bulk_url(session, entity, f"export/{export_id}/status.json")
    data = _get_json(session, url, timeout=request_timeout_seconds)
    return _first_result(data, op=f"get_export_status {entity}/{export_id}")


def cancel_export(
    session: MarketoSession,
    entity: str,
    export_id: str,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Cancel a pending or running export."""
    _validate_entity(entity)
    url = _bulk_url(session, entity, f"export/{export_id}/cancel.json")
    data = _post_json(session, url, body=None, timeout=request_timeout_seconds)
    return _first_result(data, op=f"cancel_export {entity}/{export_id}")


def list_exports(
    session: MarketoSession,
    entity: str,
    *,
    status: Optional[Iterable[str]] = None,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """List bulk export jobs for an entity.

    Marketo retains job metadata for ~30 days. Pages through ``nextPageToken``
    transparently and returns the flattened list.

    Args:
        session: Authenticated session.
        entity: One of the bulk entities.
        status: Optional. Restrict to jobs in any of these states (Marketo
            accepts a comma-separated list).
    """
    _validate_entity(entity)
    base = _bulk_url(session, entity, "export.json")
    params: dict[str, str] = {}
    if status:
        params["status"] = ",".join(status)

    jobs: list[dict[str, Any]] = []
    page_token: Optional[str] = None
    while True:
        page_params = dict(params)
        if page_token:
            page_params["nextPageToken"] = page_token
        data = _get_json(
            session, base, params=page_params, timeout=request_timeout_seconds
        )
        _raise_if_error(data, op=f"list_exports {entity}")
        jobs.extend(data.get("result", []) or [])
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return jobs


def download_export_file(
    session: MarketoSession,
    entity: str,
    export_id: str,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> bytes:
    """Download a completed export's raw file bytes.

    File downloads count against the separate 500MB/day bulk-extract
    bandwidth quota, not the per-day REST call quota.
    """
    _validate_entity(entity)
    url = _bulk_url(session, entity, f"export/{export_id}/file.json")
    response = requests.get(
        url, headers=_auth_headers(session), timeout=request_timeout_seconds
    )
    if not (200 <= response.status_code < 300):
        raise RuntimeError(
            f"Marketo bulk file download failed "
            f"(entity={entity}, export_id={export_id}): "
            f"HTTP {response.status_code}: {response.text[:500]}"
        )
    return response.content


def wait_for_export(
    session: MarketoSession,
    entity: str,
    export_id: str,
    *,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Poll ``get_export_status`` until the job reaches a terminal state.

    Returns the final status descriptor. Raises ``TimeoutError`` if the
    job is still not terminal after ``timeout_seconds`` of wall-clock time,
    leaving the job in place (caller can ``cancel_export`` if desired).
    Raises ``RuntimeError`` if the job finishes in ``Failed`` or ``Cancelled``.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        status_row = get_export_status(session, entity, export_id)
        status = status_row.get("status")
        logger.debug(f"Marketo bulk export {entity}/{export_id} status: {status}")
        if status in TERMINAL_STATUSES:
            if status != "Completed":
                errors = status_row.get("errorMsg") or status_row.get("errors")
                raise RuntimeError(
                    f"Marketo bulk export {entity}/{export_id} finished in "
                    f"status={status}: {errors}"
                )
            return status_row
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Marketo bulk export {entity}/{export_id} did not reach a "
                f"terminal state within {timeout_seconds}s "
                f"(last status: {status})"
            )
        time.sleep(poll_interval_seconds)


def run_export(
    session: MarketoSession,
    entity: str,
    *,
    filter: dict[str, Any],
    fields: Optional[Iterable[str]] = None,
    format: str = "CSV",
    column_header_names: Optional[dict[str, str]] = None,
    poll_interval_seconds: int = DEFAULT_POLL_INTERVAL_SECONDS,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], bytes]:
    """One-shot: create + enqueue + wait + download.

    Convenience for the common case of "give me this export". Returns the
    final status descriptor (so callers can read ``fileSize``,
    ``numberOfRecords``, etc.) and the raw file bytes. For very large jobs
    (>100MB) prefer the explicit primitives so you can stream the download
    or hand off the file handle without loading into memory.
    """
    created = create_export(
        session,
        entity,
        filter=filter,
        fields=fields,
        format=format,
        column_header_names=column_header_names,
    )
    export_id = created["exportId"]
    enqueue_export(session, entity, export_id)
    final_status = wait_for_export(
        session,
        entity,
        export_id,
        poll_interval_seconds=poll_interval_seconds,
        timeout_seconds=timeout_seconds,
    )
    file_bytes = download_export_file(session, entity, export_id)
    return final_status, file_bytes


# --- activities REST API (synchronous) -----------------------------------


def list_activity_types(
    session: MarketoSession,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Return the full list of activity-type definitions for this instance.

    Wraps ``GET /rest/v1/activities/types.json``. 1 API call. Useful for
    mapping the integer ``activityTypeId`` on activity records back to a
    human-readable name (``"Visit Webpage"``, ``"Click Email"``, etc.).
    """
    url = _rest_url(session, "activities/types.json")
    data = _get_json(session, url, timeout=request_timeout_seconds)
    _raise_if_error(data, op="list_activity_types")
    return list(data.get("result", []) or [])


def get_paging_token(
    session: MarketoSession,
    since_datetime: str,
    *,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> str:
    """Return a ``nextPageToken`` seeded by a starting ``sinceDatetime``.

    Wraps ``GET /rest/v1/activities/pagingtoken.json?sinceDatetime=...``.
    The token is opaque and represents a stream position; it is reusable as
    the *initial* token for any combination of activity-type / lead filters
    on the activities or lead-changes endpoints.

    Args:
        session: Authenticated Marketo session.
        since_datetime: ISO-8601 datetime string (Marketo accepts both
            ``2026-05-01T00:00:00Z`` and ``2026-05-01T00:00:00-0700``).
    """
    url = _rest_url(session, "activities/pagingtoken.json")
    data = _get_json(
        session,
        url,
        params={"sinceDatetime": since_datetime},
        timeout=request_timeout_seconds,
    )
    _raise_if_error(data, op="get_paging_token")
    token = data.get("nextPageToken")
    if not token:
        raise RuntimeError(
            f"Marketo paging-token response missing nextPageToken: {data}"
        )
    return token


def get_activities(
    session: MarketoSession,
    *,
    since_datetime: str,
    activity_type_ids: Iterable[int],
    lead_ids: Optional[Iterable[int]] = None,
    asset_ids: Optional[Iterable[int]] = None,
    list_id: Optional[int] = None,
    max_records: Optional[int] = None,
    max_api_calls: Optional[int] = None,
    stop_predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> GetActivitiesResult:
    """Fetch activity records via the synchronous Activities REST endpoint.

    Wraps ``GET /rest/v1/activities.json`` with server-side filtering, which
    is the right tool when you need activity history for a small set of
    leads (≤30) — the Bulk Extract API is overkill for that scale and the
    an ODBC ``Activities`` table does **not** push ``LeadId`` down,
    making it impractical at instance scale.

    Auto-batches across Marketo's per-call caps:

    * ``activity_type_ids`` is sliced into batches of up to
      :data:`MAX_ACTIVITY_TYPE_IDS_PER_CALL` (10).
    * ``lead_ids`` is sliced into batches of up to
      :data:`MAX_LEAD_IDS_PER_CALL` (30). Omit to fetch activities for
      every lead in the date range (rarely what you want).

    For each (type_batch, lead_batch) pair, pages through ``nextPageToken``
    until ``moreResult`` is false. Reuses one initial paging token across
    all batches.

    The paging cursor advances through the underlying activity stream
    *before* server-side filters apply, so a single call may issue many
    pages and return very few rows. ``max_api_calls`` is the recommended
    safety belt — ``max_records`` alone does not bound REST quota
    consumption when the filter is selective.

    Args:
        session: Authenticated Marketo session.
        since_datetime: ISO-8601 starting point.
        activity_type_ids: Numeric activity type IDs to include. Resolve via
            :func:`list_activity_types`.
        lead_ids: Optional. Lead IDs to scope to (server-side filter).
        asset_ids: Optional. Asset (primary-attribute-value) IDs to scope to.
        list_id: Optional. Static list ID to scope to.
        max_records: Optional. Stop and truncate once this many records
            have been kept. ``None`` (default) fetches the full window.
        max_api_calls: Optional. Stop once this many REST calls have been
            issued (including the seed paging-token call). Useful as a
            defensive cap that bounds quota consumption regardless of how
            sparse the cursor turns out to be.
        stop_predicate: Optional. Callable invoked on each record *before*
            it is added to the result. If it returns ``True``, pagination
            halts immediately and the triggering record is **not**
            included. Typical use: ``lambda r: r["activityDate"] < cutoff``.
        request_timeout_seconds: Per-call HTTP timeout.

    Returns:
        A :class:`GetActivitiesResult` carrying the records plus cursor
        metadata (``api_calls_made``, ``last_record_date``,
        ``stopped_reason``). Each record dict has the keys ``id``,
        ``leadId``, ``activityDate``, ``activityTypeId``,
        ``primaryAttributeValue``, ``primaryAttributeValueId``, and an
        ``attributes`` list of ``{name, value}`` entries (the type-specific
        payload — webpage URL, email name, score field, etc.).
    """
    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be positive if provided")
    if max_api_calls is not None and max_api_calls <= 0:
        raise ValueError("max_api_calls must be positive if provided")

    type_list = list(activity_type_ids)
    if not type_list:
        raise ValueError("activity_type_ids must be non-empty")
    type_batches = _chunks(type_list, MAX_ACTIVITY_TYPE_IDS_PER_CALL)
    lead_batches = _lead_batches_or_none(lead_ids)

    api_calls = 0

    initial_token = get_paging_token(
        session, since_datetime, request_timeout_seconds=request_timeout_seconds
    )
    api_calls += 1

    records: list[dict[str, Any]] = []
    last_date: Optional[str] = None
    stopped_reason = STOP_REASON_CURSOR_EXHAUSTED

    if max_api_calls is not None and api_calls >= max_api_calls:
        return GetActivitiesResult(
            records=records,
            api_calls_made=api_calls,
            last_record_date=last_date,
            stopped_reason=STOP_REASON_MAX_API_CALLS,
        )

    url = _rest_url(session, "activities.json")
    done = False
    for type_batch in type_batches:
        if done:
            break
        base_params: dict[str, str] = {
            "activityTypeIds": ",".join(str(i) for i in type_batch),
        }
        if asset_ids is not None:
            base_params["assetIds"] = ",".join(str(i) for i in asset_ids)
        if list_id is not None:
            base_params["listId"] = str(list_id)
        for lead_batch in lead_batches:
            if done:
                break
            params = dict(base_params)
            if lead_batch is not None:
                params["leadIds"] = ",".join(str(i) for i in lead_batch)
            segment = _paged_activities(
                session,
                url,
                params,
                initial_token=initial_token,
                op="get_activities",
                timeout=request_timeout_seconds,
                max_records=(
                    max_records - len(records) if max_records is not None else None
                ),
                max_api_calls=(
                    max_api_calls - api_calls if max_api_calls is not None else None
                ),
                stop_predicate=stop_predicate,
            )
            records.extend(segment.records)
            api_calls += segment.api_calls_made
            if segment.last_record_date is not None and (
                last_date is None or segment.last_record_date > last_date
            ):
                last_date = segment.last_record_date
            if segment.stopped_reason != STOP_REASON_CURSOR_EXHAUSTED:
                stopped_reason = segment.stopped_reason
                done = True

    return GetActivitiesResult(
        records=records,
        api_calls_made=api_calls,
        last_record_date=last_date,
        stopped_reason=stopped_reason,
    )


def get_lead_changes(
    session: MarketoSession,
    *,
    since_datetime: str,
    fields: Iterable[str],
    lead_ids: Optional[Iterable[int]] = None,
    list_id: Optional[int] = None,
    request_timeout_seconds: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Fetch lead-attribute change history via ``GET /rest/v1/activities/leadchanges.json``.

    Server-side equivalent of an ``Activities_ChangeDataValue``
    table. Unlike :func:`get_activities`, this endpoint requires a
    ``fields`` list (lead-attribute API names whose changes you want to
    see — e.g. ``["leadScore", "leadStatus", "email"]``).

    Auto-batches ``lead_ids`` (≤30 per call) and pages through
    ``nextPageToken`` until ``moreResult`` is false. Reuses one paging
    token across all lead batches.

    Args:
        session: Authenticated Marketo session.
        since_datetime: ISO-8601 starting point.
        fields: Lead-attribute API names to track changes for.
        lead_ids: Optional server-side lead filter.
        list_id: Optional list-membership filter.
        request_timeout_seconds: Per-call HTTP timeout.

    Returns:
        Flattened list of change records, each carrying ``activityDate``,
        ``leadId``, ``fields`` (list of ``{name, newValue, oldValue}``),
        and ``attributes`` for the modifying source.
    """
    fields_list = list(fields)
    if not fields_list:
        raise ValueError("fields must be non-empty")

    initial_token = get_paging_token(
        session, since_datetime, request_timeout_seconds=request_timeout_seconds
    )

    base_params: dict[str, str] = {"fields": ",".join(fields_list)}
    if list_id is not None:
        base_params["listId"] = str(list_id)

    lead_batches = _lead_batches_or_none(lead_ids)

    url = _rest_url(session, "activities/leadchanges.json")
    records: list[dict[str, Any]] = []
    for lead_batch in lead_batches:
        params = dict(base_params)
        if lead_batch is not None:
            params["leadIds"] = ",".join(str(i) for i in lead_batch)
        segment = _paged_activities(
            session,
            url,
            params,
            initial_token=initial_token,
            op="get_lead_changes",
            timeout=request_timeout_seconds,
        )
        records.extend(segment.records)
    return records


def find_leads_by_filter(
    session: MarketoSession,
    filter_type: str,
    filter_values: list[str],
    fields: Optional[list[str]] = None,
    *,
    timeout: int = 30,
) -> list[dict[str, Any]]:
    """Fetch lead records matching one of the given filter values.

    Wraps ``GET /rest/v1/leads.json?filterType=...&filterValues=...&fields=...``.
    Batches ``filter_values`` into requests of up to
    :data:`MAX_FILTER_VALUES_PER_CALL` (300) and follows ``nextPageToken``
    within each batch.

    Args:
        session: Authenticated Marketo session.
        filter_type: Marketo filter key, e.g. ``"id"``, ``"email"``,
            ``"sfdcLeadId"``, ``"sfdcAccountId"``, ``"sfdcContactId"``,
            ``"sfdcOpportunityId"``, ``"cookies"``, ``"leadPartitionId"``.
        filter_values: Values to match for ``filter_type``. Auto-batched.
        fields: Marketo lead-field API names to include in the response.
            Omit to use Marketo's default set.

    Returns:
        Flat list of lead dicts. Unmatched ``filter_values`` are simply
        absent from the result — diff input vs returned ``filter_type``
        values to find misses. A single ``filter_value`` may map to
        multiple leads (duplicates); each appears as its own row.
    """
    if not filter_values:
        return []
    url = _rest_url(session, "leads.json")
    all_results: list[dict[str, Any]] = []
    for batch in _chunks([str(v) for v in filter_values], MAX_FILTER_VALUES_PER_CALL):
        params: dict[str, str] = {
            "filterType": filter_type,
            "filterValues": ",".join(batch),
        }
        if fields:
            params["fields"] = ",".join(fields)
        next_token: Optional[str] = None
        while True:
            page_params = dict(params)
            if next_token:
                page_params["nextPageToken"] = next_token
            data = _get_json(session, url, params=page_params, timeout=timeout)
            _raise_if_error(data, op=f"find_leads_by_filter({filter_type})")
            all_results.extend(data.get("result", []) or [])
            if not data.get("moreResult"):
                break
            next_token = data.get("nextPageToken")
            if not next_token:
                break
    return all_results


# --- helpers --------------------------------------------------------------


def parse_csv_bytes(file_bytes: bytes, encoding: str = "utf-8") -> list[dict[str, str]]:
    """Parse a bulk-export CSV download into a list of records.

    Marketo files are header-rowed CSVs with all values as strings. For large
    files (>10MB) callers may prefer to stream the bytes into pandas or
    polars directly rather than materialize a list of dicts.
    """
    text = file_bytes.decode(encoding)
    reader = csv.DictReader(io.StringIO(text))
    return [dict(row) for row in reader]


# --- internals ------------------------------------------------------------


def _validate_entity(entity: str) -> None:
    if entity not in VALID_BULK_ENTITIES:
        raise ValueError(
            f"Unsupported Marketo bulk entity {entity!r}. "
            f"Must be one of {VALID_BULK_ENTITIES}."
        )


def _normalize_base_url(base_url: str) -> str:
    # Some callers store the URL with a trailing ``/rest`` (matches the
    # ODBC-connector convention); strip it so the bulk and identity paths
    # compose cleanly. Also drop any trailing slash.
    base = base_url.rstrip("/")
    if base.endswith("/rest"):
        base = base[: -len("/rest")]
    return base


def _bulk_url(session: MarketoSession, entity: str, suffix: str) -> str:
    return f"{session.base_url}/bulk/v1/{entity}/{suffix}"


def _rest_url(session: MarketoSession, suffix: str) -> str:
    return f"{session.base_url}/rest/v1/{suffix}"


def _chunks(items: list[Any], size: int) -> list[list[Any]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    batches = []
    for start in range(0, len(items), size):
        batches.append(items[start : start + size])  # noqa: E203
    return batches


def _lead_batches_or_none(
    lead_ids: Optional[Iterable[int]],
) -> list[Optional[list[int]]]:
    # When ``lead_ids`` is omitted, callers want a single batch with no
    # ``leadIds`` filter — represented as a single ``None`` so the caller
    # loop runs exactly once and skips emitting the ``leadIds`` param.
    if lead_ids is None:
        return [None]
    materialized = list(lead_ids)
    if not materialized:
        raise ValueError(
            "lead_ids was provided but empty; omit the argument to fetch "
            "for every lead, or pass a non-empty iterable"
        )
    return list(_chunks(materialized, MAX_LEAD_IDS_PER_CALL))


def _paged_activities(
    session: MarketoSession,
    url: str,
    params: dict[str, str],
    *,
    initial_token: str,
    op: str,
    timeout: int,
    max_records: Optional[int] = None,
    max_api_calls: Optional[int] = None,
    stop_predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
) -> GetActivitiesResult:
    # Paginates GET {url}?nextPageToken=...&<params> applying every caller cap.
    # `initial_token` is the seed from /pagingtoken.json — Marketo returns a
    # fresh nextPageToken on each page that advances the cursor.
    #
    # api_calls_made on the returned segment counts only the page calls issued
    # here; the caller adds the seed paging-token call separately.
    rows: list[dict[str, Any]] = []
    next_token: Optional[str] = initial_token
    api_calls = 0
    last_date: Optional[str] = None
    stopped_reason = STOP_REASON_CURSOR_EXHAUSTED

    while next_token:
        if max_api_calls is not None and api_calls >= max_api_calls:
            stopped_reason = STOP_REASON_MAX_API_CALLS
            break
        page_params = dict(params)
        page_params["nextPageToken"] = next_token
        data = _get_json(session, url, params=page_params, timeout=timeout)
        api_calls += 1
        _raise_if_error(data, op=op)
        page_rows = data.get("result", []) or []
        logger.info(
            "%s page %d: %d records on page, %d kept so far, "
            "%d page calls so far, latest activityDate=%s, moreResult=%s",
            op,
            api_calls,
            len(page_rows),
            len(rows),
            api_calls,
            last_date,
            data.get("moreResult"),
        )

        early_stop = False
        for row in page_rows:
            if max_records is not None and len(rows) >= max_records:
                stopped_reason = STOP_REASON_MAX_RECORDS
                early_stop = True
                break
            if stop_predicate is not None and stop_predicate(row):
                stopped_reason = STOP_REASON_STOP_PREDICATE
                early_stop = True
                break
            rows.append(row)
            row_date = row.get("activityDate")
            if row_date and (last_date is None or row_date > last_date):
                last_date = row_date
        if early_stop:
            break
        if max_records is not None and len(rows) >= max_records:
            stopped_reason = STOP_REASON_MAX_RECORDS
            break
        if not data.get("moreResult"):
            break
        next_page = data.get("nextPageToken")
        if not next_page or next_page == next_token:
            # Marketo signaled more results but didn't rotate the cursor. Raise
            # rather than return what we have, so callers don't treat a partial
            # pull as complete (silent truncation would look indistinguishable
            # from cursor_exhausted).
            stall_kind = "missing" if not next_page else "unchanged"
            raise RuntimeError(
                f"Marketo {op} pagination stalled: moreResult=true but "
                f"nextPageToken {stall_kind} after {api_calls} page calls "
                f"({len(rows)} records collected so far)"
            )
        next_token = next_page

    return GetActivitiesResult(
        records=rows,
        api_calls_made=api_calls,
        last_record_date=last_date,
        stopped_reason=stopped_reason,
    )


def _auth_headers(session: MarketoSession) -> dict[str, str]:
    return {"Authorization": f"Bearer {session.access_token}"}


def _post_json(
    session: MarketoSession,
    url: str,
    body: Optional[dict[str, Any]],
    *,
    timeout: int,
) -> dict[str, Any]:
    headers = _auth_headers(session)
    if body is not None:
        headers["Content-Type"] = "application/json"
        response = requests.post(url, headers=headers, json=body, timeout=timeout)
    else:
        response = requests.post(url, headers=headers, timeout=timeout)
    return _decode_json(response, url)


def _get_json(
    session: MarketoSession,
    url: str,
    *,
    params: Optional[dict[str, str]] = None,
    timeout: int,
) -> dict[str, Any]:
    response = requests.get(
        url, headers=_auth_headers(session), params=params, timeout=timeout
    )
    return _decode_json(response, url)


def _decode_json(response: requests.Response, url: str) -> dict[str, Any]:
    if not (200 <= response.status_code < 300):
        raise RuntimeError(
            f"Marketo API call failed: HTTP {response.status_code} "
            f"for {url}: {response.text[:500]}"
        )
    try:
        return response.json()
    except ValueError as e:
        raise RuntimeError(
            f"Marketo API returned non-JSON response for {url}: {e} "
            f"(body: {response.text[:200]!r})"
        )


def _raise_if_error(data: dict[str, Any], *, op: str) -> None:
    # Marketo returns HTTP 200 with success=False on logical errors; surface
    # those so callers don't accidentally treat them as empty results.
    if not data.get("success", False):
        errors = data.get("errors") or [{"message": "no errors[] returned"}]
        raise RuntimeError(f"Marketo {op} failed: {errors}")


def _first_result(data: dict[str, Any], *, op: str) -> dict[str, Any]:
    _raise_if_error(data, op=op)
    result = data.get("result") or []
    if not result:
        raise RuntimeError(f"Marketo {op} returned success=true but empty result[]")
    return result[0]
