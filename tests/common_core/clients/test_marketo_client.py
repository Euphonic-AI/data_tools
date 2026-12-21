"""Unit tests for the functional Marketo bulk-extract client.

These tests fully mock ``requests`` and ``get_oauth_token`` so they can run
with no network and no Marketo credentials. Integration tests against the
dev instance live in ``test_marketo_client_integration.py`` and auto-skip
when the ``MARKETO_*`` env vars are absent.
"""

# standard library
from unittest.mock import MagicMock, patch

# third party
import pytest

# local
from common_core.clients import marketo_client
from common_core.utils.oauth_utils import OAuthConfig


BASE_URL = "https://abc-def-ghi.mktorest.com"


@pytest.fixture
def oauth_config() -> OAuthConfig:
    kwargs: dict = {
        "grant_type": "client_credentials",
        "client_id": "ck",
        "client_secret": "cs",
        "token_url": f"{BASE_URL}/identity/oauth/token",
    }
    return OAuthConfig(**kwargs)


@pytest.fixture
def fake_token() -> dict:
    return {
        "access_token": "ACCESS",
        "token_type": "Bearer",
        "expires_in": 3600,
    }


@pytest.fixture
def session() -> marketo_client.MarketoSession:
    return marketo_client.MarketoSession(access_token="ACCESS", base_url=BASE_URL)


@pytest.fixture
def patched_token(fake_token):
    with patch.object(
        marketo_client, "get_oauth_token", return_value=fake_token
    ) as mock_get_token:
        yield mock_get_token


def _mock_response(json_body=None, *, status_code=200, content=b""):
    resp = MagicMock(name="Response")
    resp.status_code = status_code
    resp.text = "" if json_body is None else str(json_body)
    resp.content = content
    if json_body is not None:
        resp.json.return_value = json_body
    else:
        resp.json.side_effect = ValueError("no json")
    return resp


# --- build_marketo_oauth_config ------------------------------------------


def test_build_oauth_config_derives_token_url():
    cfg = marketo_client.build_marketo_oauth_config(
        client_id="CK", client_secret="CS", base_url=BASE_URL
    )
    assert cfg.token_url == f"{BASE_URL}/identity/oauth/token"
    assert cfg.client_id == "CK"
    assert cfg.client_secret == "CS"
    assert cfg.grant_type == "client_credentials"


def test_build_oauth_config_strips_trailing_rest_and_slash():
    """The ODBC-connector convention stores URLs with a trailing ``/rest``; both
    that suffix and any trailing slash should be normalized away so the
    identity-endpoint path composes cleanly.
    """
    cfg = marketo_client.build_marketo_oauth_config(
        client_id="CK", client_secret="CS", base_url=f"{BASE_URL}/rest"
    )
    assert cfg.token_url == f"{BASE_URL}/identity/oauth/token"

    cfg = marketo_client.build_marketo_oauth_config(
        client_id="CK", client_secret="CS", base_url=f"{BASE_URL}/"
    )
    assert cfg.token_url == f"{BASE_URL}/identity/oauth/token"


# --- make_session --------------------------------------------------------


def test_make_session_wires_access_token_and_base_url(oauth_config, patched_token):
    sess = marketo_client.make_session(oauth_config, BASE_URL)
    assert sess.access_token == "ACCESS"
    assert sess.base_url == BASE_URL
    patched_token.assert_called_once_with(oauth_config)


def test_make_session_normalizes_base_url(oauth_config, patched_token):
    sess = marketo_client.make_session(oauth_config, f"{BASE_URL}/rest/")
    assert sess.base_url == BASE_URL


def test_make_session_raises_on_missing_access_token(oauth_config):
    with patch.object(
        marketo_client, "get_oauth_token", return_value={"token_type": "Bearer"}
    ):
        with pytest.raises(ValueError, match="access_token"):
            marketo_client.make_session(oauth_config, BASE_URL)


# --- create_export -------------------------------------------------------


def test_create_export_posts_json_and_returns_result(session):
    response = _mock_response(
        {
            "success": True,
            "result": [
                {"exportId": "e1", "status": "Created", "createdAt": "2026-05-15"}
            ],
        }
    )
    with patch.object(
        marketo_client.requests, "post", return_value=response
    ) as mock_post:
        result = marketo_client.create_export(
            session,
            "activities",
            filter={
                "activityTypeIds": [1],
                "createdAt": {
                    "startAt": "2026-05-01T00:00:00Z",
                    "endAt": "2026-05-15T00:00:00Z",
                },
            },
            fields=None,
        )
    assert result["exportId"] == "e1"

    call = mock_post.call_args
    assert call.args[0] == f"{BASE_URL}/bulk/v1/activities/export/create.json"
    assert call.kwargs["headers"]["Authorization"] == "Bearer ACCESS"
    assert call.kwargs["headers"]["Content-Type"] == "application/json"
    body = call.kwargs["json"]
    assert body["filter"]["activityTypeIds"] == [1]
    assert body["format"] == "CSV"
    # fields=None should be omitted from the body
    assert "fields" not in body


def test_create_export_includes_fields_when_provided(session):
    response = _mock_response(
        {"success": True, "result": [{"exportId": "e1", "status": "Created"}]}
    )
    with patch.object(
        marketo_client.requests, "post", return_value=response
    ) as mock_post:
        marketo_client.create_export(
            session,
            "leads",
            filter={"updatedAt": {"startAt": "x", "endAt": "y"}},
            fields=["email", "firstName"],
            column_header_names={"email": "Email Address"},
        )
    body = mock_post.call_args.kwargs["json"]
    assert body["fields"] == ["email", "firstName"]
    assert body["columnHeaderNames"] == {"email": "Email Address"}


def test_create_export_raises_on_logical_error(session):
    """HTTP 200 with success=False must raise — Marketo's failure mode."""
    response = _mock_response(
        {
            "success": False,
            "errors": [{"code": "1003", "message": "Invalid filter type"}],
        }
    )
    with patch.object(marketo_client.requests, "post", return_value=response):
        with pytest.raises(RuntimeError, match="create_export"):
            marketo_client.create_export(session, "activities", filter={})


def test_create_export_validates_entity(session):
    with pytest.raises(ValueError, match="Unsupported Marketo bulk entity"):
        marketo_client.create_export(session, "campaigns", filter={})


def test_create_export_raises_on_http_error(session):
    response = _mock_response(status_code=500, json_body=None)
    response.text = "internal error"
    with patch.object(marketo_client.requests, "post", return_value=response):
        with pytest.raises(RuntimeError, match="HTTP 500"):
            marketo_client.create_export(session, "activities", filter={})


# --- enqueue / status / cancel -------------------------------------------


def test_enqueue_export_posts_to_enqueue_url(session):
    response = _mock_response(
        {"success": True, "result": [{"exportId": "e1", "status": "Queued"}]}
    )
    with patch.object(
        marketo_client.requests, "post", return_value=response
    ) as mock_post:
        out = marketo_client.enqueue_export(session, "activities", "e1")
    assert out["status"] == "Queued"
    assert mock_post.call_args.args[0] == (
        f"{BASE_URL}/bulk/v1/activities/export/e1/enqueue.json"
    )
    # No JSON body on enqueue
    assert "json" not in mock_post.call_args.kwargs


def test_get_export_status_gets_status_url(session):
    response = _mock_response(
        {
            "success": True,
            "result": [{"exportId": "e1", "status": "Completed", "fileSize": 12345}],
        }
    )
    with patch.object(
        marketo_client.requests, "get", return_value=response
    ) as mock_get:
        out = marketo_client.get_export_status(session, "activities", "e1")
    assert out["status"] == "Completed"
    assert out["fileSize"] == 12345
    assert mock_get.call_args.args[0] == (
        f"{BASE_URL}/bulk/v1/activities/export/e1/status.json"
    )


def test_cancel_export(session):
    response = _mock_response(
        {"success": True, "result": [{"exportId": "e1", "status": "Cancelled"}]}
    )
    with patch.object(
        marketo_client.requests, "post", return_value=response
    ) as mock_post:
        out = marketo_client.cancel_export(session, "activities", "e1")
    assert out["status"] == "Cancelled"
    assert mock_post.call_args.args[0] == (
        f"{BASE_URL}/bulk/v1/activities/export/e1/cancel.json"
    )


# --- list_exports --------------------------------------------------------


def test_list_exports_paginates(session):
    page1 = _mock_response(
        {
            "success": True,
            "result": [{"exportId": "e1"}, {"exportId": "e2"}],
            "nextPageToken": "TOK1",
        }
    )
    page2 = _mock_response({"success": True, "result": [{"exportId": "e3"}]})
    with patch.object(
        marketo_client.requests, "get", side_effect=[page1, page2]
    ) as mock_get:
        out = marketo_client.list_exports(session, "activities")
    assert [j["exportId"] for j in out] == ["e1", "e2", "e3"]
    # Second call must carry the nextPageToken
    assert mock_get.call_args_list[1].kwargs["params"]["nextPageToken"] == "TOK1"


def test_list_exports_passes_status_filter(session):
    response = _mock_response({"success": True, "result": []})
    with patch.object(
        marketo_client.requests, "get", return_value=response
    ) as mock_get:
        marketo_client.list_exports(
            session, "activities", status=["Completed", "Failed"]
        )
    assert mock_get.call_args.kwargs["params"]["status"] == "Completed,Failed"


def test_list_exports_raises_on_logical_error(session):
    response = _mock_response({"success": False, "errors": [{"code": "601"}]})
    with patch.object(marketo_client.requests, "get", return_value=response):
        with pytest.raises(RuntimeError, match="list_exports"):
            marketo_client.list_exports(session, "activities")


# --- download_export_file -----------------------------------------------


def test_download_export_file_returns_raw_bytes(session):
    response = _mock_response(content=b"id,name\n1,A\n2,B\n")
    with patch.object(
        marketo_client.requests, "get", return_value=response
    ) as mock_get:
        body = marketo_client.download_export_file(session, "activities", "e1")
    assert body == b"id,name\n1,A\n2,B\n"
    assert mock_get.call_args.args[0] == (
        f"{BASE_URL}/bulk/v1/activities/export/e1/file.json"
    )
    # File download must NOT attempt response.json() — it's a CSV byte stream.
    response.json.assert_not_called()


def test_download_export_file_raises_on_http_error(session):
    response = _mock_response(status_code=404, content=b"not found")
    response.text = "not found"
    with patch.object(marketo_client.requests, "get", return_value=response):
        with pytest.raises(RuntimeError, match="HTTP 404"):
            marketo_client.download_export_file(session, "activities", "e1")


# --- wait_for_export -----------------------------------------------------


def test_wait_for_export_polls_until_terminal(session, monkeypatch):
    statuses = iter(
        [
            {"success": True, "result": [{"exportId": "e1", "status": "Queued"}]},
            {"success": True, "result": [{"exportId": "e1", "status": "Processing"}]},
            {
                "success": True,
                "result": [{"exportId": "e1", "status": "Completed", "fileSize": 999}],
            },
        ]
    )

    def fake_get(url, **kwargs):
        return _mock_response(next(statuses))

    sleeps: list[float] = []
    monkeypatch.setattr(marketo_client.time, "sleep", lambda s: sleeps.append(s))
    with patch.object(marketo_client.requests, "get", side_effect=fake_get):
        final = marketo_client.wait_for_export(
            session, "activities", "e1", poll_interval_seconds=2
        )
    assert final["status"] == "Completed"
    # Two non-terminal polls → two sleeps before the terminal poll.
    assert sleeps == [2, 2]


def test_wait_for_export_raises_when_job_fails(session, monkeypatch):
    response = _mock_response(
        {
            "success": True,
            "result": [{"exportId": "e1", "status": "Failed", "errorMsg": "boom"}],
        }
    )
    monkeypatch.setattr(marketo_client.time, "sleep", lambda s: None)
    with patch.object(marketo_client.requests, "get", return_value=response):
        with pytest.raises(RuntimeError, match="status=Failed"):
            marketo_client.wait_for_export(session, "activities", "e1")


def test_wait_for_export_times_out(session, monkeypatch):
    response = _mock_response(
        {"success": True, "result": [{"exportId": "e1", "status": "Processing"}]}
    )
    # Advance monotonic clock so the second iteration is past the deadline.
    times = iter([0.0, 100.0, 200.0])
    monkeypatch.setattr(marketo_client.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(marketo_client.time, "sleep", lambda s: None)
    with patch.object(marketo_client.requests, "get", return_value=response):
        with pytest.raises(TimeoutError, match="did not reach a terminal state"):
            marketo_client.wait_for_export(
                session, "activities", "e1", timeout_seconds=10
            )


# --- run_export ----------------------------------------------------------


def test_run_export_composes_full_lifecycle(session, monkeypatch):
    monkeypatch.setattr(marketo_client.time, "sleep", lambda s: None)

    post_responses = iter(
        [
            # create
            _mock_response(
                {"success": True, "result": [{"exportId": "e1", "status": "Created"}]}
            ),
            # enqueue
            _mock_response(
                {"success": True, "result": [{"exportId": "e1", "status": "Queued"}]}
            ),
        ]
    )
    get_responses = iter(
        [
            # first poll
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {"exportId": "e1", "status": "Completed", "fileSize": 7}
                    ],
                }
            ),
            # file download
            _mock_response(content=b"a,b,c"),
        ]
    )

    with (
        patch.object(
            marketo_client.requests,
            "post",
            side_effect=lambda *a, **k: next(post_responses),
        ),
        patch.object(
            marketo_client.requests,
            "get",
            side_effect=lambda *a, **k: next(get_responses),
        ),
    ):
        status, body = marketo_client.run_export(
            session,
            "activities",
            filter={"activityTypeIds": [1]},
        )

    assert status["status"] == "Completed"
    assert status["fileSize"] == 7
    assert body == b"a,b,c"


# --- parse_csv_bytes -----------------------------------------------------


def test_parse_csv_bytes_returns_dict_rows():
    rows = marketo_client.parse_csv_bytes(b"id,name\n1,Alice\n2,Bob\n")
    assert rows == [{"id": "1", "name": "Alice"}, {"id": "2", "name": "Bob"}]


def test_parse_csv_bytes_empty_file_returns_empty_list():
    assert marketo_client.parse_csv_bytes(b"id,name\n") == []


# --- activities REST API ------------------------------------------------


def test_list_activity_types_returns_full_list(session):
    response = _mock_response(
        {
            "success": True,
            "result": [
                {"id": 1, "name": "Visit Webpage"},
                {"id": 6, "name": "Send Email"},
            ],
        }
    )
    with patch.object(
        marketo_client.requests, "get", return_value=response
    ) as mock_get:
        out = marketo_client.list_activity_types(session)
    assert out == [
        {"id": 1, "name": "Visit Webpage"},
        {"id": 6, "name": "Send Email"},
    ]
    assert mock_get.call_args.args[0] == f"{BASE_URL}/rest/v1/activities/types.json"


def test_get_paging_token_returns_token(session):
    response = _mock_response({"success": True, "nextPageToken": "ABC123"})
    with patch.object(
        marketo_client.requests, "get", return_value=response
    ) as mock_get:
        token = marketo_client.get_paging_token(session, "2026-05-01T00:00:00Z")
    assert token == "ABC123"
    call = mock_get.call_args
    assert call.args[0] == f"{BASE_URL}/rest/v1/activities/pagingtoken.json"
    assert call.kwargs["params"]["sinceDatetime"] == "2026-05-01T00:00:00Z"


def test_get_paging_token_raises_when_missing(session):
    response = _mock_response({"success": True})
    with patch.object(marketo_client.requests, "get", return_value=response):
        with pytest.raises(RuntimeError, match="nextPageToken"):
            marketo_client.get_paging_token(session, "2026-05-01T00:00:00Z")


def test_get_activities_passes_leadids_and_types_server_side(session):
    """Server-side filters land in the request params, not client-side."""
    responses = iter(
        [
            # paging token
            _mock_response({"success": True, "nextPageToken": "T0"}),
            # single page of results
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {
                            "id": 9000,
                            "leadId": 607012,
                            "activityDate": "2026-04-15T10:00:00Z",
                            "activityTypeId": 1,
                            "primaryAttributeValue": "/home",
                        }
                    ],
                    "moreResult": False,
                    "nextPageToken": "T1",
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2025-11-18T00:00:00Z",
            activity_type_ids=[1, 6, 10],
            lead_ids=[607012],
        )
    assert [r["id"] for r in result.records] == [9000]
    assert result.api_calls_made == 2
    assert result.last_record_date == "2026-04-15T10:00:00Z"
    assert result.stopped_reason == marketo_client.STOP_REASON_CURSOR_EXHAUSTED

    # Second call (activities.json) — verify it carried both filters.
    activities_call = mock_get.call_args_list[1]
    assert activities_call.args[0] == f"{BASE_URL}/rest/v1/activities.json"
    params = activities_call.kwargs["params"]
    assert params["activityTypeIds"] == "1,6,10"
    assert params["leadIds"] == "607012"
    assert params["nextPageToken"] == "T0"


def test_get_activities_batches_types_into_groups_of_ten(session):
    """13 activity-type IDs → 2 batches (10 + 3)."""
    type_ids = list(range(1, 14))

    # 1 paging-token + 2 activities pages (one per batch).
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "TOK"}),
            _mock_response(
                {"success": True, "result": [{"id": "a"}], "moreResult": False}
            ),
            _mock_response(
                {"success": True, "result": [{"id": "b"}], "moreResult": False}
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2025-11-18T00:00:00Z",
            activity_type_ids=type_ids,
            lead_ids=[607012],
        )
    assert [r["id"] for r in result.records] == ["a", "b"]
    # 1 paging-token + 2 batch pages.
    assert result.api_calls_made == 3
    # First activities call: types 1..10. Second: 11..13.
    batch1_types = mock_get.call_args_list[1].kwargs["params"]["activityTypeIds"]
    batch2_types = mock_get.call_args_list[2].kwargs["params"]["activityTypeIds"]
    assert batch1_types == "1,2,3,4,5,6,7,8,9,10"
    assert batch2_types == "11,12,13"


def test_get_activities_paginates_within_a_batch(session):
    """Single type batch, two pages — second call must carry the rotated token."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": 1}],
                    "moreResult": True,
                    "nextPageToken": "T1",
                }
            ),
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": 2}],
                    "moreResult": False,
                    "nextPageToken": "T2",
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2025-11-18T00:00:00Z",
            activity_type_ids=[1],
            lead_ids=[607012],
        )
    assert [r["id"] for r in result.records] == [1, 2]
    # Page 1 used T0 (the seed); page 2 used T1 (returned by page 1).
    assert mock_get.call_args_list[1].kwargs["params"]["nextPageToken"] == "T0"
    assert mock_get.call_args_list[2].kwargs["params"]["nextPageToken"] == "T1"


def test_get_activities_omits_leadids_when_none(session):
    """No lead_ids → no leadIds in params (server returns all leads in window)."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response({"success": True, "result": [], "moreResult": False}),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        marketo_client.get_activities(
            session,
            since_datetime="2025-11-18T00:00:00Z",
            activity_type_ids=[1],
        )
    activities_params = mock_get.call_args_list[1].kwargs["params"]
    assert "leadIds" not in activities_params


def test_get_activities_caps_at_max_records_mid_page(session):
    """max_records truncates within a page and skips remaining pagination."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": i} for i in range(300)],
                    "moreResult": True,
                    "nextPageToken": "T1",
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
            max_records=50,
        )
    assert len(result.records) == 50
    assert [r["id"] for r in result.records] == list(range(50))
    # Only two HTTP calls: paging token + page 1. No follow-up page even though
    # the response said moreResult=True.
    assert mock_get.call_count == 2
    assert result.api_calls_made == 2
    assert result.stopped_reason == marketo_client.STOP_REASON_MAX_RECORDS


def test_get_activities_caps_across_type_batches(session):
    """max_records halts further type batches once total reaches the cap."""
    type_ids = list(range(1, 14))  # 13 → 2 batches
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": i} for i in range(200)],
                    "moreResult": False,
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=type_ids,
            max_records=150,
        )
    assert len(result.records) == 150
    # Only the first type batch was fetched; second batch never issued.
    assert mock_get.call_count == 2
    assert result.api_calls_made == 2
    assert result.stopped_reason == marketo_client.STOP_REASON_MAX_RECORDS


def test_get_activities_rejects_nonpositive_max_records(session):
    with pytest.raises(ValueError, match="max_records"):
        marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
            max_records=0,
        )


def test_get_activities_caps_at_max_api_calls(session):
    """max_api_calls halts pagination across empty pages, bounding quota use."""
    # 1 paging-token + 4 pages, all empty except moreResult=true.
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [],
                    "moreResult": True,
                    "nextPageToken": "T1",
                }
            ),
            _mock_response(
                {
                    "success": True,
                    "result": [],
                    "moreResult": True,
                    "nextPageToken": "T2",
                }
            ),
            _mock_response(
                {
                    "success": True,
                    "result": [],
                    "moreResult": True,
                    "nextPageToken": "T3",
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
            max_api_calls=3,
        )
    # 3 total calls: 1 paging-token + 2 page calls before the cap kicks in.
    assert mock_get.call_count == 3
    assert result.api_calls_made == 3
    assert result.records == []
    assert result.last_record_date is None
    assert result.stopped_reason == marketo_client.STOP_REASON_MAX_API_CALLS


def test_get_activities_max_api_calls_one_only_seeds_token(session):
    """max_api_calls=1 stops right after the seed paging-token call."""
    # Only the paging-token response should ever be consumed.
    responses = iter([_mock_response({"success": True, "nextPageToken": "T0"})])
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
            max_api_calls=1,
        )
    assert mock_get.call_count == 1
    assert result.api_calls_made == 1
    assert result.records == []
    assert result.stopped_reason == marketo_client.STOP_REASON_MAX_API_CALLS


def test_get_activities_stop_predicate_excludes_triggering_row(session):
    """stop_predicate halts pagination; the triggering row is not kept."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {"id": 1, "activityDate": "2026-05-18T10:00:00Z"},
                        {"id": 2, "activityDate": "2026-05-18T09:00:00Z"},
                        {"id": 3, "activityDate": "2026-05-18T08:00:00Z"},
                        # Predicate stops here — these should not be kept.
                        {"id": 4, "activityDate": "2026-05-17T23:59:00Z"},
                        {"id": 5, "activityDate": "2026-05-17T22:00:00Z"},
                    ],
                    "moreResult": True,
                    "nextPageToken": "T1",
                }
            ),
        ]
    )
    cutoff = "2026-05-18T00:00:00Z"
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-15T00:00:00Z",
            activity_type_ids=[1],
            stop_predicate=lambda r: r["activityDate"] < cutoff,
        )
    # 1 paging-token + 1 page call; second page never fetched.
    assert mock_get.call_count == 2
    assert [r["id"] for r in result.records] == [1, 2, 3]
    assert result.last_record_date == "2026-05-18T10:00:00Z"
    assert result.stopped_reason == marketo_client.STOP_REASON_STOP_PREDICATE


def test_get_activities_result_metadata_on_natural_completion(session):
    """Cursor exhausted: stopped_reason='cursor_exhausted', last_date set."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {"id": 1, "activityDate": "2026-05-18T01:00:00Z"},
                        {"id": 2, "activityDate": "2026-05-18T02:00:00Z"},
                    ],
                    "moreResult": False,
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ):
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
        )
    assert len(result.records) == 2
    assert result.api_calls_made == 2
    assert result.last_record_date == "2026-05-18T02:00:00Z"
    assert result.stopped_reason == marketo_client.STOP_REASON_CURSOR_EXHAUSTED


def test_get_activities_last_record_date_takes_max_across_pages(session):
    """last_record_date is max() across all kept records, not the last one seen."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": 1, "activityDate": "2026-05-18T10:00:00Z"}],
                    "moreResult": True,
                    "nextPageToken": "T1",
                }
            ),
            # Second page has an earlier-dated record — Marketo's order isn't
            # strictly guaranteed across boundaries, so last_record_date must
            # remain the max.
            _mock_response(
                {
                    "success": True,
                    "result": [{"id": 2, "activityDate": "2026-05-18T05:00:00Z"}],
                    "moreResult": False,
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ):
        result = marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
        )
    assert result.last_record_date == "2026-05-18T10:00:00Z"


def test_get_activities_rejects_nonpositive_max_api_calls(session):
    with pytest.raises(ValueError, match="max_api_calls"):
        marketo_client.get_activities(
            session,
            since_datetime="2026-05-18T00:00:00Z",
            activity_type_ids=[1],
            max_api_calls=0,
        )


def test_get_activities_stops_on_logical_error(session):
    """success=False mid-pagination raises rather than silently truncating."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response({"success": False, "errors": [{"code": "601"}]}),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ):
        with pytest.raises(RuntimeError, match="get_activities"):
            marketo_client.get_activities(
                session,
                since_datetime="2025-11-18T00:00:00Z",
                activity_type_ids=[1],
                lead_ids=[607012],
            )


def test_get_lead_changes_passes_fields_and_paginates(session):
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {
                            "id": 1,
                            "leadId": 607012,
                            "fields": [
                                {
                                    "name": "leadScore",
                                    "newValue": "10",
                                    "oldValue": "0",
                                }
                            ],
                        }
                    ],
                    "moreResult": False,
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ) as mock_get:
        rows = marketo_client.get_lead_changes(
            session,
            since_datetime="2025-11-18T00:00:00Z",
            fields=["leadScore", "email"],
            lead_ids=[607012],
        )
    assert len(rows) == 1
    activities_call = mock_get.call_args_list[1]
    assert activities_call.args[0] == f"{BASE_URL}/rest/v1/activities/leadchanges.json"
    params = activities_call.kwargs["params"]
    assert params["fields"] == "leadScore,email"
    assert params["leadIds"] == "607012"


def test_get_activities_rejects_empty_activity_type_ids(session):
    """Empty ``activity_type_ids`` must raise before any HTTP call to avoid
    sending ``activityTypeIds=`` to Marketo (which yields a confusing
    server-side error)."""
    with patch.object(marketo_client.requests, "get") as mock_get:
        with pytest.raises(ValueError, match="activity_type_ids"):
            marketo_client.get_activities(
                session,
                since_datetime="2025-11-18T00:00:00Z",
                activity_type_ids=[],
            )
    mock_get.assert_not_called()


def test_get_activities_rejects_empty_lead_ids(session):
    """Empty explicit ``lead_ids`` must raise — omit the argument to fetch
    for every lead instead."""
    with patch.object(marketo_client.requests, "get") as mock_get:
        with pytest.raises(ValueError, match="lead_ids"):
            marketo_client.get_activities(
                session,
                since_datetime="2025-11-18T00:00:00Z",
                activity_type_ids=[1],
                lead_ids=[],
            )
    mock_get.assert_not_called()


def test_get_lead_changes_rejects_empty_fields(session):
    """Empty ``fields`` must raise before any HTTP call to avoid sending
    ``fields=`` to Marketo."""
    with patch.object(marketo_client.requests, "get") as mock_get:
        with pytest.raises(ValueError, match="fields"):
            marketo_client.get_lead_changes(
                session,
                since_datetime="2025-11-18T00:00:00Z",
                fields=[],
            )
    mock_get.assert_not_called()


def test_find_leads_by_filter_returns_empty_on_empty_input(session):
    """Empty ``filter_values`` short-circuits to ``[]`` without making a
    request that would carry an empty ``filterValues=`` query param."""
    with patch.object(marketo_client.requests, "get") as mock_get:
        result = marketo_client.find_leads_by_filter(
            session, filter_type="id", filter_values=[]
        )
    assert result == []
    mock_get.assert_not_called()


def test_get_activities_raises_on_stalled_cursor(session):
    """Marketo signaling ``moreResult=true`` while not advancing
    ``nextPageToken`` indicates partial-result truncation — surface it
    rather than silently returning what we have."""
    responses = iter(
        [
            _mock_response({"success": True, "nextPageToken": "T0"}),
            _mock_response(
                {
                    "success": True,
                    "result": [
                        {
                            "id": 1,
                            "leadId": 1,
                            "activityDate": "2025-11-18T00:00:00Z",
                        }
                    ],
                    "moreResult": True,
                    "nextPageToken": "T0",
                }
            ),
        ]
    )
    with patch.object(
        marketo_client.requests, "get", side_effect=lambda *a, **k: next(responses)
    ):
        with pytest.raises(RuntimeError, match="pagination stalled"):
            marketo_client.get_activities(
                session,
                since_datetime="2025-11-18T00:00:00Z",
                activity_type_ids=[1],
                lead_ids=[607012],
            )


# --- internal helpers ---------------------------------------------------


def test_chunks_partitions_into_size():
    assert marketo_client._chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert marketo_client._chunks([], 10) == []
    assert marketo_client._chunks([1, 2], 10) == [[1, 2]]


def test_chunks_rejects_nonpositive_size():
    with pytest.raises(ValueError, match="positive"):
        marketo_client._chunks([1, 2], 0)


# --- cache reuse contract -----------------------------------------------


def test_repeated_make_session_calls_delegate_to_get_oauth_token(
    oauth_config, patched_token
):
    """Each ``make_session`` call resolves one OAuth token; caching is
    handled by ``get_oauth_token`` itself (covered by oauth_utils tests)."""
    marketo_client.make_session(oauth_config, BASE_URL)
    marketo_client.make_session(oauth_config, BASE_URL)
    marketo_client.make_session(oauth_config, BASE_URL)
    assert patched_token.call_count == 3
