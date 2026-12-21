"""Integration tests for the Marketo bulk-extract client against a live instance.

Runs against a live Marketo instance configured via ``MARKETO_*`` env vars.
Auto-skips when those env vars are unset.

The bulk-extract API has a separate 500MB/day bandwidth quota and a hard
limit of 10 concurrent jobs queued / 2 running, so these tests scope to
tiny, time-bounded date ranges to avoid burning the quota or queue slots.
"""

# standard library
import os
import time
from datetime import datetime, timedelta, timezone

# third party
import pytest

# local
from common_core.clients import marketo_client


# Disable on-disk OAuth token caching so auth is exercised end-to-end on
# every run.
@pytest.fixture(autouse=True)
def _disable_token_cache(monkeypatch):
    monkeypatch.setenv("TOKEN_CACHE_ENABLED", "false")


@pytest.fixture
def session() -> marketo_client.MarketoSession:
    """Build a Marketo session from MARKETO_* env vars; skip when unset."""
    url = os.environ.get("MARKETO_URL")
    client_id = os.environ.get("MARKETO_CLIENT_ID")
    client_secret = os.environ.get("MARKETO_CLIENT_SECRET")
    if not all([url, client_id, client_secret]):
        pytest.skip(
            "Marketo credentials not set. Provide MARKETO_URL, "
            "MARKETO_CLIENT_ID, and MARKETO_CLIENT_SECRET."
        )
    oauth = marketo_client.build_marketo_oauth_config(
        client_id=client_id,  # type: ignore[arg-type]
        client_secret=client_secret,  # type: ignore[arg-type]
        base_url=url,  # type: ignore[arg-type]
    )
    return marketo_client.make_session(oauth, url)  # type: ignore[arg-type]


def test_session_authenticates(session):
    """OAuth round-trips and yields a usable access token."""
    assert session.access_token
    assert session.base_url.startswith("https://")


def test_list_exports_returns_list(session):
    """``list_exports`` returns a list (possibly empty) for each entity."""
    for entity in ("leads", "activities", "program/members"):
        jobs = marketo_client.list_exports(session, entity)
        assert isinstance(jobs, list)
        for job in jobs:
            assert "exportId" in job
            assert "status" in job


def test_create_and_cancel_export(session):
    """Full lifecycle without burning bandwidth: create → cancel.

    Uses a 1-hour ``createdAt`` window scoped to the recent past so the job
    is small and cheap if it does run before we cancel.
    """
    end = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - timedelta(hours=1)

    created = marketo_client.create_export(
        session,
        "activities",
        filter={
            "activityTypeIds": [1],  # Visit Webpage — usually present
            "createdAt": {
                "startAt": start.isoformat().replace("+00:00", "Z"),
                "endAt": end.isoformat().replace("+00:00", "Z"),
            },
        },
    )
    export_id = created["exportId"]
    assert created["status"] in ("Created", "Queued")

    try:
        status_row = marketo_client.get_export_status(session, "activities", export_id)
        assert status_row["exportId"] == export_id
        assert "status" in status_row
    finally:
        # Cancel whether or not the status fetch succeeded so we don't
        # leave the job sitting on the queue.
        try:
            marketo_client.cancel_export(session, "activities", export_id)
        except Exception:
            # If it already terminated naturally, cancel is a no-op-ish error.
            pass


def test_wait_for_export_times_out_quickly(session):
    """``wait_for_export`` should raise ``TimeoutError`` cleanly when the
    deadline expires before the job terminates. We use a 1s timeout so this
    test doesn't actually wait for the job to finish.
    """
    end = datetime.now(timezone.utc).replace(microsecond=0)
    start = end - timedelta(minutes=10)

    created = marketo_client.create_export(
        session,
        "activities",
        filter={
            "activityTypeIds": [1],
            "createdAt": {
                "startAt": start.isoformat().replace("+00:00", "Z"),
                "endAt": end.isoformat().replace("+00:00", "Z"),
            },
        },
    )
    export_id = created["exportId"]
    try:
        marketo_client.enqueue_export(session, "activities", export_id)
        # Give Marketo a moment to register the enqueue before we poll, so
        # we don't get an inconsistent transitional status that races.
        time.sleep(1)
        with pytest.raises((TimeoutError, RuntimeError)):
            # Either timeout (still processing) or RuntimeError (the job
            # already failed for some reason); both are valid here — the
            # point is the poll loop exits and surfaces a useful error.
            marketo_client.wait_for_export(
                session,
                "activities",
                export_id,
                poll_interval_seconds=1,
                timeout_seconds=1,
            )
    finally:
        try:
            marketo_client.cancel_export(session, "activities", export_id)
        except Exception:
            pass
