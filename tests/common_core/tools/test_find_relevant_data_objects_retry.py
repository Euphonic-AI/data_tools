"""Unit tests for the tenacity retry around ``_pg_cosine_search``.

Hermetic -- no Postgres. Patches ``psycopg2.connect`` so we control
what gets raised and observe attempt counts.

Verifies:

* ``psycopg2.OperationalError`` (transient connection drop) →
  retried, then succeeds on a subsequent attempt.
* ``psycopg2.ProgrammingError`` (bad SQL, missing column) → raised
  immediately, no retry. The retry budget is reserved for the
  failures it can actually fix.
* persistent ``OperationalError`` → exhausts the budget
  (3 attempts) and re-raises.

We poke at ``_pg_cosine_search`` directly because that's where the
decorator lives -- the top-level ``find_relevant_data_objects``
wraps it in ``asyncio.to_thread`` + an upstream embed step we don't
want to exercise here.
"""

# standard library
import logging

# third party
import psycopg2  # type: ignore[import-not-found]
import pytest

# local
from common_core.tools import find_relevant_data_objects as frdo


def _params(record_type: str = "table", conn_id: str | None = None):
    return dict(
        creds={
            "host": "h",
            "port": 5432,
            "user": "u",
            "password": "p",
            "database": "d",
        },
        query_vec=[0.1] * 768,
        top_k=5,
        record_type_filter=record_type,
        connection_id_filter=conn_id,
        data_map_table="knowledge_store.data_map",
        logger=logging.getLogger("test"),
    )


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """Tenacity uses ``time.sleep`` for sync retry waits. Stub it out
    so the persistent-failure test doesn't actually wait 1+2+...
    seconds between attempts."""
    monkeypatch.setattr("time.sleep", lambda *_a, **_kw: None)


def _make_mock_connect(side_effects: list):
    """Build a ``psycopg2.connect`` stand-in that consumes
    ``side_effects`` one per call.

    Each item is either:
      * an exception to raise on that call, OR
      * a list[dict] to return as ``fetchall`` rows on a successful
        connection.
    """
    call_count = {"n": 0}
    side_iter = iter(side_effects)

    class _FakeCursor:
        def __init__(self, rows):
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            return None

        def fetchall(self):
            return self._rows

    class _FakeConn:
        def __init__(self, rows):
            self._rows = rows
            self.closed = False

        def cursor(self, cursor_factory=None):
            return _FakeCursor(self._rows)

        def close(self):
            self.closed = True

    def _connect(*args, **kwargs):
        call_count["n"] += 1
        try:
            nxt = next(side_iter)
        except StopIteration:
            raise AssertionError(
                "psycopg2.connect called more times than side effects provided"
            )
        if isinstance(nxt, Exception):
            raise nxt
        # ``nxt`` is the rows the fetchall should return for this attempt
        return _FakeConn(nxt)

    return _connect, call_count


def test_operational_error_then_success_retries(monkeypatch):
    """One transient OperationalError -> second attempt connects and succeeds."""
    connect, calls = _make_mock_connect(
        [psycopg2.OperationalError("server restart"), []]
    )
    monkeypatch.setattr(psycopg2, "connect", connect)

    # Returns the rows the second-attempt fetchall produced.
    out = frdo._pg_cosine_search(**_params())
    assert out == []
    assert calls["n"] == 2


def test_programming_error_does_not_retry(monkeypatch):
    """Bad-SQL / missing-column errors fail fast -- not the retry's job."""
    connect, calls = _make_mock_connect([psycopg2.ProgrammingError("column not found")])
    monkeypatch.setattr(psycopg2, "connect", connect)

    with pytest.raises(psycopg2.ProgrammingError):
        frdo._pg_cosine_search(**_params())
    # Exactly one attempt -- retry not triggered.
    assert calls["n"] == 1


def test_persistent_operational_error_exhausts_retries(monkeypatch):
    """3 OperationalErrors -> exhausts the budget and re-raises the last one."""
    connect, calls = _make_mock_connect(
        [
            psycopg2.OperationalError("e1"),
            psycopg2.OperationalError("e2"),
            psycopg2.OperationalError("e3"),
        ]
    )
    monkeypatch.setattr(psycopg2, "connect", connect)

    with pytest.raises(psycopg2.OperationalError):
        frdo._pg_cosine_search(**_params())
    # ``stop_after_attempt(3)`` -> exactly 3 attempts.
    assert calls["n"] == 3
