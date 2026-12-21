"""Tests for the region rotation core."""

import pytest
from unittest.mock import AsyncMock, MagicMock

from google.genai import errors as genai_errors

from common_core.interfaces.llm import region_rotation
from common_core.interfaces.llm.region_rotation import (
    SLEEP_DURATION_SECONDS,
    RegionRotator,
    classify_failure,
    is_region_not_supported,
    is_transient_llm_error,
)


def _make_error(cls: type[Exception], code: int, status: str) -> Exception:
    """Construct a ``google.genai.errors`` exception with the given code."""
    return cls(code, {"error": {"code": code, "message": "test", "status": status}})


def _err_429() -> Exception:
    return _make_error(genai_errors.ClientError, 429, "RESOURCE_EXHAUSTED")


def _err_404() -> Exception:
    return _make_error(genai_errors.ClientError, 404, "NOT_FOUND")


def _err_400() -> Exception:
    return _make_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT")


def _rotator(
    regions: list[str], rotate: bool = True
) -> tuple[RegionRotator, dict[str, MagicMock]]:
    """Build a rotator whose clients are region-named MagicMocks."""
    clients = {r: MagicMock(name=f"client-{r}") for r in regions}
    return RegionRotator(regions, lambda r: clients[r], rotate=rotate), clients


@pytest.fixture
def clock(monkeypatch):
    """Patch the rotation clock; advance via ``clock.advance(seconds)``."""

    class _Clock:
        now = 1000.0

        def advance(self, seconds: float) -> None:
            _Clock.now += seconds

    monkeypatch.setattr(region_rotation, "_now", lambda: _Clock.now)
    return _Clock()


class TestClassifyFailure:
    """The failover/sleep/raise decision — the policy every adapter shares."""

    @pytest.mark.parametrize(
        "code,status",
        [(429, "RESOURCE_EXHAUSTED"), (500, "INTERNAL"), (503, "UNAVAILABLE")],
    )
    def test_transient_codes_fail_over(self, code, status):
        """429 and transient 5xx must move to the next region."""
        cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
        assert classify_failure(_make_error(cls, code, status)) == "failover"

    def test_404_sleeps_the_region(self):
        """The incident trap: model-not-served-in-region sleeps the region.

        Treating it as retryable would hot-loop; treating it as fatal
        would fail calls another region could serve.
        """
        assert classify_failure(_err_404()) == "sleep_region"
        assert is_region_not_supported(_err_404()) is True
        assert is_transient_llm_error(_err_404()) is False

    @pytest.mark.parametrize(
        "exc",
        [
            _make_error(genai_errors.ClientError, 400, "INVALID_ARGUMENT"),
            _make_error(genai_errors.ClientError, 403, "PERMISSION_DENIED"),
            _make_error(genai_errors.ServerError, 501, "NOT_IMPLEMENTED"),
            ValueError("nope"),
        ],
    )
    def test_permanent_errors_raise(self, exc):
        """Permanent failures must surface immediately, never rotate."""
        assert classify_failure(exc) == "raise"


class TestRegionRotatorConstruction:
    """Construction contract."""

    def test_rejects_empty_regions(self):
        """An empty region list is a configuration error."""
        with pytest.raises(ValueError, match="non-empty"):
            RegionRotator([], lambda r: MagicMock())

    def test_clients_build_lazily_and_cache(self):
        """The factory runs on a region's first use only — the default
        chain is long and the happy path touches just its first entry."""
        built = []
        rotator = RegionRotator(["a", "b"], lambda r: built.append(r) or MagicMock())
        assert built == []
        first = rotator.client_for("a")
        assert built == ["a"]
        assert rotator.client_for("a") is first
        assert built == ["a"]


class TestAttemptOrder:
    """Attempt ordering in both modes."""

    def test_rotate_true_cycles_starting_region(self):
        """Round-robin mode: successive calls start at successive regions."""
        rotator, _ = _rotator(["a", "b", "c"], rotate=True)
        assert rotator.attempt_order() == ["a", "b", "c"]
        assert rotator.attempt_order() == ["b", "c", "a"]
        assert rotator.attempt_order() == ["c", "a", "b"]
        assert rotator.attempt_order() == ["a", "b", "c"]

    def test_rotate_false_keeps_preference_order(self):
        """Failover-chain mode: every call tries the configured order."""
        rotator, _ = _rotator(["a", "b", "c"], rotate=False)
        for _ in range(3):
            assert rotator.attempt_order() == ["a", "b", "c"]

    def test_sleeping_regions_are_excluded(self, clock):
        """A slept (model, region) pair is skipped while its timer runs."""
        rotator, _ = _rotator(["a", "b", "c"], rotate=False)
        rotator.sleep_region("gemini-x", "b", _err_404())
        assert rotator.awake_regions("gemini-x") == ["a", "c"]
        assert rotator.attempt_order("gemini-x") == ["a", "c"]

    def test_sleep_is_scoped_per_model(self, clock):
        """One model's 404 must not steer other models away from a region."""
        rotator, _ = _rotator(["a", "b"], rotate=False)
        rotator.sleep_region("model-404", "a", _err_404())
        assert rotator.awake_regions("model-404") == ["b"]
        assert rotator.awake_regions("other-model") == ["a", "b"]

    def test_sleep_expires_and_region_rejoins(self, clock):
        """A slept region rejoins automatically after the sleep window."""
        rotator, _ = _rotator(["a", "b"], rotate=False)
        rotator.sleep_region("gemini-x", "a", _err_404())
        assert rotator.awake_regions("gemini-x") == ["b"]
        clock.advance(SLEEP_DURATION_SECONDS + 1)
        assert rotator.awake_regions("gemini-x") == ["a", "b"]

    def test_all_asleep_raises_with_wake_times(self, clock):
        """When every region is asleep for the model, the error says so."""
        rotator, _ = _rotator(["a", "b"], rotate=False)
        rotator.sleep_region("gemini-x", "a", _err_404())
        rotator.sleep_region("gemini-x", "b", _err_404())
        with pytest.raises(RuntimeError, match="exhausted for model 'gemini-x'"):
            rotator.attempt_order("gemini-x")
        with pytest.raises(RuntimeError, match="exhausted for model 'gemini-x'"):
            rotator.first_awake("gemini-x")
        # ...but only for that model, and only until the sleeps expire.
        assert rotator.awake_regions("other-model") == ["a", "b"]
        clock.advance(SLEEP_DURATION_SECONDS + 1)
        assert rotator.attempt_order("gemini-x") == ["a", "b"]

    def test_single_region_rotator_never_sleeps(self, clock):
        """With one region there's no alternative to prefer: a 404 keeps
        surfacing as a 404 instead of becoming a sticky all-asleep error."""
        rotator, _ = _rotator(["only"], rotate=False)
        rotator.sleep_region("gemini-x", "only", _err_404())
        assert rotator.awake_regions("gemini-x") == ["only"]
        for _ in range(2):
            with pytest.raises(genai_errors.ClientError) as exc_info:
                rotator.run_sync(
                    lambda c: (_ for _ in ()).throw(_err_404()), model="gemini-x"
                )
            assert exc_info.value.code == 404


class TestRunSync:
    """The sync failover loop (one-shot synchronous callers)."""

    def test_429_fails_over_to_next_region(self):
        """429 in the first region → same call succeeds in the second."""
        rotator, clients = _rotator(["a", "b"], rotate=False)
        calls = []

        def call(client):
            calls.append(client)
            if client is clients["a"]:
                raise _err_429()
            return "result"

        assert rotator.run_sync(call) == "result"
        assert calls == [clients["a"], clients["b"]]

    def test_permanent_error_raises_immediately(self):
        """400 must not consume the rest of the rotation."""
        rotator, clients = _rotator(["a", "b"], rotate=False)
        calls = []

        def call(client):
            calls.append(client)
            raise _err_400()

        with pytest.raises(genai_errors.ClientError) as exc_info:
            rotator.run_sync(call)
        assert exc_info.value.code == 400
        assert calls == [clients["a"]]

    def test_all_regions_transient_raises_last(self):
        """Every region 429s → the last 429 surfaces after a full rotation."""
        rotator, clients = _rotator(["a", "b", "c"], rotate=False)
        calls = []

        def call(client):
            calls.append(client)
            raise _err_429()

        with pytest.raises(genai_errors.ClientError) as exc_info:
            rotator.run_sync(call)
        assert exc_info.value.code == 429
        assert len(calls) == 3

    def test_404_sleeps_region_and_continues(self, clock):
        """404 fails over within the call AND sleeps the region for later calls."""
        rotator, clients = _rotator(["a", "b"], rotate=False)

        def call(client):
            if client is clients["a"]:
                raise _err_404()
            return "result"

        assert rotator.run_sync(call, model="gemini-x") == "result"
        assert rotator.awake_regions("gemini-x") == ["b"]
        # Next call for the same model skips the sleeping region.
        calls = []
        assert (
            rotator.run_sync(lambda c: calls.append(c) or "again", model="gemini-x")
            == "again"
        )
        assert calls == [clients["b"]]

    def test_single_region_404_surfaces_the_404(self, clock):
        """With one region, a 404 is raised to the caller (nowhere to go)."""
        rotator, _ = _rotator(["a"], rotate=False)

        with pytest.raises(genai_errors.ClientError) as exc_info:
            rotator.run_sync(lambda c: (_ for _ in ()).throw(_err_404()))
        assert exc_info.value.code == 404


class TestRunAsync:
    """The async failover loop (GeminiProvider paths)."""

    @pytest.mark.asyncio
    async def test_429_fails_over_to_next_region(self):
        """Async twin of the sync failover contract."""
        rotator, clients = _rotator(["a", "b"], rotate=False)
        fail = AsyncMock(side_effect=_err_429())
        succeed = AsyncMock(return_value="result")

        async def call(client):
            fn = fail if client is clients["a"] else succeed
            return await fn()

        assert await rotator.run_async(call) == "result"
        fail.assert_awaited_once()
        succeed.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_permanent_error_raises_immediately(self):
        """Async loop applies the same raise-on-permanent policy."""
        rotator, _ = _rotator(["a", "b"], rotate=False)

        async def call(client):
            raise _err_400()

        with pytest.raises(genai_errors.ClientError) as exc_info:
            await rotator.run_async(call)
        assert exc_info.value.code == 400
