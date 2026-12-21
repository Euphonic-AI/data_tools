"""Region rotation core for Vertex AI Gemini calls.

One shared answer to "which region do I call, and what happens when it
fails?" for every Gemini call path in the platform. During the
2026-07-16 incident the Vertex ``global`` endpoint exhausted its shared
capacity pool for specific models (429 on every call) while other
regions stayed healthy — but every caller was pinned to a single
region, so a regional crunch became a total outage.

This module holds the two things all call paths share:

* :class:`RegionRotator` — a region list with one region-pinned
  ``genai.Client`` per entry, per-call attempt ordering, and the
  per-``(model, region)`` sleep set for regions that answered 404.
* The error-classification policy (:func:`classify_failure`) — 429/5xx
  are transient, try the next region; 404 means the model is not served
  in that region, put it to sleep for :data:`SLEEP_DURATION_SECONDS`
  and try the next one; anything else is a real error, raise it.

Sleeping is temporary on purpose: Vertex model/region availability
changes over time, so a region that 404s today may serve the model
after the next rollout. A sleeping region rejoins the rotation
automatically when its timer expires — at most one wasted probe per
model per region per sleep window, and no permanently poisoned state.
Sleep state is keyed by ``(model, region)`` because 404 means "this
model isn't served here", not "this region is down" — one model's 404
must not steer a different model away from a region that serves it.

The retry *loops* stay with the adapters (``GeminiProvider`` and any
other caller-side wrappers) because their calling conventions
are incompatible — async generator vs. awaitable vs. sync. What must
never diverge is the region list and the failover/sleep/raise decision,
and those live here. :meth:`RegionRotator.run_sync` and
:meth:`RegionRotator.run_async` cover the two non-streaming shapes.
"""

# Standard Library
import time
from logging import Logger, getLogger
from typing import Awaitable, Callable, Literal, Optional, TypeVar

# Third Party
from google import genai
from google.api_core import exceptions as google_exceptions
from google.genai import errors as genai_errors

T = TypeVar("T")

_module_logger = getLogger(__name__)

# How long a region sleeps for a model after answering 404 for it.
# Long enough that a missing model doesn't burn a probe on every call,
# short enough that a region gaining the model after a Google rollout
# rejoins the rotation the same day.
SLEEP_DURATION_SECONDS = 3600

# Legacy ``google.api_core`` exception types raised by older
# ``google-cloud-aiplatform`` code paths. Each of these maps to a
# specific HTTP status code that is itself transient, so a bare
# ``isinstance`` check is sufficient — the exception class IS the
# narrow signal we need.
LEGACY_RETRYABLE_TYPES: tuple[type[BaseException], ...] = (
    google_exceptions.ResourceExhausted,  # 429
    google_exceptions.InternalServerError,  # 500
    google_exceptions.BadGateway,  # 502
    google_exceptions.ServiceUnavailable,  # 503
    google_exceptions.GatewayTimeout,  # 504
    google_exceptions.DeadlineExceeded,  # client/transport timeout
    google_exceptions.TooManyRequests,  # 429
)

# Allow-list of HTTP status codes from the new ``google-genai`` SDK
# that indicate transient failures worth retrying. The new SDK
# collapses every HTTP error into ``ClientError`` (4xx) or
# ``ServerError`` (5xx) under the common ``APIError`` base, so the
# code is the only signal that distinguishes transient from
# permanent. Codes outside this set (400/401/403/404, 501/505/511,
# etc.) indicate permanent failures and must NOT be retried.
TRANSIENT_HTTP_CODES: frozenset[int] = frozenset(
    {
        429,  # Resource Exhausted (rate limit)
        500,  # Internal Server Error
        502,  # Bad Gateway
        503,  # Service Unavailable
        504,  # Gateway Timeout
    }
)

FailureAction = Literal["failover", "sleep_region", "raise"]


def _now() -> float:
    """Return the current monotonic time (seconds). Patched in tests."""
    return time.monotonic()


def is_transient_llm_error(exc: BaseException) -> bool:
    """Return True if the exception represents a transient failure.

    Implements an explicit HTTP-status-code allow-list rather than a
    broad type match, because the new ``google-genai`` SDK raises
    ``ClientError`` for *all* 4xx responses and ``ServerError`` for
    *all* 5xx responses. Retrying on the base classes would mask
    permanent failures (e.g. 400 bad request, 401 unauthorized,
    404 not found, 501 not implemented) and add avoidable load.

    Transient cases:
        * Any ``LEGACY_RETRYABLE_TYPES`` instance (each maps 1:1 to
          a transient HTTP code by class).
        * Any ``genai_errors.APIError`` (covers ``ClientError`` and
          ``ServerError``) whose ``.code`` is in
          ``TRANSIENT_HTTP_CODES``.
    """
    if isinstance(exc, LEGACY_RETRYABLE_TYPES):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) in TRANSIENT_HTTP_CODES
    return False


def is_region_not_supported(exc: BaseException) -> bool:
    """Return True if the exception means "model not served here".

    Vertex returns 404 when the requested model does not exist in the
    region the client is pinned to (the 2026-07-16 trap: a model that
    404s in ``us-central1`` while serving fine from ``global`` and the
    asia regions). Unlike a 429 this is not transient for that region —
    treating it as retryable would hot-loop, and treating it as fatal
    would fail calls another region could serve.
    """
    if isinstance(exc, google_exceptions.NotFound):
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "code", None) == 404
    return False


def classify_failure(exc: BaseException) -> FailureAction:
    """Map an exception from a region-pinned call to the action to take.

    Returns:
        ``"sleep_region"`` — 404: the region doesn't serve the model;
        put the ``(model, region)`` pair to sleep and try the next one.
        ``"failover"`` — transient 429/5xx: try the next region.
        ``"raise"`` — anything else is a real error the caller must see.
    """
    if is_region_not_supported(exc):
        return "sleep_region"
    if is_transient_llm_error(exc):
        return "failover"
    return "raise"


class RegionRotator:
    """Region list + per-region clients + shared failover state.

    Holds one region-pinned ``genai.Client`` per region, hands out
    per-call attempt orders, and tracks which ``(model, region)`` pairs
    are asleep after a 404 (model not served in that region).

    Two attempt-ordering modes:

    * ``rotate=False`` (failover chain): every call tries regions in
      the configured preference order. Right for latency-sensitive
      paths where the first region is the preferred one and the rest
      exist only for failover.
    * ``rotate=True`` (round-robin): successive calls start from
      successive regions. Right for throughput paths that want to
      spread load across regions (``GeminiProvider``'s historical
      behavior).

    Not thread-safe for writes (the sleep map / round-robin counter):
    concurrent use can mis-order attempts, which is benign — a request
    lands on a different healthy region — but never skips the policy.
    """

    def __init__(
        self,
        regions: list[str],
        client_factory: Callable[[str], genai.Client],
        rotate: bool = True,
    ):
        """Build one client per region up front.

        Args:
            regions: Vertex regions in preference order (e.g.
                ``["global", "asia-southeast1"]``). Must be non-empty.
            client_factory: Builds the region-pinned client for a region
                name. Called lazily, once per region on its first use —
                the default chain is long and the happy path only ever
                touches its first entry.
            rotate: Round-robin the attempt-order starting region across
                calls (see class docstring).

        Raises:
            ValueError: If ``regions`` is empty.
        """
        if not regions:
            raise ValueError("RegionRotator: regions must be a non-empty list.")
        self._regions = list(regions)
        self._client_factory = client_factory
        self._clients: dict[str, genai.Client] = {}
        # (model, region) -> wake-up time (``_now()`` clock). A region
        # sleeps per model after a 404 and rejoins when the timer expires.
        self._asleep: dict[tuple[str, str], float] = {}
        self._rotate = rotate
        self._counter = 0

    @property
    def regions(self) -> list[str]:
        """All configured regions, including any currently asleep."""
        return list(self._regions)

    def awake_regions(self, model: str = "") -> list[str]:
        """Regions currently in the rotation for ``model``.

        Expired sleeps are cleared as a side effect, so a region that
        404'd more than :data:`SLEEP_DURATION_SECONDS` ago rejoins here.
        """
        now = _now()
        for key, wake_at in list(self._asleep.items()):
            if wake_at <= now:
                del self._asleep[key]
        return [r for r in self._regions if (model, r) not in self._asleep]

    def client_for(self, region: str) -> genai.Client:
        """Return the region-pinned client, building it on first use."""
        client = self._clients.get(region)
        if client is None:
            client = self._client_factory(region)
            self._clients[region] = client
        return client

    def first_awake(self, model: str = "") -> genai.Client:
        """Client for the first awake region, without advancing rotation.

        For callers that need *a* client outside a failover loop (e.g.
        ADK's cached backend introspection). All clients share auth mode
        and project, so any awake one is representative.
        """
        awake = self.awake_regions(model)
        if not awake:
            raise self._all_asleep_error(model)
        return self.client_for(awake[0])

    def attempt_order(self, model: str = "") -> list[str]:
        """Awake regions in try-order for one call.

        Get clients via :meth:`client_for`, which builds them lazily —
        the chain is long and the happy path only touches its first entry.

        With ``rotate=True`` the starting region advances round-robin
        across calls; either way one call's failover sequence covers
        every awake region exactly once.

        Raises:
            RuntimeError: If every region is asleep for ``model``.
        """
        awake = self.awake_regions(model)
        if not awake:
            raise self._all_asleep_error(model)
        start = self._counter % len(awake) if self._rotate else 0
        self._counter += 1
        return awake[start:] + awake[:start]

    def sleep_region(
        self,
        model: str,
        region: str,
        exc: BaseException,
        logger: Optional[Logger] = None,
    ) -> None:
        """Put ``(model, region)`` to sleep after a 404 (model not served).

        The pair rejoins the rotation automatically after
        :data:`SLEEP_DURATION_SECONDS` — availability changes with
        Google rollouts, so the drop must not be permanent.

        A single-region rotator never sleeps: there is no alternative
        region to prefer, and recording the sleep would only turn the
        caller's clear 404 into an all-regions-asleep RuntimeError for
        the rest of the window.
        """
        log = logger or _module_logger
        if len(self._regions) <= 1:
            log.warning(
                f"Vertex region '{region}' answered 404 for model '{model}' "
                f"({type(exc).__name__}: {exc}); only one region is "
                f"configured, so it stays in rotation."
            )
            return
        self._asleep[(model, region)] = _now() + SLEEP_DURATION_SECONDS
        log.warning(
            f"Sleeping Vertex region '{region}' for model '{model}' for "
            f"{SLEEP_DURATION_SECONDS}s (model not served there): "
            f"{type(exc).__name__}: {exc}. "
            f"Remaining regions: {self.awake_regions(model)}"
        )

    def run_sync(
        self,
        call: Callable[[genai.Client], T],
        model: str = "",
        logger: Optional[Logger] = None,
    ) -> T:
        """Run a sync call with failover across regions per the policy.

        Args:
            call: The region-pinned call, e.g.
                ``lambda client: client.models.generate_content(...)``.
            model: Model id the call is for; scopes 404 sleep state.
            logger: Where failover/sleep events are logged; defaults to
                this module's logger.

        Returns:
            The first successful result.

        Raises:
            BaseException: The last transient error if every region
                failed, a non-transient error immediately, or
                RuntimeError if all regions are asleep for ``model``.
        """
        # Same six-line skeleton as run_async: the only difference is the
        # await, and Python can't share a for/try body between sync and
        # async callables without bridging through an event loop. All
        # policy lives in attempt_order/_handle_failure, shared by both.
        last_exc: Optional[BaseException] = None
        for region in self.attempt_order(model):
            client = self.client_for(region)
            try:
                return call(client)
            except Exception as exc:
                self._handle_failure(model, region, exc, logger)
                last_exc = exc
        assert last_exc is not None  # attempt_order() is never empty
        raise last_exc

    async def run_async(
        self,
        call: Callable[[genai.Client], Awaitable[T]],
        model: str = "",
        logger: Optional[Logger] = None,
    ) -> T:
        """Async twin of :meth:`run_sync` — same policy, awaitable call."""
        last_exc: Optional[BaseException] = None
        for region in self.attempt_order(model):
            client = self.client_for(region)
            try:
                return await call(client)
            except Exception as exc:
                self._handle_failure(model, region, exc, logger)
                last_exc = exc
        assert last_exc is not None  # attempt_order() is never empty
        raise last_exc

    def _handle_failure(
        self, model: str, region: str, exc: Exception, logger: Optional[Logger]
    ) -> None:
        """Apply the failure policy for one failed attempt.

        Re-raises non-transient errors; records a sleep or logs a
        failover otherwise so the caller's loop moves to the next region.
        """
        action = classify_failure(exc)
        if action == "raise":
            raise exc
        if action == "sleep_region":
            self.sleep_region(model, region, exc, logger)
            return
        log = logger or _module_logger
        log.warning(
            f"Transient LLM error in Vertex region '{region}' "
            f"({type(exc).__name__}: {exc}); failing over to next region"
        )

    def _all_asleep_error(self, model: str) -> RuntimeError:
        """Build the terminal error for a rotation with no awake regions."""
        now = _now()
        details = ", ".join(
            f"{region} (wakes in {wake_at - now:.0f}s)"
            for (slept_model, region), wake_at in self._asleep.items()
            if slept_model == model
        )
        return RuntimeError(
            f"All {len(self._regions)} Vertex regions have been exhausted for "
            f"model '{model}': each recently answered 404 (model not served "
            f"there) and is asleep. Sleeping: {details}"
        )
