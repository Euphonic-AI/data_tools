"""Report layouts — the one canonical home for report structure.

A *report layout* (``scenario_report``, ``assessment_report``, …) fixes a
report body's JSON structure and the renderer that consumes it.
This module owns everything layout-shaped behind a small interface so that
adding a report variety is a schema + renderer change and never a
``persist_report`` change:

    get_report_layout(layout_id) -> ReportLayout
    list_report_layouts()        -> [ReportLayout]

    ReportLayout:
      .layout_id          # the registry key (e.g. "scenario_report")
      .schema             # plain JSON-Schema (JSON-serializable dict)
      .example            # one canonical example body
      .validate(body)     # raise ReportValidationError on a malformed body
      .extract_metadata(body) -> {"name", "description", "layout"}

``extract_report_metadata(body)`` is the read-path convenience: it detects
the layout from an arbitrary stored body and dispatches to the right
extractor, degrading gracefully for unknown/legacy shapes (the read tools
see whatever is in the DB, including bodies no registered layout owns).

Design (design-it-twice). Two shapes were weighed for ``ReportLayout``:

  A. *One concrete dataclass parameterized by data* — ``(layout_id, schema,
     example, metadata-extractor)`` — registered in a dict. (chosen)
  B. *A ``ReportLayout`` ABC subclassed per layout* (``ScenarioReportLayout``,
     ``AssessmentReportLayout``), each overriding ``validate`` /
     ``extract_metadata``.

The only thing that varies between layouts is data — a schema, an example,
and one envelope-specific rule for pulling name/description out of the body
(assessment's top-level ``report_name`` vs scenario's
``metadata.report_description``). Validation is identical across layouts (it
is just "does the body satisfy this layout's JSON-Schema"). Option B spreads
the answer to "what is a layout" across a class hierarchy and tempts
per-layout validation drift; Option A keeps a layout as a value and
validation in exactly one place. We chose A.

The ``.schema`` stays *plain JSON-Schema* (not a Python-only object) so
other consumers (e.g. a UI validating a body before rendering it) can
reuse it directly.

Validation deliberately uses a small dependency-free JSON-Schema-subset
checker (``_validate_against_schema``) rather than pulling ``jsonschema``
into ``common_core`` — the layout schemas use only ``type`` / ``properties``
/ ``required`` / ``items`` / ``enum``, and that is all we need to reject the
malformed bodies ``persist_report`` must not write.
"""

# Standard Library
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_DATA_DIR = Path(__file__).resolve().parent / "data"

SCENARIO_REPORT = "scenario_report"
ASSESSMENT_REPORT = "assessment_report"


class ReportValidationError(ValueError):
    """A report body does not satisfy its layout's schema."""


class UnknownReportLayout(KeyError):
    """Raised when a layout id has no registered :class:`ReportLayout`."""


# ---------------------------------------------------------------------------
# Minimal JSON-Schema-subset validator
# ---------------------------------------------------------------------------

# Map JSON-Schema ``type`` names to the Python types we accept. ``integer``
# accepts only ``int`` (not ``bool``); ``number`` accepts int or float.
_JSON_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def _validate_against_schema(value: Any, schema: dict[str, Any], path: str) -> None:
    """Validate ``value`` against a JSON-Schema *subset*; raise on the first miss.

    Supports the constructs the report-layout schemas actually use:
    ``type``, ``properties``, ``required``, ``items``, ``enum``. Unknown
    keywords are ignored (lenient, like a permissive validator with
    ``additionalProperties`` unset), so extra keys on a body are allowed —
    we only reject what the schema positively constrains.
    """
    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_JSON_TYPE_CHECKS.get(t, lambda _v: True)(value) for t in types):
            raise ReportValidationError(
                f"{path or 'body'}: expected type {expected_type}, got "
                f"{type(value).__name__}."
            )

    if "enum" in schema and value not in schema["enum"]:
        raise ReportValidationError(
            f"{path or 'body'}: {value!r} is not one of {schema['enum']}."
        )

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ReportValidationError(
                    f"{path or 'body'}: missing required property {key!r}."
                )
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in value:
                child = f"{path}.{key}" if path else key
                _validate_against_schema(value[key], subschema, child)

    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                _validate_against_schema(item, item_schema, f"{path}[{i}]")


# ---------------------------------------------------------------------------
# Metadata extractors (the one place the envelope difference lives)
# ---------------------------------------------------------------------------


def _scenario_metadata(body: dict[str, Any]) -> dict[str, str | None]:
    """Name/description/layout for a ``scenario_report`` body.

    Scenario reports carry their human label under ``metadata`` — there is
    no top-level ``report_name``; ``report_description`` is the closest
    title and doubles as the description.
    """
    raw_meta = body.get("metadata")
    meta = raw_meta if isinstance(raw_meta, dict) else {}
    description = meta.get("report_description") or body.get("report_description")
    name = body.get("report_name") or description
    layout = meta.get("report_layout") or body.get("report_layout") or SCENARIO_REPORT
    return {
        "name": str(name) if name else None,
        "description": str(description) if description else None,
        "layout": str(layout),
    }


def _assessment_metadata(body: dict[str, Any]) -> dict[str, str | None]:
    """Name/description/layout for an ``assessment_report`` body.

    Assessment reports have a top-level ``report_name`` and no dedicated
    description field, so the name doubles as the description (the scenario
    row's description only feeds the scenario list, never the renderer).
    """
    name = body.get("report_name") or body.get("title")
    layout = body.get("report_layout") or ASSESSMENT_REPORT
    return {
        "name": str(name) if name else None,
        "description": str(name) if name else None,
        "layout": str(layout),
    }


@dataclass(frozen=True)
class ReportLayout:
    """One report variety: its schema, example, validation, and metadata rule.

    Construct via the module registry (:func:`get_report_layout`), not
    directly — the registry owns the canonical instances.
    """

    layout_id: str
    schema: dict[str, Any]
    example: dict[str, Any]
    _metadata_extractor: Callable[[dict[str, Any]], dict[str, str | None]] = field(
        repr=False
    )

    def validate(self, body: Any) -> None:
        """Raise :class:`ReportValidationError` if ``body`` is malformed.

        A complete, already-enveloped report body is expected (the same
        shape the renderer consumes). Returns ``None`` when the body is
        valid.
        """
        if not isinstance(body, dict) or not body:
            raise ReportValidationError("report body must be a non-empty object.")
        _validate_against_schema(body, self.schema, "")

    def extract_metadata(self, body: dict[str, Any]) -> dict[str, str | None]:
        """Return ``{"name", "description", "layout"}`` for this body.

        The display metadata the write/read paths need, pulled from the
        layout's own envelope (so the assessment-vs-scenario quirk lives
        here, not in every caller).
        """
        return self._metadata_extractor(body)


def _load_json(name: str) -> dict[str, Any]:
    """Load a bundled JSON asset (schema or example) from ``data/``."""
    return json.loads((_DATA_DIR / name).read_text())


# The registry. Order is the public listing order.
_LAYOUTS: dict[str, ReportLayout] = {
    SCENARIO_REPORT: ReportLayout(
        layout_id=SCENARIO_REPORT,
        schema=_load_json("scenario_report.schema.json"),
        example=_load_json("scenario_report.example.json"),
        _metadata_extractor=_scenario_metadata,
    ),
    ASSESSMENT_REPORT: ReportLayout(
        layout_id=ASSESSMENT_REPORT,
        schema=_load_json("assessment_report.schema.json"),
        example=_load_json("assessment_report.example.json"),
        _metadata_extractor=_assessment_metadata,
    ),
}


def get_report_layout(layout_id: str) -> ReportLayout:
    """Return the :class:`ReportLayout` for ``layout_id``.

    Raises :class:`UnknownReportLayout` if no layout is registered under
    that id (callers that persist should surface this rather than write an
    unrenderable body).
    """
    try:
        return _LAYOUTS[layout_id]
    except KeyError as e:
        raise UnknownReportLayout(
            f"Unknown report layout {layout_id!r}. Known layouts: "
            f"{sorted(_LAYOUTS)}."
        ) from e


def list_report_layouts() -> list[ReportLayout]:
    """Return all registered layouts, in registration order."""
    return list(_LAYOUTS.values())


def detect_layout_id(body: dict[str, Any]) -> str | None:
    """Best-effort layout id from a report body, or ``None``.

    Covers both envelope shapes: a top-level ``report_layout``
    (assessment / persist_report-authored) and a nested
    ``metadata.report_layout`` (scenario-run authored).
    """
    if not isinstance(body, dict):
        return None
    layout = body.get("report_layout")
    if layout:
        return str(layout)
    meta = body.get("metadata")
    if isinstance(meta, dict) and meta.get("report_layout"):
        return str(meta["report_layout"])
    return None


def extract_report_metadata(body: dict[str, Any]) -> dict[str, str | None]:
    """Detect a stored body's layout and extract its display metadata.

    The read-path entry point: given any report body (including legacy or
    unregistered shapes the read tools encounter), return ``{"name",
    "description", "layout"}``. A registered layout's own extractor is used
    when the layout is known; otherwise a permissive fallback pulls a name
    from whichever of the common title fields is present, so the read tools
    never crash on an unfamiliar body.
    """
    layout_id = detect_layout_id(body)
    if layout_id and layout_id in _LAYOUTS:
        return _LAYOUTS[layout_id].extract_metadata(body)
    # Unknown / unspecified layout: mirror the old defensive read behavior.
    name = (
        body.get("report_name") or body.get("title") or body.get("report_description")
    )
    if not name:
        meta = body.get("metadata")
        if isinstance(meta, dict):
            name = meta.get("report_description")
    return {
        "name": str(name) if name else None,
        "description": str(name) if name else None,
        "layout": layout_id,
    }
