"""Unit tests for the report-layouts deep module.

Exercises the public interface (``get_report_layout`` /
``list_report_layouts`` / ``ReportLayout`` / ``extract_report_metadata``)
rather than internals — the schema text, envelope quirks, and validator
are implementation details hidden behind it. No DB, no I/O.
"""

# Standard Library
import copy

# Third-Party
import pytest

# Local
from common_core.reports.layouts import (
    ASSESSMENT_REPORT,
    SCENARIO_REPORT,
    ReportValidationError,
    UnknownReportLayout,
    detect_layout_id,
    extract_report_metadata,
    get_report_layout,
    list_report_layouts,
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_lists_both_layouts():
    ids = {layout.layout_id for layout in list_report_layouts()}
    assert ids == {SCENARIO_REPORT, ASSESSMENT_REPORT}


def test_get_report_layout_unknown_raises():
    with pytest.raises(UnknownReportLayout):
        get_report_layout("does_not_exist")


def test_schema_is_plain_json_serializable():
    import json

    for layout in list_report_layouts():
        # Round-trips cleanly → it's plain JSON-Schema, not a Python object.
        assert json.loads(json.dumps(layout.schema)) == layout.schema


# ---------------------------------------------------------------------------
# Examples validate against their own schema
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layout_id", [SCENARIO_REPORT, ASSESSMENT_REPORT])
def test_canonical_example_validates(layout_id):
    layout = get_report_layout(layout_id)
    # Must not raise.
    layout.validate(layout.example)


# ---------------------------------------------------------------------------
# scenario_report validation
# ---------------------------------------------------------------------------


def _scenario_body():
    return copy.deepcopy(get_report_layout(SCENARIO_REPORT).example)


def test_scenario_rejects_missing_report():
    layout = get_report_layout(SCENARIO_REPORT)
    body = _scenario_body()
    del body["report"]
    with pytest.raises(ReportValidationError) as exc:
        layout.validate(body)
    assert "report" in str(exc.value)


def test_scenario_rejects_missing_kpi_1():
    layout = get_report_layout(SCENARIO_REPORT)
    body = _scenario_body()
    body["report"] = {}  # kpi_1 is required
    with pytest.raises(ReportValidationError) as exc:
        layout.validate(body)
    assert "kpi_1" in str(exc.value)


def test_scenario_rejects_missing_metadata_field():
    layout = get_report_layout(SCENARIO_REPORT)
    body = _scenario_body()
    del body["metadata"]["report_plan"]  # required
    with pytest.raises(ReportValidationError) as exc:
        layout.validate(body)
    assert "report_plan" in str(exc.value)


def test_scenario_rejects_wrong_type_for_grid():
    layout = get_report_layout(SCENARIO_REPORT)
    body = _scenario_body()
    body["report"]["kpi_1"]["interactiveResultGrid"] = "not-an-array"
    with pytest.raises(ReportValidationError) as exc:
        layout.validate(body)
    assert "interactiveResultGrid" in str(exc.value)


def test_scenario_rejects_kpi_missing_required_field():
    layout = get_report_layout(SCENARIO_REPORT)
    body = _scenario_body()
    del body["report"]["kpi_1"]["chart_data"]  # required on each kpi
    with pytest.raises(ReportValidationError):
        layout.validate(body)


def test_validate_rejects_empty_and_non_dict():
    layout = get_report_layout(SCENARIO_REPORT)
    with pytest.raises(ReportValidationError):
        layout.validate({})
    with pytest.raises(ReportValidationError):
        layout.validate([1, 2, 3])


# ---------------------------------------------------------------------------
# assessment_report validation
# ---------------------------------------------------------------------------


def test_assessment_rejects_missing_sections():
    layout = get_report_layout(ASSESSMENT_REPORT)
    body = copy.deepcopy(layout.example)
    del body["report_sections"]
    with pytest.raises(ReportValidationError) as exc:
        layout.validate(body)
    assert "report_sections" in str(exc.value)


def test_assessment_rejects_wrong_layout_enum():
    layout = get_report_layout(ASSESSMENT_REPORT)
    body = copy.deepcopy(layout.example)
    body["report_layout"] = "scenario_report"  # enum is assessment_report only
    with pytest.raises(ReportValidationError):
        layout.validate(body)


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------


def test_scenario_extract_metadata():
    layout = get_report_layout(SCENARIO_REPORT)
    meta = layout.extract_metadata(layout.example)
    assert meta["layout"] == SCENARIO_REPORT
    assert meta["name"] == (
        "Account naming consistency between Salesforce and the data warehouse."
    )
    assert meta["description"] == meta["name"]


def test_assessment_extract_metadata():
    layout = get_report_layout(ASSESSMENT_REPORT)
    meta = layout.extract_metadata(layout.example)
    assert meta["layout"] == ASSESSMENT_REPORT
    assert meta["name"] == "Lead Volume Decline — Paid Search"
    assert meta["description"] == meta["name"]


# ---------------------------------------------------------------------------
# detect_layout_id / extract_report_metadata (read path)
# ---------------------------------------------------------------------------


def test_detect_layout_top_level_and_nested():
    assert detect_layout_id({"report_layout": "assessment_report"}) == (
        "assessment_report"
    )
    assert (
        detect_layout_id({"metadata": {"report_layout": "scenario_report"}})
        == "scenario_report"
    )
    assert detect_layout_id({"no": "layout"}) is None


def test_extract_report_metadata_dispatches_by_layout():
    scenario = get_report_layout(SCENARIO_REPORT).example
    meta = extract_report_metadata(scenario)
    assert meta["layout"] == SCENARIO_REPORT
    assert meta["name"]


def test_extract_report_metadata_unknown_shape_falls_back():
    # A legacy/unregistered body still yields a best-effort name + null layout.
    meta = extract_report_metadata({"title": "Legacy Report"})
    assert meta["name"] == "Legacy Report"
    assert meta["layout"] is None
