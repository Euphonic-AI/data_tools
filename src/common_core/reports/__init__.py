"""Report layouts owned as one deep module (see ADR-CR-0009).

The public interface lives in :mod:`common_core.reports.layouts` — import
from there (``from common_core.reports.layouts import get_report_layout``).
Everything layout-shaped (schema text, the assessment-vs-scenario envelope
quirk, validation, metadata extraction) lives behind it, so adding a report
variety is a schema + renderer change and never a ``persist_report`` change.
"""
