"""Tests for transform_correct_sql_dialect and transform_correct_workflow."""

import json
import pytest
import pandas as pd

from common_core.data_classes.base_classes import (
    ServiceConfig,
    ServiceData,
    ServiceMessage,
)
from common_core.tools.calculate_sql_tools import (
    _correct_sql_dialect,
    _validate_workflow_structure,
    transform_correct_sql_dialect,
    transform_correct_workflow,
)


# ---------------------------------------------------------------------------
# _correct_sql_dialect unit tests
# ---------------------------------------------------------------------------


class TestCorrectSqlDialect:
    """Tests for the low-level regex correction function."""

    def test_dateadd_negative(self):
        sql = "SELECT * FROM t WHERE d >= DATEADD('d', -90, CURRENT_DATE())"
        fixed, changes = _correct_sql_dialect(sql)
        assert "DATEADD" not in fixed
        assert "INTERVAL '-90 days'" in fixed
        assert "CURRENT_DATE" in fixed
        assert len(changes) >= 1

    def test_dateadd_positive(self):
        sql = "DATEADD('d', 30, CURRENT_DATE())"
        fixed, _ = _correct_sql_dialect(sql)
        assert "INTERVAL '30 days'" in fixed

    def test_current_date_parens(self):
        sql = "WHERE d > CURRENT_DATE()"
        fixed, changes = _correct_sql_dialect(sql)
        assert "CURRENT_DATE()" not in fixed
        assert "CURRENT_DATE" in fixed
        assert len(changes) >= 1

    def test_getdate(self):
        sql = "WHERE d > GETDATE()"
        fixed, _ = _correct_sql_dialect(sql)
        assert "NOW()" in fixed
        assert "GETDATE" not in fixed

    def test_isnull(self):
        sql = "SELECT ISNULL(col, 'default') FROM t"
        fixed, _ = _correct_sql_dialect(sql)
        assert "COALESCE(col" in fixed
        assert "ISNULL" not in fixed

    def test_nvl(self):
        sql = "SELECT NVL(col, 0) FROM t"
        fixed, _ = _correct_sql_dialect(sql)
        assert "COALESCE(col" in fixed

    def test_len(self):
        sql = "WHERE LEN(name) > 10"
        fixed, _ = _correct_sql_dialect(sql)
        assert "LENGTH(name)" in fixed
        assert "LEN(" not in fixed

    def test_charindex(self):
        sql = "WHERE CHARINDEX('@', email) > 0"
        fixed, _ = _correct_sql_dialect(sql)
        assert "POSITION('@' IN email)" in fixed

    def test_select_top(self):
        sql = "SELECT TOP 10 Id, Name FROM Account"
        fixed, changes = _correct_sql_dialect(sql)
        assert "TOP" not in fixed
        assert "LIMIT 10" in fixed

    def test_no_op_on_valid_postgresql(self):
        sql = "SELECT id FROM staging.Account WHERE date > CURRENT_DATE - INTERVAL '7 days' LIMIT 100"
        fixed, changes = _correct_sql_dialect(sql)
        assert fixed == sql
        assert changes == []

    def test_compound_fixes(self):
        sql = "SELECT TOP 5 ISNULL(Name, '') FROM t WHERE d >= DATEADD('d', -7, CURRENT_DATE())"
        fixed, changes = _correct_sql_dialect(sql)
        assert "COALESCE" in fixed
        assert "INTERVAL" in fixed
        assert "LIMIT 5" in fixed
        assert "TOP" not in fixed
        assert "DATEADD" not in fixed
        assert len(changes) >= 3


# ---------------------------------------------------------------------------
# transform_correct_sql_dialect tool tests
# ---------------------------------------------------------------------------


class TestTransformCorrectSqlDialect:
    """Tests for the @define_tool wrapper."""

    def test_corrects_column(self):
        df = pd.DataFrame(
            {
                "query": [
                    "SELECT * FROM t WHERE d >= DATEADD('d', -30, CURRENT_DATE())",
                    "SELECT id FROM t LIMIT 10",
                ]
            }
        )
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"sql_column_name": "query"},
        )

        result = transform_correct_sql_dialect(msg=msg, config=config)
        out_df = result.data["output"].dataframe

        assert "DATEADD" not in out_df["query"].iloc[0]
        assert "INTERVAL" in out_df["query"].iloc[0]
        # Second row should be unchanged
        assert out_df["query"].iloc[1] == "SELECT id FROM t LIMIT 10"
        assert out_df["sql_dialect_changes"].iloc[1] == []

    def test_missing_column_raises(self):
        df = pd.DataFrame({"other": ["x"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"sql_column_name": "query"},
        )
        with pytest.raises(ValueError, match="sql_column_name.*not in"):
            transform_correct_sql_dialect(msg=msg, config=config)


# ---------------------------------------------------------------------------
# transform_correct_workflow tool tests
# ---------------------------------------------------------------------------


def _make_workflow(nodes):
    """Build a minimal Argo workflow JSON with the given task list."""
    return json.dumps(
        {
            "apiVersion": "argoproj.io/v1alpha1",
            "kind": "Workflow",
            "spec": {
                "entrypoint": "main",
                "templates": [
                    {
                        "name": "main",
                        "dag": {"tasks": nodes},
                    }
                ],
            },
        }
    )


def _make_retrieve_node(name, sql):
    """Build a retrieve_database_data task node with the given SQL."""
    config = json.dumps(
        {
            "input_sources": {},
            "parameters": {
                "database_connection_name": "POSTGRES",
                "database_sql_query": sql,
            },
        }
    )
    return {
        "name": name,
        "templateRef": {"name": "eai-tools", "template": "eai-tools"},
        "arguments": {
            "parameters": [
                {"name": "config", "value": config},
                {"name": "node_type", "value": "retrieve_database_data"},
                {"name": "dependencies", "value": "[]"},
            ]
        },
    }


def _make_filter_node(name, filter_value):
    """Build a retrieve node with a database_filter_list containing the given filter value."""
    config = json.dumps(
        {
            "input_sources": {},
            "parameters": {
                "database_connection_name": "POSTGRES",
                "database_table_name": "staging.Account",
                "database_filter_list": [
                    {
                        "filter_column_name": "LastActivityDate",
                        "filter_operator": ">=",
                        "filter_column_value": filter_value,
                    }
                ],
            },
        }
    )
    return {
        "name": name,
        "templateRef": {"name": "eai-tools", "template": "eai-tools"},
        "arguments": {
            "parameters": [
                {"name": "config", "value": config},
                {"name": "node_type", "value": "retrieve_database_data"},
                {"name": "dependencies", "value": "[]"},
            ]
        },
    }


class TestTransformCorrectWorkflow:
    """Tests for the workflow-level correction tool."""

    def test_fixes_sql_in_retrieve_node(self):
        wf = _make_workflow(
            [
                _make_retrieve_node(
                    "fetch-data",
                    "SELECT Id FROM Account WHERE d >= DATEADD('d', -90, CURRENT_DATE())",
                ),
            ]
        )
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        out_wf = json.loads(out_df["workflow"].iloc[0])

        # Extract the corrected SQL
        task = out_wf["spec"]["templates"][0]["dag"]["tasks"][0]
        cfg = json.loads(
            next(
                p["value"]
                for p in task["arguments"]["parameters"]
                if p["name"] == "config"
            )
        )
        sql = cfg["parameters"]["database_sql_query"]
        assert "DATEADD" not in sql
        assert "INTERVAL" in sql
        assert len(out_df["workflow_corrections"].iloc[0]) == 1

    def test_fixes_filter_list_values(self):
        wf = _make_workflow(
            [
                _make_filter_node("fetch-leads", "DATEADD('d', -7, CURRENT_DATE())"),
            ]
        )
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        out_wf = json.loads(out_df["workflow"].iloc[0])

        task = out_wf["spec"]["templates"][0]["dag"]["tasks"][0]
        cfg = json.loads(
            next(
                p["value"]
                for p in task["arguments"]["parameters"]
                if p["name"] == "config"
            )
        )
        val = cfg["parameters"]["database_filter_list"][0]["filter_column_value"]
        assert "DATEADD" not in val
        assert "INTERVAL" in val

    def test_skips_non_retrieve_nodes(self):
        node = {
            "name": "apply-formula",
            "templateRef": {"name": "eai-tools", "template": "eai-tools"},
            "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": json.dumps(
                            {
                                "input_sources": {"input": "x.output"},
                                "parameters": {
                                    "dataframe_formula": "DATEADD is not SQL here"
                                },
                            }
                        ),
                    },
                    {"name": "node_type", "value": "transform_apply_formula"},
                    {"name": "dependencies", "value": "[]"},
                ]
            },
        }
        wf = _make_workflow([node])
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        # No changes since node_type != retrieve_database_data
        assert out_df["workflow_corrections"].iloc[0] == []

    def test_invalid_json_skipped(self):
        df = pd.DataFrame({"workflow": ["not valid json"]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        assert out_df["workflow"].iloc[0] == "not valid json"
        assert out_df["workflow_corrections"].iloc[0] == []

    def test_no_op_on_valid_workflow(self):
        wf = _make_workflow(
            [
                _make_retrieve_node(
                    "fetch-data",
                    "SELECT Id FROM staging.Account WHERE d > CURRENT_DATE - INTERVAL '7 days'",
                ),
            ]
        )
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        assert out_df["workflow_corrections"].iloc[0] == []


# ---------------------------------------------------------------------------
# _validate_workflow_structure unit tests
# ---------------------------------------------------------------------------


class TestValidateWorkflowStructure:
    """Tests for structural validation of DAG tasks."""

    def _make_task(
        self, name, deps=None, input_sources=None, node_type="transform_apply_formula"
    ):
        config = json.dumps(
            {
                "input_sources": input_sources or {},
                "parameters": {},
            }
        )
        return {
            "name": name,
            "templateRef": {"name": "eai-tools", "template": "eai-tools"},
            "arguments": {
                "parameters": [
                    {"name": "config", "value": config},
                    {"name": "node_type", "value": node_type},
                    {"name": "dependencies", "value": json.dumps(deps or [])},
                ]
            },
            "dependencies": deps or [],
        }

    def test_valid_linear_chain(self):
        tasks = [
            self._make_task("a"),
            self._make_task("b", deps=["a"], input_sources={"input": "a.output"}),
            self._make_task("c", deps=["b"], input_sources={"input": "b.output"}),
        ]
        issues = _validate_workflow_structure(tasks)
        errors = [i for i in issues if i["severity"] == "error"]
        assert errors == []

    def test_missing_dependency(self):
        tasks = [
            self._make_task("a"),
            self._make_task("b", deps=["a", "nonexistent"]),
        ]
        issues = _validate_workflow_structure(tasks)
        errors = [i for i in issues if i["severity"] == "error"]
        assert len(errors) == 1
        assert "nonexistent" in errors[0]["issue"]

    def test_broken_input_source_reference(self):
        tasks = [
            self._make_task("a"),
            self._make_task(
                "b", deps=["a"], input_sources={"input": "missing_node.output"}
            ),
        ]
        issues = _validate_workflow_structure(tasks)
        errors = [i for i in issues if i["severity"] == "error"]
        assert len(errors) == 1
        assert "missing_node" in errors[0]["issue"]

    def test_dependency_mismatch_warning(self):
        """Top-level deps differ from config deps parameter."""
        task = self._make_task("b", deps=["a"])
        # Override the config dependencies to differ
        for p in task["arguments"]["parameters"]:
            if p["name"] == "dependencies":
                p["value"] = json.dumps(["a", "c"])
        tasks = [self._make_task("a"), task]
        issues = _validate_workflow_structure(tasks)
        warnings = [i for i in issues if i["severity"] == "warning"]
        assert any("differ from config" in w["issue"] for w in warnings)

    def test_no_issues_on_clean_dag(self):
        tasks = [
            self._make_task("fetch", input_sources={}),
            self._make_task(
                "transform", deps=["fetch"], input_sources={"input": "fetch.output"}
            ),
            self._make_task(
                "export",
                deps=["transform"],
                input_sources={"input": "transform.output"},
            ),
        ]
        issues = _validate_workflow_structure(tasks)
        assert issues == []


# ---------------------------------------------------------------------------
# transform_correct_workflow — structural validation integration
# ---------------------------------------------------------------------------


class TestTransformCorrectWorkflowStructure:
    """Tests for structural validation in the combined tool."""

    def test_reports_issues_column(self):
        node_with_bad_ref = {
            "name": "bad-node",
            "templateRef": {"name": "eai-tools", "template": "eai-tools"},
            "arguments": {
                "parameters": [
                    {
                        "name": "config",
                        "value": json.dumps(
                            {
                                "input_sources": {"input": "ghost.output"},
                                "parameters": {},
                            }
                        ),
                    },
                    {"name": "node_type", "value": "transform_apply_formula"},
                    {"name": "dependencies", "value": '["ghost"]'},
                ]
            },
            "dependencies": ["ghost"],
        }
        wf = _make_workflow([node_with_bad_ref])
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow"},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        issues = out_df["workflow_issues"].iloc[0]
        errors = [i for i in issues if i["severity"] == "error"]
        assert len(errors) >= 1
        assert any("ghost" in e["issue"] for e in errors)

    def test_can_disable_validation(self):
        wf = _make_workflow(
            [
                {
                    "name": "bad",
                    "templateRef": {"name": "eai-tools", "template": "eai-tools"},
                    "arguments": {
                        "parameters": [
                            {
                                "name": "config",
                                "value": json.dumps(
                                    {
                                        "input_sources": {"input": "nope.output"},
                                        "parameters": {},
                                    }
                                ),
                            },
                            {"name": "node_type", "value": "x"},
                            {"name": "dependencies", "value": '["nope"]'},
                        ]
                    },
                    "dependencies": ["nope"],
                }
            ]
        )
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={
                "workflow_column_name": "workflow",
                "validate_structure": False,
            },
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        assert out_df["workflow_issues"].iloc[0] == []

    def test_can_disable_sql_fix(self):
        wf = _make_workflow(
            [
                _make_retrieve_node(
                    "fetch",
                    "SELECT * FROM t WHERE d >= DATEADD('d', -7, CURRENT_DATE())",
                ),
            ]
        )
        df = pd.DataFrame({"workflow": [wf]})
        msg = ServiceMessage(data={"input": ServiceData(uri="test", dataframe=df)})
        config = ServiceConfig(
            input_sources={"input": "input"},
            parameters={"workflow_column_name": "workflow", "fix_sql": False},
        )

        result = transform_correct_workflow(msg=msg, config=config)
        out_df = result.data["output"].dataframe
        # SQL not fixed
        assert out_df["workflow_corrections"].iloc[0] == []
        # But the original DATEADD is still in the workflow
        assert "DATEADD" in out_df["workflow"].iloc[0]
