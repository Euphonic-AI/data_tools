# standard library

# third-party
import pandas as pd
import pytest

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.transform_filter_dataframe import transform_filter_dataframe


def test_transform_filter_dataframe():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/simple.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": "col1 == 1"},
    )
    results = transform_filter_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 2)
    assert results.data["output"].dataframe["col1"].tolist() == [1]


def test_transform_filter_dataframe_text_functions():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/filter-text.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": "email.find('@org047.example.com') != -1"},
    )
    results = transform_filter_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (1, 3)
    assert results.data["output"].dataframe["email"].tolist() == [
        "jon@org047.example.com"
    ]


def test_transform_filter_dataframe_zero_rows():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/empty.csv"),
        }
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": "1 == 1"},
    )
    results = transform_filter_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (0, 0)


def test_transform_filter_dataframe_nan():
    msg = ServiceMessage(
        data={
            "input": ServiceData.from_uri("./tests/data/contact-events.csv"),
        }
    )
    formula = 'email != "" and event_name != "" and pd.isna(event_name) == False and pd.isna(email) == False'
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": formula},
    )
    results = transform_filter_dataframe(msg, config)
    assert results.data["output"].dataframe is not None
    assert results.data["output"].dataframe.shape == (100, 9)


def test_transform_filter_dataframe_with_special_column_names():
    """
    Tests that transform_filter_dataframe correctly handles columns with special characters
    by converting them to underscore-separated versions.
    """
    # Create DataFrame with special characters in column names
    initial_data = [
        {
            "user-id": 1,
            "user.type": "admin",
            "access level": "full",
            "is@active": True,
            "last-login": "2024-01-15",
            "days(since)": 5,
        },
        {
            "user-id": 2,
            "user.type": "regular",
            "access level": "limited",
            "is@active": True,
            "last-login": "2024-01-10",
            "days(since)": 10,
        },
        {
            "user-id": 3,
            "user.type": "admin",
            "access level": "full",
            "is@active": False,
            "last-login": "2023-12-01",
            "days(since)": 50,
        },
        {
            "user-id": 4,
            "user.type": "regular",
            "access level": "limited",
            "is@active": True,
            "last-login": "2024-01-18",
            "days(since)": 2,
        },
    ]
    input_df = pd.DataFrame(initial_data)

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Filter using columns with special characters
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "user_type == 'admin' and is_active == True",
        },
    )

    results1 = transform_filter_dataframe(msg, config1)
    output_df1 = results1.data["output"].dataframe

    assert output_df1 is not None
    assert len(output_df1) == 1
    assert output_df1["user-id"].iloc[0] == 1

    # Test 2: Complex filter with multiple special character columns
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "access_level == 'limited' and days_since_ < 15",
        },
    )

    results2 = transform_filter_dataframe(msg, config2)
    output_df2 = results2.data["output"].dataframe

    assert output_df2 is not None
    assert len(output_df2) == 2
    assert set(output_df2["user-id"].tolist()) == {2, 4}

    # Test 3: Filter with string operations on special character columns
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "last_login.startswith('2024') and is_active",
        },
    )

    results3 = transform_filter_dataframe(msg, config3)
    output_df3 = results3.data["output"].dataframe

    assert output_df3 is not None
    assert len(output_df3) == 3
    assert set(output_df3["user-id"].tolist()) == {1, 2, 4}

    # Test 4: Numeric comparisons with special character columns
    config4 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "user_id >= 2 and days_since_ >= 10",
        },
    )

    results4 = transform_filter_dataframe(msg, config4)
    output_df4 = results4.data["output"].dataframe

    assert output_df4 is not None
    assert len(output_df4) == 2
    assert set(output_df4["user-id"].tolist()) == {2, 3}

    # Test 5: Combined conditions with special characters
    config5 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "(user_type == 'admin' or days_since_ <= 5) and is_active",
        },
    )

    results5 = transform_filter_dataframe(msg, config5)
    output_df5 = results5.data["output"].dataframe

    assert output_df5 is not None
    assert len(output_df5) == 2
    assert set(output_df5["user-id"].tolist()) == {1, 4}


def test_transform_filter_dataframe_ignore_errors_marks_failing_row():
    """
    Regression test: with ignore_errors=True, a row whose formula
    raises should be marked True (kept) against its own index, not against the
    value of its first column (which pointed .at at the wrong row and silently
    corrupted the output).
    """
    input_df = pd.DataFrame({"val": [1, 2, 3]})

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "1 / (val - 2) > 0",
            "dataframe_ignore_errors_bool": True,
        },
    )

    results = transform_filter_dataframe(msg, config)
    output_df = results.data["output"].dataframe

    assert output_df is not None
    # val=1 -> -1.0, dropped; val=2 -> raises, kept via ignore_errors; val=3 -> 1.0, kept
    assert output_df["val"].tolist() == [2, 3]


def test_transform_filter_dataframe_with_ast_module():
    """
    Tests that the ast module is available for use in filter formulas.
    """
    # Create DataFrame with string representations that can be evaluated
    initial_data = [
        {"id": 1, "tags": "[1, 2, 3]", "metadata": "{'priority': 'high'}"},
        {"id": 2, "tags": "[4, 5]", "metadata": "{'priority': 'low'}"},
        {"id": 3, "tags": "[1, 5, 9]", "metadata": "{'priority': 'high'}"},
        {"id": 4, "tags": "[2, 4, 6]", "metadata": "{'priority': 'medium'}"},
    ]
    input_df = pd.DataFrame(initial_data)

    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df)}
    )

    # Test 1: Filter using ast.literal_eval to check list membership
    config1 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "1 in ast.literal_eval(tags)",
        },
    )

    results1 = transform_filter_dataframe(msg, config1)
    output_df1 = results1.data["output"].dataframe

    assert output_df1 is not None
    assert len(output_df1) == 2
    assert set(output_df1["id"].tolist()) == {1, 3}

    # Test 2: Filter using ast.literal_eval to check dict values
    config2 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "ast.literal_eval(metadata).get('priority') == 'high'",
        },
    )

    results2 = transform_filter_dataframe(msg, config2)
    output_df2 = results2.data["output"].dataframe

    assert output_df2 is not None
    assert len(output_df2) == 2
    assert set(output_df2["id"].tolist()) == {1, 3}

    # Test 3: Filter using ast.literal_eval with list length check
    config3 = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_formula": "len(ast.literal_eval(tags)) > 2",
        },
    )

    results3 = transform_filter_dataframe(msg, config3)
    output_df3 = results3.data["output"].dataframe

    assert output_df3 is not None
    assert len(output_df3) == 3
    assert set(output_df3["id"].tolist()) == {1, 3, 4}


_DANGEROUS_FILTERS = [
    "open('/etc/passwd').read() == ''",
    "exec('x=1') or True",
    "eval('1+1') == 2",
    "getattr({}, 'update') is None",
    "globals() == {}",
]
# Note: ``__import__`` is intentionally NOT blocked — Python's eval needs
# it on ``__builtins__`` for stdlib lazy imports (e.g. datetime strftime).
# See _SAFE_BUILTINS comment in tool_utilities.py for the full rationale.


@pytest.mark.parametrize("formula", _DANGEROUS_FILTERS)
def test_filter_dataframe_blocks_dangerous_builtins(formula):
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": formula},
    )
    with pytest.raises(NameError):
        transform_filter_dataframe(msg, config)


@pytest.mark.parametrize(
    "formula,expected_rows",
    [
        ("abs(col1) > 0", 3),
        ("len(col2) > 0", 3),
        ("min(col1, 2) == 1", 1),
        ("max(col1, 2) == 2", 2),
        ("int(col1) == 1", 1),
        ("bool(col1)", 3),
        ("any([col1 == 1])", 1),
        ("all([col1 > 0])", 3),
        ("isinstance(col2, str)", 3),
    ],
)
def test_filter_dataframe_safe_builtins_available(formula, expected_rows):
    msg = ServiceMessage(
        data={"input": ServiceData.from_uri("./tests/data/simple.csv")}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={"dataframe_formula": formula},
    )
    results = transform_filter_dataframe(msg, config)
    assert len(results.data["output"].dataframe) == expected_rows
