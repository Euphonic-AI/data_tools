# standard library
import pytest

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools import tools

# --- Test Setup ---
sample_data = {
    "date": pd.to_datetime(
        [
            "2023-01-15",
            "2023-01-15",
            "2023-02-10",
            "2023-02-10",
            "2023-01-15",
            "2023-02-10",
        ]
    ),
    "region": ["North", "South", "North", "North", "South", "South"],
    "product": ["Laptop", "Tablet", "Tablet", "Laptop", "Laptop", "Tablet"],
    "sales": [1200, 450, 400, 1350, 1100, 500],  # Adjusted sales
    "quantity": [1, 2, 1, 1, 1, 3],  # Adjusted quantity
}
input_df = pd.DataFrame(sample_data)

# --- Test Functions ---


def test_transform_pivot_dataframe_basic_sum():
    """Tests basic pivoting with sum aggregation."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df.copy())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_index_column_names_list": ["date"],
            "dataframe_columns_column_names_list": ["region"],
            "dataframe_values_column_names_list": ["sales"],
            "dataframe_aggfunc_dict": {"sales": "sum"},
            "dataframe_reset_index_bool": True,
            "dataframe_fill_value": 0,  # Fill NaNs resulting from pivot
        },
    )
    results = tools["transform_pivot_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # print("\nBasic Sum Pivot Result:\n", result) # Debug print
    assert list(result.columns) == ["date", "sales_North", "sales_South"]
    assert result.shape[0] == 2  # 2 unique dates
    assert (
        result.loc[result["date"] == pd.to_datetime("2023-01-15"), "sales_North"].iloc[
            0
        ]
        == 1200
    )
    assert result.loc[
        result["date"] == pd.to_datetime("2023-01-15"), "sales_South"
    ].iloc[0] == (
        450 + 1100
    )  # Summing South sales for 2023-01-15
    assert result.loc[
        result["date"] == pd.to_datetime("2023-02-10"), "sales_North"
    ].iloc[0] == (
        400 + 1350
    )  # Summing North sales for 2023-02-10
    assert (
        result.loc[result["date"] == pd.to_datetime("2023-02-10"), "sales_South"].iloc[
            0
        ]
        == 500
    )


def test_transform_pivot_dataframe_multi_index_mean():
    """Tests pivoting with multiple index columns and mean aggregation."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df.copy())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_index_column_names_list": ["date", "product"],
            "dataframe_columns_column_names_list": ["region"],
            "dataframe_values_column_names_list": ["sales"],
            "dataframe_aggfunc_dict": {
                "sales": "mean"
            },  # Pandas default, but explicit here
            "dataframe_reset_index_bool": True,
            "dataframe_fill_value": -1,  # Use a distinct fill value
        },
    )
    results = tools["transform_pivot_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # print("\nMulti Index Mean Pivot Result:\n", result) # Debug print
    assert list(result.columns) == ["date", "product", "sales_North", "sales_South"]
    assert result.shape[0] == 4  # 2 dates x 2 products = 4 unique combinations

    # Check specific mean values
    # 2023-01-15, Laptop
    val_1_N = result.loc[
        (result["date"] == pd.to_datetime("2023-01-15"))
        & (result["product"] == "Laptop"),
        "sales_North",
    ].iloc[0]
    val_1_S = result.loc[
        (result["date"] == pd.to_datetime("2023-01-15"))
        & (result["product"] == "Laptop"),
        "sales_South",
    ].iloc[0]
    assert val_1_N == 1200.0
    assert val_1_S == 1100.0

    # 2023-02-10, Tablet
    val_2_N = result.loc[
        (result["date"] == pd.to_datetime("2023-02-10"))
        & (result["product"] == "Tablet"),
        "sales_North",
    ].iloc[0]
    val_2_S = result.loc[
        (result["date"] == pd.to_datetime("2023-02-10"))
        & (result["product"] == "Tablet"),
        "sales_South",
    ].iloc[0]
    assert val_2_N == 400.0
    assert val_2_S == 500.0

    # Check a filled value (2023-01-15, Tablet, North)
    val_fill = result.loc[
        (result["date"] == pd.to_datetime("2023-01-15"))
        & (result["product"] == "Tablet"),
        "sales_North",
    ].iloc[0]
    assert val_fill == -1


def test_transform_pivot_dataframe_multi_value_aggdict_flatten():
    """Tests pivoting with multiple value columns, specific agg funcs per value, and flattened columns."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df.copy())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_index_column_names_list": ["region"],
            "dataframe_columns_column_names_list": ["product"],
            "dataframe_values_column_names_list": ["sales", "quantity"],
            "dataframe_aggfunc_dict": {"sales": "sum", "quantity": "mean"},
            "dataframe_reset_index_bool": True,
            "dataframe_flatten_columns_bool": True,  # Test flattening
            "dataframe_fill_value": 0,
        },
    )
    results = tools["transform_pivot_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # print("\nMulti Value AggDict Flatten Pivot Result:\n", result) # Debug print

    # Check flattened column names (order might vary slightly based on pandas version, but structure should be similar)
    expected_cols = [
        "region",
        "sales_Laptop",
        "sales_Tablet",
        "quantity_Laptop",
        "quantity_Tablet",
    ]
    assert set(result.columns) == set(
        expected_cols
    )  # Use set for order-insensitive check
    assert result.shape[0] == 2  # 2 regions

    # Check specific aggregated values
    # North region
    sales_L_N = result.loc[result["region"] == "North", "sales_Laptop"].iloc[0]
    sales_T_N = result.loc[result["region"] == "North", "sales_Tablet"].iloc[0]
    quant_L_N = result.loc[result["region"] == "North", "quantity_Laptop"].iloc[0]
    quant_T_N = result.loc[result["region"] == "North", "quantity_Tablet"].iloc[0]
    assert sales_L_N == (1200 + 1350)  # Sum of North Laptop sales
    assert sales_T_N == 400  # Sum of North Tablet sales
    assert quant_L_N == pytest.approx((1 + 1) / 2.0)  # Mean of North Laptop quantity
    assert quant_T_N == pytest.approx(1 / 1.0)  # Mean of North Tablet quantity

    # South region
    sales_L_S = result.loc[result["region"] == "South", "sales_Laptop"].iloc[0]
    sales_T_S = result.loc[result["region"] == "South", "sales_Tablet"].iloc[0]
    quant_L_S = result.loc[result["region"] == "South", "quantity_Laptop"].iloc[0]
    quant_T_S = result.loc[result["region"] == "South", "quantity_Tablet"].iloc[0]
    assert sales_L_S == 1100  # Sum of South Laptop sales
    assert sales_T_S == (450 + 500)  # Sum of South Tablet sales
    assert quant_L_S == pytest.approx(1 / 1.0)  # Mean of South Laptop quantity
    assert quant_T_S == pytest.approx((2 + 3) / 2.0)  # Mean of South Tablet quantity


def test_transform_pivot_dataframe_margins():
    """Tests pivoting with margins enabled."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df.copy())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_index_column_names_list": ["region"],
            "dataframe_columns_column_names_list": ["product"],
            "dataframe_values_column_names_list": ["sales"],
            "dataframe_aggfunc_dict": {"sales": "sum"},
            "dataframe_margins_bool": True,
            "dataframe_margins_name_str": "GrandTotal",  # Custom margins name
            "dataframe_reset_index_bool": True,  # Keep index reset for easier value checking
            "dataframe_fill_value": 0,
        },
    )
    results = tools["transform_pivot_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # print("\nMargins Pivot Result:\n", result) # Debug print

    # Check columns include the margin name
    assert list(result.columns) == [
        "region",
        "sales_Laptop",
        "sales_Tablet",
        "sales_GrandTotal",
    ]
    # Check rows include the margin name (since index was reset)
    assert "GrandTotal" in result["region"].tolist()
    assert result.shape == (3, 4)  # 2 regions + total row, 2 products + total col

    # Check total values
    total_laptop_sales = input_df["sales"][input_df["product"] == "Laptop"].sum()
    total_tablet_sales = input_df["sales"][input_df["product"] == "Tablet"].sum()
    total_sales = input_df["sales"].sum()

    # Check column totals (in the GrandTotal row)
    assert (
        result.loc[result["region"] == "GrandTotal", "sales_Laptop"].iloc[0]
        == total_laptop_sales
    )
    assert (
        result.loc[result["region"] == "GrandTotal", "sales_Tablet"].iloc[0]
        == total_tablet_sales
    )
    assert (
        result.loc[result["region"] == "GrandTotal", "sales_GrandTotal"].iloc[0]
        == total_sales
    )

    # Check row totals (in the GrandTotal column)
    north_total = input_df[input_df["region"] == "North"]["sales"].sum()
    south_total = input_df[input_df["region"] == "South"]["sales"].sum()
    assert (
        result.loc[result["region"] == "North", "sales_GrandTotal"].iloc[0]
        == north_total
    )
    assert (
        result.loc[result["region"] == "South", "sales_GrandTotal"].iloc[0]
        == south_total
    )


def test_transform_pivot_dataframe_no_reset_index():
    """Tests pivoting without resetting the index."""
    msg = ServiceMessage(
        data={"input": ServiceData(uri="about:blank", dataframe=input_df.copy())}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_index_column_names_list": ["region", "product"],  # Multi-index
            "dataframe_columns_column_names_list": ["date"],
            "dataframe_values_column_names_list": ["sales"],
            "dataframe_aggfunc_dict": "sum",
            "dataframe_reset_index_bool": False,  # Explicitly false
            "dataframe_fill_value": 0,
        },
    )
    results = tools["transform_pivot_dataframe"](msg, config)
    assert results.data["output"].dataframe is not None

    result = results.data["output"].dataframe
    # print("\nNo Reset Index Pivot Result:\n", result) # Debug print

    # Check index type and names
    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == ["region", "product"]

    # Check columns (should be the unique dates)
    expected_dates = pd.to_datetime(["2023-01-15", "2023-02-10"])
    assert len(result.columns) == len(expected_dates)
    # Convert columns to DatetimeIndex for reliable comparison
    assert pd.DatetimeIndex(
        [str(column).replace("sales_", "") for column in result.columns]
    ).equals(expected_dates)

    # Check a value using multi-index lookup
    assert result.loc[("North", "Laptop"), "sales_2023-01-15 00:00:00"] == 1200
    assert result.loc[("North", "Laptop"), "sales_2023-02-10 00:00:00"] == 1350
    assert result.loc[("South", "Tablet"), "sales_2023-01-15 00:00:00"] == 450
    assert result.loc[("South", "Tablet"), "sales_2023-02-10 00:00:00"] == 500
