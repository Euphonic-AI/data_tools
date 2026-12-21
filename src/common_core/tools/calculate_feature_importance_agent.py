"""Module for calculating feature importance using XGBoost and SHAP.

This module provides functionality to train XGBoost models and explain their
predictions using SHAP values, with automatic model type detection and
feature importance aggregation.
"""

# Standard Libraries
import base64
from logging import Logger
from typing import Any

# Third-party Libraries
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.model_selection import train_test_split

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

# Module-level constants
MISSING_TARGET_THRESHOLD_PCT = (
    50  # Threshold for raising error on missing target values
)
MIN_ROWS_REQUIRED = (
    50  # Minimum rows required for meaningful XGBoost feature importance
)
NANOSECONDS_PER_SECOND = 1_000_000_000  # For datetime to Unix timestamp conversion
DATETIME_COMPONENTS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
]  # Temporal features to extract from datetime columns
# Threshold for dropping high-cardinality categorical columns before one-hot encoding.
# 250 chosen because: (1) columns with 250+ categories likely represent IDs/codes with
# little predictive value, (2) one-hot encoding 250 categories across multiple columns
# can expand feature space by thousands, causing memory pressure during SHAP calculation,
# (3) provides reasonable headroom for legitimate categorical features (e.g., US states=50,
# countries=195, industry codes ~100-200).
MAX_CATEGORICAL_CARDINALITY = 250


def _encode_columns(columns: pd.Index) -> tuple[list[str], dict[str, Any]]:
    """
    Encode column names to be compatible with XGBoost by replacing forbidden characters.

    Args:
        columns: A pandas Index object containing the column names.

    Returns:
        A tuple containing:
        - A list of encoded column names.
        - A dictionary mapping encoded column names to their original names.
    """
    encoded_columns = []
    decode_map = {}

    for column in columns:
        # Encode the column name
        encoded_col = base64.b64encode(column.encode("utf-8")).decode("utf-8")
        encoded_columns.append(encoded_col)
        # Decode Map
        decode_map[encoded_col] = column
    return encoded_columns, decode_map


def _decode_feature(feature: str, decode_map: dict) -> str:
    """
    Decode column names that were encoded for XGBoost compatibility.

    Args:
        feature: A string containing the encoded column name.
        decode_map: A dictionary mapping encoded column names to their original names.

    Returns:
        A list of decoded column names.
    """
    if feature in decode_map:
        return decode_map[feature]
    raise ValueError(f"Unknown feature: {feature}")


def _filter_features(
    X: pd.DataFrame,
    y: pd.Series,
    logger: Logger,
    filter_univariate: bool = True,
    filter_perfect_collinearity: bool = True,
    collinearity_threshold: float = 0.9999,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Filter out problematic features that have no predictive value.

    Args:
        X: Feature DataFrame.
        y: Target series.
        logger: Logger instance.
        filter_univariate: Remove features with only one unique value (default: True).
        filter_perfect_collinearity: Remove features perfectly correlated with target (default: True).
        collinearity_threshold: Threshold for perfect correlation (default: 0.9999).

    Returns:
        A tuple containing:
        - Filtered feature DataFrame.
        - Dictionary with keys 'univariate' and 'perfect_collinearity' containing lists of removed feature names.
    """
    removed_features: dict[str, list[str]] = {
        "univariate": [],
        "perfect_collinearity": [],
    }
    X_filtered = X.copy()

    # Filter univariate features (constant columns)
    if filter_univariate:
        for col in X_filtered.columns:
            if X_filtered[col].nunique() <= 1:
                removed_features["univariate"].append(col)
                logger.info(
                    f"Removing univariate feature '{col}' (only {X_filtered[col].nunique()} unique value(s))"
                )

        if removed_features["univariate"]:
            X_filtered = X_filtered.drop(columns=removed_features["univariate"])

    # Filter features with perfect collinearity to target
    if filter_perfect_collinearity and not X_filtered.empty:
        # Calculate correlation with target for numeric features only
        numeric_cols = X_filtered.select_dtypes(include=[np.number]).columns.tolist()

        if numeric_cols:
            correlations = X_filtered[numeric_cols].corrwith(y).abs()

            for col in numeric_cols:
                if (
                    not pd.isna(correlations[col])
                    and correlations[col] >= collinearity_threshold
                ):
                    removed_features["perfect_collinearity"].append(col)
                    logger.info(
                        f"Removing feature '{col}' with perfect collinearity to target "
                        f"(correlation: {correlations[col]:.4f})"
                    )

            if removed_features["perfect_collinearity"]:
                X_filtered = X_filtered.drop(
                    columns=removed_features["perfect_collinearity"]
                )

    # Log summary
    total_removed = len(removed_features["univariate"]) + len(
        removed_features["perfect_collinearity"]
    )
    if total_removed > 0:
        logger.info(
            f"Feature filtering complete: {total_removed} feature(s) removed, "
            f"{len(X_filtered.columns)} feature(s) remaining"
        )

        if len(X_filtered.columns) == 1:
            logger.warning(
                "Only 1 feature remains after filtering. Model performance may be limited."
            )

    return X_filtered, removed_features


def _filter_high_cardinality_categoricals(
    X: pd.DataFrame,
    logger: Logger,
    max_cardinality: int = MAX_CATEGORICAL_CARDINALITY,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Filter out categorical columns with too many unique values.

    High-cardinality categorical columns cause memory issues during one-hot encoding
    and often provide little predictive value (e.g., IDs, codes, free-text fields).

    Args:
        X: Feature DataFrame.
        logger: Logger instance.
        max_cardinality: Maximum number of unique values allowed for categorical columns.

    Returns:
        A tuple containing:
        - Filtered DataFrame with high-cardinality categoricals removed.
        - List of removed column names.
    """
    removed_columns: list[str] = []

    # Identify categorical columns (object, string, or category dtype)
    categorical_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    for col in categorical_cols:
        n_unique = X[col].nunique()
        if n_unique > max_cardinality:
            removed_columns.append(col)
            logger.warning(
                f"Dropping high-cardinality categorical column '{col}' "
                f"({n_unique} unique values > {max_cardinality} max). "
                f"This prevents memory issues during one-hot encoding."
            )

    if removed_columns:
        X = X.drop(columns=removed_columns)
        logger.info(
            f"Removed {len(removed_columns)} high-cardinality categorical column(s), "
            f"{len(X.columns)} column(s) remaining"
        )

    return X, removed_columns


def _extract_datetime_features(
    X: pd.DataFrame, datetime_cols: list[str], logger: Logger
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Extract temporal features from datetime columns.

    For each datetime column, extracts year, month, day, hour, minute, and second
    as separate numeric features. Handles NaT (missing) values by propagating them
    as NaN in extracted features.

    Args:
        X: Feature DataFrame containing datetime columns.
        datetime_cols: List of datetime column names to extract features from.
        logger: Logger instance.

    Returns:
        A tuple containing:
        - DataFrame with datetime columns replaced by extracted features.
        - Dictionary mapping original datetime column names to lists of extracted feature names.
    """
    X_transformed = X.copy()
    datetime_feature_mapping: dict[str, list[str]] = {}

    for col in datetime_cols:
        extracted_features = []

        # Check for column name collisions before extraction
        for component in DATETIME_COMPONENTS:
            feature_name = f"{col}_{component}"
            if feature_name in X_transformed.columns and feature_name != col:
                raise ValueError(
                    f"Cannot extract datetime features from '{col}': "
                    f"Column '{feature_name}' already exists in the DataFrame. "
                    f"Please rename the existing column to avoid collision."
                )

        # Extract temporal components
        for component in DATETIME_COMPONENTS:
            feature_name = f"{col}_{component}"
            X_transformed[feature_name] = getattr(X_transformed[col].dt, component)
            extracted_features.append(feature_name)

        datetime_feature_mapping[col] = extracted_features

        # Drop original datetime column
        X_transformed = X_transformed.drop(columns=[col])

        logger.info(
            f"Extracted datetime features from '{col}': {', '.join(extracted_features)}"
        )

    return X_transformed, datetime_feature_mapping


def _empty_importance_response(metadata: dict) -> ServiceMessage:
    """Return an empty feature-importance ServiceMessage."""
    empty_df = pd.DataFrame(
        {"feature": pd.Series(dtype="object"), "importance": pd.Series(dtype="float64")}
    )
    return ServiceMessage(
        metadata=metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=empty_df)},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_target_column_name"],
    optional_parameters=[
        "model_type_str",
        "dataframe_test_split_ratio_float",
        "process_random_seed_int",
        "xgboost_hyperparameters_dict",
        "output_level_str",
        "fill_target_missing_value",
        "ignore_errors_return_empty",
        "filter_features_bool",
    ],
    category="calculate",
    display_name="Feature Importance Agent",
    parameter_types={
        "dataframe_target_column_name": "str",
        "model_type_str": "str",
        "dataframe_test_split_ratio_float": "float",
        "process_random_seed_int": "int",
        "xgboost_hyperparameters_dict": "dict",
        "output_level_str": "str",
        "fill_target_missing_value": "str",
        "ignore_errors_return_empty": "bool",
        "filter_features_bool": "bool",
    },
    parameter_enums={
        "model_type_str": ["classification", "regression"],
        "output_level_str": ["summary", "detail"],
    },
)
def calculate_feature_importance_agent(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("calculate_feature_importance_agent"),
) -> ServiceMessage:
    r"""
    Train an XGBoost model and explain its feature importance using SHAP.

    ## Function Description
    This function automates the process of training a model and explaining its predictions. It performs the following steps:
    1.  Prepares the data by separating features and the target.
    2.  Automatically handles datetime and timedelta columns:
        - Datetime columns: Extracts temporal features (year, month, day, hour, minute, second).
        - Timedelta columns: Converts to total seconds.
        - Datetime/timedelta targets: Converts to numeric (Unix timestamp or total seconds).
    3.  One-hot encodes categorical columns.
    4.  Aggregates the importance of extracted datetime features and one-hot encoded features back to their original parent columns.
    5.  Automatically detects if the task is classification or regression based on the target variable, unless specified.
    6.  Splits the data into training and testing sets.
    7.  Trains an XGBoost model (Classifier or Regressor).
    8.  Uses the trained model to calculate SHAP feature importances.
    9.  Returns a DataFrame of the original columns sorted by their aggregated importance.

    ### Required Input Sources:
    - dataframe: A ServiceData object containing the DataFrame for training.

    ### Required Parameters:
    - dataframe_target_column_name: The name of the column to be used as the target for prediction.

    ### Optional Parameters:
    - model_type_str: The type of problem ('classification' or 'regression'). If omitted, the function will auto-detect based on the target column's data type.
    - dataframe_test_split_ratio_float: The proportion of the dataset to include in the test split (default: 0.2).
    - process_random_seed_int: Seed for the random number generator for reproducibility (default: 42).
    - xgboost_hyperparameters_dict: A dictionary of hyperparameters to pass to the XGBoost model (e.g., {"n_estimators": 100, "max_depth": 3}).
    - output_level_str: The level of detail for the output ('summary' or 'detail'). 'summary' aggregates importance by original column, while 'detail' shows importance for each one-hot encoded feature. (default: 'summary').
    - fill_target_missing_value: Value to use for filling missing values in the target column. Must match target data type (int/float for numeric, str for categorical). If not provided, rows with missing targets are dropped if <50% missing, or an error is raised if ≥50% missing.
    - ignore_errors_return_empty: Boolean flag to return an empty DataFrame instead of raising any error during execution. Useful for batch processing where individual failures should not halt the pipeline (default: False).
    - filter_features_bool: Enable automatic filtering of problematic features including univariate features (constant values) and features with perfect collinearity to the target (correlation ≥0.9999). Helps prevent overfitting and improves model interpretability (default: True).

    ### Returns:
        ServiceMessage: A new message containing a DataFrame of the SHAP feature importances, sorted from most to least important.
        The output DataFrame will have columns for 'feature' and 'importance'.

    ## Automatic Type Handling

    ### Datetime Columns
    Datetime columns (datetime64) are automatically detected and converted to temporal features:
    - `column_year`, `column_month`, `column_day`, `column_hour`, `column_minute`, `column_second`
    - In 'summary' output mode, importance scores are aggregated back to the original column name
    - In 'detail' output mode, individual temporal features are shown
    - Missing datetime values (NaT) are propagated as NaN in extracted features

    ### Timedelta Columns
    Timedelta columns (timedelta64) are automatically converted to total seconds (float).

    ### Datetime/Timedelta Targets
    If the target column is datetime or timedelta type, it is automatically converted to numeric:
    - Datetime: Unix timestamp (seconds since epoch)
    - Timedelta: Total seconds

    ### Error Handling:
    - When ignore_errors_return_empty=False (default): raises on any error (ValueError, KeyError, etc.)
    - When ignore_errors_return_empty=True: catches all exceptions and returns an empty DataFrame with columns ['feature', 'importance']

    ## Node Usage Example:
    ### Input Data:
    #### input-data.output
    | feature1 | feature2 | category | target |
    |----------|----------|----------|--------|
    | 1.2      | 2.5      | A        | 1      |
    | 0.8      | 1.1      | B        | 0      |
    | 2.1      | 3.3      | A        | 1      |
    | 5.0      | 1.5      | C        | 0      |

    ### Node Configuration (Summary View - Default):
    ```json
    {
        "input_sources": {"input": "input-data.output"},
        "parameters": {
            "dataframe_target_column_name": "target"
        }
    }
    ```
    ### Results (Summary View):
    | feature  | importance |
    |:---------|-----------:|
    | feature1 |   0.654    |
    | feature2 |   0.211    |
    | category |   0.119    |

    ### Node Configuration (Detail View):
    ```json
    {
        "input_sources": {"input": "input-data.output"},
        "parameters": {
            "dataframe_target_column_name": "target",
            "output_level_str": "detail"
        }
    }
    ```
    ### Results (Detail View):
    | feature    | importance |
    |:-----------|-----------:|
    | feature1   |   0.654    |
    | feature2   |   0.211    |
    | category_B |   0.087    |
    | category_C |   0.032    |

    ### Node Configuration (Handling Missing Target Values):
    ```json
    {
        "input_sources": {"input": "input-data.output"},
        "parameters": {
            "dataframe_target_column_name": "status",
            "fill_target_missing_value": "UNKNOWN"
        }
    }
    ```
    ### Input Data with Missing Target:
    #### input-data.output
    | feature1 | feature2 | status |
    |----------|----------|--------|
    | 1.2      | 2.5      | OK     |
    | 0.8      | 1.1      | ERROR  |
    | 2.1      | 3.3      | null   |
    | 5.0      | 1.5      | OK     |

    ### Results:
    Missing values in 'status' filled with 'UNKNOWN' and treated as valid class.
    | feature  | importance |
    |:---------|-----------:|
    | feature1 |   0.654    |
    | feature2 |   0.346    |
    """  # noqa: E501
    ignore_errors_return_empty = config.parameters.get(
        "ignore_errors_return_empty", False
    )

    try:
        # --- 1. Get Inputs & Parameters ---
        logger.info("Starting XGBoost training and SHAP explanation.")
        input_df = msg.data[config.input_sources["input"]].dataframe

        if input_df.empty:
            logger.warning("Input DataFrame is empty. Returning an empty result.")
            return _empty_importance_response(msg.metadata)

        target_col = config.parameters["dataframe_target_column_name"]
        model_type = config.parameters.get("model_type_str")
        test_size = float(
            config.parameters.get("dataframe_test_split_ratio_float", 0.2)
        )
        random_state = int(config.parameters.get("process_random_seed_int", 42))
        xgboost_params = config.parameters.get("xgboost_hyperparameters_dict", {})
        output_level = config.parameters.get("output_level_str", "summary")
        fill_target_missing_value = config.parameters.get(
            "fill_target_missing_value", None
        )
        filter_features = config.parameters.get("filter_features_bool", True)

        # --- 2. Prepare Data ---
        if target_col not in input_df.columns:
            raise ValueError(f"Target variable '{target_col}' not found in DataFrame.")

        X = input_df.drop(columns=[target_col])
        y = input_df[target_col]

        # Check that we have at least one feature column
        if len(X.columns) == 0:
            raise ValueError(
                f"No feature columns found after dropping target column '{target_col}'. "
                f"Input DataFrame only contains the target column. "
                f"Options: (1) Ensure input data includes feature columns, "
                f"or (2) Set 'ignore_errors_return_empty=True'."
            )

        # Handle datetime/timedelta target columns
        if pd.api.types.is_datetime64_any_dtype(y):
            logger.info(
                f"Target column '{target_col}' is datetime type. Converting to Unix timestamp for regression."
            )
            y = pd.to_numeric(y) / NANOSECONDS_PER_SECOND
        elif pd.api.types.is_timedelta64_dtype(y):
            logger.info(
                f"Target column '{target_col}' is timedelta type. Converting to total seconds for regression."
            )
            y = y.dt.total_seconds()

        # Handle missing values in target column
        if y.isna().any():
            missing_count = y.isna().sum()
            missing_pct = (missing_count / len(y)) * 100

            # Check if user explicitly provided a fill value (not just defaulting to None)
            if "fill_target_missing_value" in config.parameters:
                # User provided fill value - cast to match target dtype if needed
                target_dtype = y.dropna().dtype

                # Attempt to cast fill value to match target type
                casted_fill_value: Any
                try:
                    # At this point fill_target_missing_value exists in parameters, so it can't be None
                    assert fill_target_missing_value is not None
                    if pd.api.types.is_integer_dtype(target_dtype):
                        casted_fill_value = int(float(str(fill_target_missing_value)))
                    elif pd.api.types.is_float_dtype(target_dtype):
                        casted_fill_value = float(fill_target_missing_value)
                    elif pd.api.types.is_object_dtype(
                        target_dtype
                    ) or pd.api.types.is_string_dtype(target_dtype):
                        casted_fill_value = str(fill_target_missing_value)
                    else:
                        # For other types, use as-is
                        casted_fill_value = fill_target_missing_value

                    logger.info(
                        f"Filling {missing_count} missing target values ({missing_pct:.1f}%) "
                        f"with '{casted_fill_value}' (cast from {type(fill_target_missing_value).__name__} "
                        f"to {type(casted_fill_value).__name__})"
                    )
                    y = y.fillna(casted_fill_value)
                except (ValueError, TypeError) as e:
                    raise ValueError(
                        f"Cannot cast fill_target_missing_value '{fill_target_missing_value}' "
                        f"(type: {type(fill_target_missing_value).__name__}) "
                        f"to target column dtype '{target_dtype}': {e}"
                    )
            elif missing_pct >= MISSING_TARGET_THRESHOLD_PCT:
                raise ValueError(
                    f"Target column '{target_col}' has {missing_pct:.1f}% missing values "
                    f"({missing_count}/{len(y)} rows). "
                    f"Cannot train model with ≥{MISSING_TARGET_THRESHOLD_PCT}% missing targets. "
                    f"Options: (1) Provide 'fill_target_missing_value' parameter, "
                    f"(2) Clean data upstream, or (3) Set 'ignore_errors_return_empty=True'."
                )
            else:
                # Drop rows with missing target (<50%)
                logger.warning(
                    f"Target column '{target_col}' has {missing_pct:.1f}% missing values "
                    f"({missing_count}/{len(y)} rows). Dropping these rows."
                )
                valid_mask = y.notna()
                X = X[valid_mask]
                y = y[valid_mask]

        # Check that we have enough rows for training
        if len(X) < MIN_ROWS_REQUIRED:
            row_word = "row" if len(X) == 1 else "rows"
            raise ValueError(
                f"Insufficient data: only {len(X)} {row_word} remaining after preprocessing. "
                f"XGBoost requires at least {MIN_ROWS_REQUIRED} rows for training. "
                f"Options: (1) Provide more data, (2) Use 'fill_target_missing_value' to preserve rows, "
                f"or (3) Set 'ignore_errors_return_empty=True'."
            )

        # Identify original categorical columns for later aggregation
        categorical_cols = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        # Identify datetime and timedelta columns for feature extraction
        datetime_cols = X.select_dtypes(include=["datetime64"]).columns.tolist()
        timedelta_cols = X.select_dtypes(include=["timedelta64"]).columns.tolist()

        # --- 3. Auto-detect Model Type if not specified ---
        if model_type is None:
            logger.info("`model_type_str` not specified, attempting auto-detection.")
            if pd.api.types.is_float_dtype(y) or (
                pd.api.types.is_integer_dtype(y) and y.nunique() > 20
            ):
                model_type = "regression"
            else:
                model_type = "classification"
            logger.info(f"Auto-detected model type as: '{model_type}'")

        # Validate model type (must happen before any model-type-dependent logic)
        valid_model_types = ["classification", "regression"]
        if model_type not in valid_model_types:
            raise ValueError(
                f"Invalid model_type_str '{model_type}'. "
                f"Must be 'classification' or 'regression'."
            )

        logger.info(
            f"Parameters: target='{target_col}', model_type='{model_type}', test_size={test_size}"
        )

        # --- 4. Validate Target Variable (before string conversion to preserve original values in error messages) ---
        if model_type == "classification":
            n_classes = len(np.unique(y))
            if n_classes < 2:
                unique_vals = np.unique(y)
                raise ValueError(
                    f"Target column '{target_col}' has only {n_classes} unique value(s). "
                    f"Classification requires at least 2 classes. "
                    f"Unique value(s): {unique_vals}"
                )

            logger.info(f"Target validation passed: {n_classes} unique classes found.")

        elif model_type == "regression":
            if y.nunique() == 1:
                raise ValueError(
                    f"Target column '{target_col}' has zero variance (all values are {y.iloc[0]})."
                )

        # Convert labels to 0-indexed integers for classification
        # (after validation to preserve original values in error messages)
        if model_type == "classification":
            if y.dtype == "object" or pd.api.types.is_string_dtype(y):
                y = pd.Series(pd.factorize(y)[0], index=y.index)
                logger.info("Converted string labels to integers for classification")
            else:
                sorted_labels = sorted(int(v) for v in np.unique(y))
                expected = list(range(len(sorted_labels)))
                if sorted_labels != expected:
                    y = pd.Series(pd.factorize(y)[0], index=y.index)
                    logger.info(
                        f"Remapped integer labels {sorted_labels} to 0-indexed for classification"
                    )

        # Extract datetime features before one-hot encoding
        datetime_feature_mapping: dict[str, list[str]] = {}
        if datetime_cols:
            logger.info(
                f"Detected {len(datetime_cols)} datetime column(s): {', '.join(datetime_cols)}"
            )
            X, datetime_feature_mapping = _extract_datetime_features(
                X, datetime_cols, logger
            )

        # Convert timedelta columns to total seconds
        if timedelta_cols:
            logger.info(
                f"Detected {len(timedelta_cols)} timedelta column(s): {', '.join(timedelta_cols)}"
            )
            for col in timedelta_cols:
                X[col] = X[col].dt.total_seconds()
                logger.info(f"Converted timedelta column '{col}' to total seconds")

        # Filter high-cardinality categorical columns before one-hot encoding
        X, high_cardinality_cols = _filter_high_cardinality_categoricals(X, logger)

        # One-hot encode categorical features
        X = pd.get_dummies(X, drop_first=True)
        logger.info(f"Data prepared. Features shape: {X.shape}")

        # --- Filter problematic features ---
        if filter_features:
            logger.info("Filtering univariate and perfectly collinear features...")
            X, removed_features = _filter_features(X, y, logger)

            # Check if all features were removed
            if X.empty:
                raise ValueError(
                    f"All features were filtered out. "
                    f"Univariate: {removed_features['univariate']}, "
                    f"Perfect collinearity: {removed_features['perfect_collinearity']}. "
                    f"Options: (1) Disable filtering with 'filter_features_bool=False', "
                    f"(2) Review input data quality, or (3) Set 'ignore_errors_return_empty=True'."
                )

        # Base64 encode column names for model compatibility
        encoded_columns, decode_map = _encode_columns(X.columns)
        X.columns = encoded_columns
        logger.info("Encoded column names to base64 for model compatibility.")

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        logger.info(
            f"Data split into training ({X_train.shape[0]} rows) and testing ({X_test.shape[0]} rows)."
        )

        # --- 4. Train XGBoost Model ---
        model = (
            xgb.XGBClassifier(random_state=random_state, **xgboost_params)
            if model_type == "classification"
            else xgb.XGBRegressor(random_state=random_state, **xgboost_params)
        )

        model.fit(X_train, y_train)
        logger.info(f"Successfully trained {type(model).__name__}.")

        # --- 5. Calculate SHAP Importance ---
        logger.info("Initializing SHAP Explainer and calculating values...")
        # Use TreeExplainer for XGBoost models for compatibility and performance.
        # It's common practice to explain the data the model was trained on to understand its global behavior.
        if isinstance(model, (xgb.XGBClassifier, xgb.XGBRegressor)):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model)
        shap_values = explainer(X_train)
        logger.info("SHAP values calculated.")

        # --- 6. Summarize, Aggregate, and Format Output ---
        shap_output = shap_values.values

        # Correctly handle different output shapes from SHAP (list for some models, 3D array for others)
        if isinstance(shap_output, list):
            # Case: list of 2D arrays (one per class). Average across samples, then across classes.
            mean_abs_shap = np.mean(
                [np.abs(arr).mean(axis=0) for arr in shap_output], axis=0
            )
        elif hasattr(shap_output, "ndim") and shap_output.ndim == 3:
            # Case: 3D array (samples, features, classes). Average across samples, then across classes.
            mean_abs_shap = np.abs(shap_output).mean(axis=0).mean(axis=1)
        else:
            # Case: 2D array (regression or binary classification). Average across samples.
            mean_abs_shap = np.abs(shap_output).mean(axis=0)

        importance_df = pd.DataFrame(
            {"feature": X_train.columns, "importance": mean_abs_shap}
        )

        # Decode feature names back to their original format
        importance_df["feature"] = importance_df["feature"].apply(
            lambda feature: _decode_feature(feature, decode_map)
        )
        logger.info("Decoded feature names back to their original format.")

        if output_level == "summary":
            # --- Aggregate feature importance back to original columns ---
            logger.info(
                "Aggregating feature importances to original column level (summary view)."
            )

            def get_original_col(feature_name):
                # Check if feature belongs to a datetime column first
                for (
                    original_col,
                    extracted_features,
                ) in datetime_feature_mapping.items():
                    if feature_name in extracted_features:
                        return original_col

                # Find the longest matching prefix from categorical columns.
                best_match = None
                for col in categorical_cols:
                    if feature_name.startswith(col + "_"):
                        if best_match is None or len(col) > len(best_match):
                            best_match = col
                return best_match if best_match is not None else feature_name

            importance_df["original_column"] = importance_df["feature"].apply(
                get_original_col
            )

            final_importance_df = (
                importance_df.groupby("original_column")["importance"]
                .sum()
                .reset_index()
            )
            final_importance_df.rename(
                columns={"original_column": "feature"}, inplace=True
            )

        elif output_level == "detail":
            logger.info(
                "Providing detailed feature importance for all encoded features."
            )
            final_importance_df = importance_df
        else:
            raise ValueError("`output_level_str` must be either 'summary' or 'detail'.")

        # Sort by aggregated importance
        final_importance_df = final_importance_df.sort_values(
            by="importance", ascending=False
        ).reset_index(drop=True)

        logger.info("Feature importance DataFrame created and sorted.")
        logger.debug(f"Top 5 columns:\n{final_importance_df.head()}")

        # --- 7. Return ServiceMessage ---
        return ServiceMessage(
            metadata=msg.metadata,
            data={
                "output": ServiceData(uri="about:blank", dataframe=final_importance_df)
            },
        )

    except Exception as e:
        if ignore_errors_return_empty:
            logger.warning(f"{e} Returning empty DataFrame.", exc_info=True)
            return _empty_importance_response(msg.metadata)
        logger.error(
            f"An unexpected error occurred during the process: {e}", exc_info=True
        )
        raise
