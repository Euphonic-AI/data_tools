# standard library
import pytest

# third-party
import numpy as np
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools import tools


def test_calculate_feature_importance_agent_classification():
    """Test calculate_feature_importance_agent with a classification dataset."""
    # Create a simple classification dataset with 50 rows
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "category": np.random.choice(["A", "B", "C", "D", "E", "Z"], 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": "0.3",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that all features are present
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    # In summary mode (default), categorical column appears as single feature
    assert "category" in feature_names

    # Check that importance values are non-negative
    assert (result_df["importance"] >= 0).all()

    # Check that the dataframe is sorted by importance (descending)
    assert result_df["importance"].is_monotonic_decreasing


def test_calculate_feature_importance_agent_empty_dataframe():
    """Test that empty DataFrame returns empty result with correct structure."""
    # Create an empty DataFrame
    df = pd.DataFrame()

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output - should have correct columns
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that the dataframe is empty
    assert len(result_df) == 0
    assert result_df.shape == (0, 2)

    # Check that columns are the correct type
    assert list(result_df.columns) == ["feature", "importance"]


def test_calculate_feature_importance_agent_multiclass():
    """Test calculate_feature_importance_agent with a multi-class classification dataset."""
    # Create a multi-class classification dataset (3+ classes)
    np.random.seed(42)
    n_samples = 60

    df = pd.DataFrame(
        {
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.randn(n_samples) * 2,
            "feature3": np.random.uniform(0, 10, n_samples),
            "categorical_col": np.random.choice(["cat_A", "cat_B", "cat_C"], n_samples),
            "target": np.random.choice([0, 1, 2, 3], n_samples),  # 4 classes
        }
    )

    # Make target somewhat dependent on features for meaningful importance
    df.loc[df["feature1"] > 0, "target"] = df.loc[df["feature1"] > 0, "target"].apply(
        lambda x: min(x + 1, 3)
    )
    df.loc[df["feature2"] < -1, "target"] = 0
    df.loc[df["categorical_col"] == "cat_A", "target"] = df.loc[
        df["categorical_col"] == "cat_A", "target"
    ].apply(lambda x: x % 2)

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.25,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 50,
                "max_depth": 3,
                "objective": "multi:softprob",  # Multi-class objective
                "num_class": 4,  # Number of classes
            },
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that all features are present (in summary mode)
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert "feature3" in feature_names
    assert "categorical_col" in feature_names

    # Check that importance values are non-negative
    assert (result_df["importance"] >= 0).all()

    # Check that the dataframe is sorted by importance (descending)
    assert result_df["importance"].is_monotonic_decreasing

    # Should have exactly 4 features in summary mode
    assert len(result_df) == 4

    # Test multi-class with auto-detection
    df_auto = pd.DataFrame(
        {
            "x1": np.random.randn(80),
            "x2": np.random.randn(80),
            "class_label": np.random.choice([0, 1, 2], 80),  # 3 classes
        }
    )

    msg_auto = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df_auto)}
    )

    config_auto = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "class_label",
            # Not specifying model_type_str to test auto-detection
            "process_random_seed_int": 42,
        },
    )

    results_auto = tools["calculate_feature_importance_agent"](msg_auto, config_auto)
    assert results_auto.data["output"].dataframe is not None

    # Test multi-class with detail mode
    config_detail = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "output_level_str": "detail",
            "process_random_seed_int": 42,
        },
    )

    results_detail = tools["calculate_feature_importance_agent"](msg, config_detail)
    detail_df = results_detail.data["output"].dataframe

    # In detail mode, should have one-hot encoded categorical features
    detail_features = detail_df["feature"].tolist()
    cat_features = [f for f in detail_features if f.startswith("categorical_col_")]
    assert len(cat_features) == 2  # 3 categories - 1 (drop_first)

    # Should have 3 numeric + 2 one-hot encoded = 5 features in detail mode
    assert len(detail_df) == 5


def test_calculate_feature_importance_agent_regression():
    """Test calculate_feature_importance_agent with a regression dataset."""
    # Create a simple regression dataset with 50 rows
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "x1": np.linspace(1.0, 10.0, 50),
            "x2": np.random.uniform(2.5, 11.5, 50),
            "x3": np.random.uniform(0.5, 4.5, 50),
            "y": np.linspace(5.0, 35.0, 50) + np.random.normal(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "y",
            "model_type_str": "regression",
            "dataframe_test_split_ratio_float": 0.2,
            "process_random_seed_int": "42",
            "filter_features_bool": False,  # Disable filtering to test all features
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that all features are present
    feature_names = result_df["feature"].tolist()
    assert "x1" in feature_names
    assert "x2" in feature_names
    assert "x3" in feature_names

    # Check that importance values are non-negative
    assert (result_df["importance"] >= 0).all()

    # Check that we have exactly 3 features
    assert len(result_df) == 3


def test_calculate_feature_importance_agent_auto_detect():
    """Test calculate_feature_importance_agent with auto-detection of model type."""
    # Create a dataset with integer target that should be detected as classification
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "var1": np.random.uniform(0.5, 5.5, 50),
            "var2": np.random.uniform(1.0, 4.5, 50),
            "label": np.random.randint(0, 2, 50),  # Binary classification
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "label",
            # Deliberately omit model_type_str to test auto-detection
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that features are present
    feature_names = result_df["feature"].tolist()
    assert "var1" in feature_names
    assert "var2" in feature_names

    # Test auto-detection with continuous target (should detect regression)
    df_regression = pd.DataFrame(
        {
            "predictor1": np.linspace(1.0, 10.0, 50),
            "predictor2": np.random.uniform(2.5, 11.5, 50),
            "response": np.linspace(5.0, 35.0, 50)
            + np.random.normal(0, 2, 50),  # Continuous
        }
    )

    msg_regression = ServiceMessage(
        metadata={},
        data={"input": ServiceData(uri="about:blank", dataframe=df_regression)},
    )

    config_regression = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "response",
            # Omit model_type_str
            "process_random_seed_int": 42,
        },
    )

    results_regression = tools["calculate_feature_importance_agent"](
        msg_regression, config_regression
    )
    assert results_regression.data["output"].dataframe is not None


def test_calculate_feature_importance_agent_with_xgboost_params():
    """Test calculate_feature_importance_agent with custom XGBoost hyperparameters."""
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "f1": np.random.uniform(0.5, 5.5, 50),
            "f2": np.random.uniform(1.0, 4.5, 50),
            "f3": np.random.uniform(0.5, 5.5, 50),
            "outcome": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "outcome",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.25,
            "process_random_seed_int": 123,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 50,
                "max_depth": 3,
                "learning_rate": 0.1,
            },
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that all features are present
    feature_names = result_df["feature"].tolist()
    assert "f1" in feature_names
    assert "f2" in feature_names
    assert "f3" in feature_names

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_calculate_feature_importance_agent_missing_target():
    """Test calculate_feature_importance_agent with missing target column."""
    df = pd.DataFrame(
        {"feature1": [1.2, 0.8, 2.1, 5.0], "feature2": [2.5, 1.1, 3.3, 1.5]}
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "nonexistent_target",
            "model_type_str": "classification",
        },
    )

    with pytest.raises(
        ValueError, match="Target variable 'nonexistent_target' not found in DataFrame"
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_calculate_feature_importance_agent_with_categorical():
    """Test that categorical features are properly one-hot encoded."""
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "numeric": np.random.uniform(1.0, 12.0, 50),
            "cat1": np.random.choice(["A", "B", "C"], 50),
            "cat2": np.random.choice(["X", "Y"], 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that we have the numeric feature
    feature_names = result_df["feature"].tolist()
    assert "numeric" in feature_names

    # In summary mode (default), categorical columns appear as single features
    assert "cat1" in feature_names
    assert "cat2" in feature_names

    # Total features should be: 1 numeric + 1 cat1 + 1 cat2 = 3
    assert len(result_df) == 3


def test_calculate_feature_importance_agent_verify_importance_values():
    """Test that feature importance values are calculated correctly with a predictable dataset."""
    # Create a dataset where feature importance should be predictable
    # feature1 has strong positive correlation with target
    # feature2 has moderate correlation
    # feature3 has no correlation (random noise)
    np.random.seed(42)
    n_samples = 100

    # Generate features
    feature1 = np.random.randn(n_samples)
    feature2 = np.random.randn(n_samples)
    feature3 = np.random.randn(n_samples)  # Random noise, should have low importance

    # Create target with strong dependence on feature1, moderate on feature2, none on feature3
    # For regression: target = 3*feature1 + 1*feature2 + noise
    target = 3 * feature1 + 1 * feature2 + 0.1 * np.random.randn(n_samples)

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "feature3": feature3,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "dataframe_test_split_ratio_float": 0.2,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 100,
                "max_depth": 5,
                "learning_rate": 0.1,
            },
            "filter_features_bool": False,  # Disable filtering to test all features
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Get importance values for each feature
    importance_dict = dict(zip(result_df["feature"], result_df["importance"]))

    # Verify that feature1 has the highest importance (since it has coefficient 3)
    assert importance_dict["feature1"] > importance_dict["feature2"]
    assert importance_dict["feature1"] > importance_dict["feature3"]

    # Verify that feature2 has higher importance than feature3 (noise)
    assert importance_dict["feature2"] > importance_dict["feature3"]

    # Verify that all importance values are positive
    assert all(result_df["importance"] >= 0)

    # Verify that feature1 has substantially higher importance (at least 2x feature2)
    # This is because its coefficient is 3x larger
    assert importance_dict["feature1"] > 2 * importance_dict["feature2"]

    # Verify that feature3 (noise) has very low importance
    # It should be close to 0 or at least much smaller than the others
    assert importance_dict["feature3"] < 0.5 * importance_dict["feature2"]

    # Additional test: for classification with clear separation
    # Create binary classification data with clear feature importance
    np.random.seed(42)
    n_samples = 200

    # Feature that perfectly separates classes
    perfect_feature = np.concatenate([np.ones(100), np.zeros(100)])
    # Feature with some separation
    good_feature = np.concatenate(
        [
            np.random.normal(1, 0.5, 100),  # Class 1: mean=1
            np.random.normal(-1, 0.5, 100),  # Class 0: mean=-1
        ]
    )
    # Random feature
    random_feature = np.random.randn(n_samples)

    # Shuffle the data
    shuffle_idx = np.random.permutation(n_samples)

    df_classification = pd.DataFrame(
        {
            "perfect": perfect_feature[shuffle_idx],
            "good": good_feature[shuffle_idx],
            "random": random_feature[shuffle_idx],
            "target": perfect_feature[shuffle_idx].astype(
                int
            ),  # Target perfectly correlates with perfect_feature
        }
    )

    msg_classification = ServiceMessage(
        metadata={},
        data={"input": ServiceData(uri="about:blank", dataframe=df_classification)},
    )

    config_classification = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.2,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {"n_estimators": 50, "max_depth": 3},
            "filter_features_bool": False,  # Disable filtering to test perfect feature
        },
    )

    results_classification = tools["calculate_feature_importance_agent"](
        msg_classification, config_classification
    )

    result_df_classification = results_classification.data["output"].dataframe
    importance_dict_classification = dict(
        zip(result_df_classification["feature"], result_df_classification["importance"])
    )

    # The perfect feature should have the highest importance
    assert (
        importance_dict_classification["perfect"]
        > importance_dict_classification["good"]
    )
    assert (
        importance_dict_classification["perfect"]
        > importance_dict_classification["random"]
    )

    # The good feature should have higher importance than random (or at least equal if both are 0)
    assert (
        importance_dict_classification["good"]
        >= importance_dict_classification["random"]
    )

    # The perfect feature should have substantially higher importance than others
    # Since perfect feature perfectly predicts the target, it might be the only one with importance
    assert importance_dict_classification["perfect"] > 0

    # Verify that the perfect feature dominates (has at least 90% of total importance)
    total_importance = sum(importance_dict_classification.values())
    if total_importance > 0:
        assert importance_dict_classification["perfect"] / total_importance > 0.9


def test_calculate_feature_importance_agent_sanitized_column_names():
    """Test that column names with forbidden characters are handled correctly using base64 encoding."""
    # Create a dataset with column names containing characters that XGBoost doesn't allow
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "numeric_feature": np.random.uniform(1.0, 12.0, 50),
            "category[with]brackets": np.random.choice(["A", "B", "C"], 50),
            "category<with>angle": np.random.choice(["X", "Y"], 50),
            "category[mixed<chars]": np.random.choice(["P", "Q"], 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "dataframe_test_split_ratio_float": 0.25,
        },
    )

    # This should not raise an error despite the forbidden characters
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that features are present
    feature_names = result_df["feature"].tolist()

    # The numeric feature should be unchanged
    assert "numeric_feature" in feature_names

    # With the new base64 encoding approach, the original column names are preserved
    # after decoding, so the one-hot encoded features will retain their original names
    # including the forbidden characters

    # Check that we have one-hot encoded features from categorical columns
    # These will have the original column names with category values appended
    cat_features = [
        f
        for f in feature_names
        if any(
            cat in f
            for cat in [
                "category[with]brackets",
                "category<with>angle",
                "category[mixed<chars]",
            ]
        )
    ]
    assert len(cat_features) > 0, "Should have one-hot encoded categorical features"

    # Check that all importance values are non-negative
    assert (result_df["importance"] >= 0).all()


def test_calculate_feature_importance_agent_complex_forbidden_chars():
    """Test handling of various forbidden characters in column names using base64 encoding."""
    # Create a dataset with various problematic column names
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "normal_col": np.random.randn(50),
            "col[1]": np.random.randn(50),
            "col<2>": np.random.randn(50),
            "col[<3>]": np.random.randn(50),
            "cat[A]": np.random.choice(["group<1>", "group<2>"], 50),
            "cat<B>": np.random.choice(
                ["type[1]", "type[2]", "type[3]", "type[4]"], 50
            ),
            "cat<D>": np.random.choice(
                ["value:1", "value:2", "value:3", "value:4"], 50
            ),
            "cat[<C>]": np.random.choice(["class,1", "class,2", "class,3"], 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 123,
            "dataframe_test_split_ratio_float": 0.3,
            "xgboost_hyperparameters_dict": {"n_estimators": 30, "max_depth": 3},
        },
    )

    # Should run without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Verify we have features from all columns (numeric and one-hot encoded categoricals)
    feature_names = result_df["feature"].tolist()
    assert len(feature_names) > 0

    # Check that we have the normal column
    assert "normal_col" in feature_names

    # With base64 encoding, the original column names are preserved after decoding
    # Check that numeric columns with forbidden chars are present with original names
    assert "col[1]" in feature_names
    assert "col<2>" in feature_names
    assert "col[<3>]" in feature_names

    # Check that one-hot encoded categorical features are present
    # These will have the original column names (with forbidden chars) plus the category values
    cat_features = [
        f
        for f in feature_names
        if any(cat in f for cat in ["cat[A]", "cat<B>", "cat<D>", "cat[<C>]"])
    ]
    assert len(cat_features) > 0, "Should have one-hot encoded categorical features"


def test_calculate_feature_importance_agent_duplicate_columns_after_sanitization():
    """Test that column names are handled correctly with base64 encoding (no duplicates)."""
    # Create dataset where multiple columns might seem similar but are unique
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "col[]": np.random.randn(50),
            "col<>": np.random.randn(50),
            "col()": np.random.randn(50),
            "feat[1]": np.random.randn(50),
            "feat<1>": np.random.randn(50),
            "cat[a]": np.random.choice(["type1", "type2"], 50),
            "cat<a>": np.random.choice(["val,1", "val[1", "val3", "val4"], 50),
            "normal": np.random.randn(50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "dataframe_test_split_ratio_float": 0.3,
        },
    )

    # Should handle all columns without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Verify all feature names are unique
    feature_names = result_df["feature"].tolist()
    assert len(feature_names) == len(
        set(feature_names)
    ), "Feature names should be unique"

    # With base64 encoding, original column names are preserved
    # Check that the original columns are present
    assert "col[]" in feature_names
    assert "col<>" in feature_names
    assert "col()" in feature_names
    assert "feat[1]" in feature_names
    assert "feat<1>" in feature_names
    assert "normal" in feature_names

    # Check for one-hot encoded categorical features
    cat_features = [f for f in feature_names if "cat[a]" in f or "cat<a>" in f]
    assert len(cat_features) > 0, "Should have one-hot encoded categorical features"

    # All features should have valid importance values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_calculate_feature_importance_agent_edge_case_column_names():
    """Test edge cases with column names that could cause issues."""
    # Create dataset with edge case column names
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feat1[]": np.random.randint(1, 5, 50),
            "feat2<>": np.random.randint(5, 9, 50),
            "feat3[<>]": np.random.randint(9, 13, 50),
            "feat4<<<>>>": np.random.randint(13, 17, 50),
            "normal": np.random.randint(17, 21, 50),
            "cat[]type": np.random.choice(["A", "B"], 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should handle edge cases without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # With base64 encoding, original column names are preserved
    feature_names = result_df["feature"].tolist()

    # Should have the normal column unchanged
    assert "normal" in feature_names

    # Should have columns with special characters preserved
    assert "feat1[]" in feature_names
    assert "feat2<>" in feature_names
    assert "feat3[<>]" in feature_names
    assert "feat4<<<>>>" in feature_names

    # Check for one-hot encoded categorical feature
    cat_features = [f for f in feature_names if "cat[]type" in f]
    assert len(cat_features) > 0, "Should have one-hot encoded categorical features"

    # All features should have valid importance values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_calculate_feature_importance_agent_duplicate_one_hot_encoded():
    """Test handling of one-hot encoded column names with special characters."""
    # Create dataset where one-hot encoded columns have special characters
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "num_feat": np.random.randn(51),  # Numeric feature
            "cat1": np.random.choice(
                ["A[1]", "A<2>", "A(3)"], 51
            ),  # Values with forbidden chars
            "cat2": np.random.choice(
                ["B[x]", "B<y>", "B[z]"], 51
            ),  # More values with forbidden chars
            "target": np.random.randint(0, 2, 51),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 123,
            "dataframe_test_split_ratio_float": 0.25,
        },
    )

    # Should handle one-hot encoded columns without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Verify all feature names are unique
    feature_names = result_df["feature"].tolist()
    assert len(feature_names) == len(
        set(feature_names)
    ), "All feature names must be unique"

    # Check we have the numeric feature
    assert "num_feat" in feature_names

    # In summary mode (default), categorical columns appear as single features
    assert "cat1" in feature_names
    assert "cat2" in feature_names

    # Should have aggregated categorical features, not individual one-hot encoded ones
    cat1_features = [f for f in feature_names if f.startswith("cat1_")]
    cat2_features = [f for f in feature_names if f.startswith("cat2_")]
    assert (
        len(cat1_features) == 0
    ), "Should not have individual one-hot encoded features in summary mode"
    assert (
        len(cat2_features) == 0
    ), "Should not have individual one-hot encoded features in summary mode"

    # All features should have valid importance values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_calculate_feature_importance_agent_summary_mode():
    """Test calculate_feature_importance_agent with summary mode (default)."""
    # Create dataset with categorical columns that will be one-hot encoded
    df = pd.DataFrame(
        {
            "numeric1": np.random.randn(50),
            "numeric2": np.random.randn(50),
            "cat_A": ["type1", "type2", "type3"] * 16 + ["type1", "type2"],
            "cat_B": ["x", "y", "z", "w"] * 12 + ["x", "y"],
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Test with explicit summary mode
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "output_level_str": "summary",  # Explicitly set to summary
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # In summary mode, categorical columns should appear as single features
    feature_names = result_df["feature"].tolist()
    assert "numeric1" in feature_names
    assert "numeric2" in feature_names
    assert "cat_A" in feature_names  # Aggregated back to original column
    assert "cat_B" in feature_names  # Aggregated back to original column

    # Should NOT have individual one-hot encoded features in summary mode
    assert not any(f.startswith("cat_A_") for f in feature_names)
    assert not any(f.startswith("cat_B_") for f in feature_names)

    # Should have exactly 4 features (2 numeric + 2 categorical aggregated)
    assert len(result_df) == 4

    # Test default behavior (should be summary when not specified)
    config_default = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            # output_level_str not specified, should default to summary
        },
    )

    results_default = tools["calculate_feature_importance_agent"](msg, config_default)
    result_df_default = results_default.data["output"].dataframe

    # Default should behave same as summary
    feature_names_default = result_df_default["feature"].tolist()
    assert "cat_A" in feature_names_default
    assert "cat_B" in feature_names_default
    assert not any(f.startswith("cat_A_") for f in feature_names_default)
    assert not any(f.startswith("cat_B_") for f in feature_names_default)
    assert len(result_df_default) == 4


def test_calculate_feature_importance_agent_detail_mode():
    """Test calculate_feature_importance_agent with detail mode."""
    # Create dataset with categorical columns that will be one-hot encoded
    df = pd.DataFrame(
        {
            "numeric1": np.random.randn(50),
            "numeric2": np.random.randn(50),
            "cat_A": ["type1", "type2", "type3"] * 16 + ["type1", "type2"],
            "cat_B": ["x", "y", "z", "w"] * 12 + ["x", "y"],
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Test with detail mode
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "output_level_str": "detail",  # Set to detail mode
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # In detail mode, should have individual one-hot encoded features
    feature_names = result_df["feature"].tolist()
    assert "numeric1" in feature_names
    assert "numeric2" in feature_names

    # Should have individual one-hot encoded features (drop_first=True)
    # cat_A has 3 unique values, so expect 2 encoded features
    # cat_B has 4 unique values, so expect 3 encoded features
    cat_a_features = [f for f in feature_names if f.startswith("cat_A_")]
    cat_b_features = [f for f in feature_names if f.startswith("cat_B_")]

    assert len(cat_a_features) == 2, f"Expected 2 cat_A features, got {cat_a_features}"
    assert len(cat_b_features) == 3, f"Expected 3 cat_B features, got {cat_b_features}"

    # Should NOT have aggregated categorical columns in detail mode
    assert "cat_A" not in feature_names
    assert "cat_B" not in feature_names

    # Total features: 2 numeric + 2 from cat_A + 3 from cat_B = 7
    assert len(result_df) == 7

    # All features should have importance values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_calculate_feature_importance_agent_summary_vs_detail():
    """Test that summary and detail modes produce consistent results."""
    # Create dataset with known relationships
    np.random.seed(123)
    df = pd.DataFrame(
        {
            "strong_feature": np.random.randn(100) * 2,  # Strong predictor
            "weak_feature": np.random.randn(100) * 0.1,  # Weak predictor
            "category": ["A", "B", "C", "D"] * 25,  # Categorical feature
            "target": np.random.randint(0, 2, 100),
        }
    )

    # Make target somewhat dependent on strong_feature and category
    df.loc[df["strong_feature"] > 0, "target"] = 1
    df.loc[df["category"].isin(["A", "B"]), "target"] = (
        df.loc[df["category"].isin(["A", "B"]), "target"] + 1
    ) % 2

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Get results in summary mode
    config_summary = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "output_level_str": "summary",
        },
    )

    results_summary = tools["calculate_feature_importance_agent"](msg, config_summary)
    summary_df = results_summary.data["output"].dataframe

    # Get results in detail mode
    config_detail = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "output_level_str": "detail",
        },
    )

    results_detail = tools["calculate_feature_importance_agent"](msg, config_detail)
    detail_df = results_detail.data["output"].dataframe

    # Summary should have aggregated categorical feature
    assert "category" in summary_df["feature"].values
    assert len(summary_df) == 3  # strong_feature, weak_feature, category

    # Detail should have individual one-hot encoded features
    category_features = [
        f for f in detail_df["feature"].values if f.startswith("category_")
    ]
    assert len(category_features) == 3  # 4 categories - 1 (drop_first)
    assert len(detail_df) == 5  # strong_feature, weak_feature, + 3 category features

    # The sum of importance for category_* features in detail should equal
    # the importance of "category" in summary (within tolerance)
    summary_category_importance = summary_df[summary_df["feature"] == "category"][
        "importance"
    ].values[0]
    detail_category_importance = detail_df[
        detail_df["feature"].str.startswith("category_")
    ]["importance"].sum()

    # They should be approximately equal (allowing for small numerical differences)
    assert abs(summary_category_importance - detail_category_importance) < 0.01

    # Numeric features should have same importance in both modes
    summary_strong = summary_df[summary_df["feature"] == "strong_feature"][
        "importance"
    ].values[0]
    detail_strong = detail_df[detail_df["feature"] == "strong_feature"][
        "importance"
    ].values[0]
    assert abs(summary_strong - detail_strong) < 0.01

    summary_weak = summary_df[summary_df["feature"] == "weak_feature"][
        "importance"
    ].values[0]
    detail_weak = detail_df[detail_df["feature"] == "weak_feature"][
        "importance"
    ].values[0]
    assert abs(summary_weak - detail_weak) < 0.01


def test_calculate_feature_importance_agent_invalid_output_level():
    """Test that invalid output_level_str raises an error."""
    # This test validates parameter validation, not model training
    # But we still need 50+ rows in case validation happens after preprocessing
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.randn(50),
            "feature2": np.random.randn(50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "output_level_str": "invalid_level",  # Invalid value
        },
    )

    with pytest.raises(
        ValueError, match="`output_level_str` must be either 'summary' or 'detail'"
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_calculate_feature_importance_agent_wide_dataset():
    """Test feature importance with a wide dataset (50 columns, 150 rows)."""
    np.random.seed(42)
    n_samples = 150
    n_features = 50

    # Create a wide dataset with varying feature importance
    # Features 0-4: Strong predictors (coefficients 5, 4, 3, 2, 1)
    # Features 5-9: Moderate predictors (coefficient 0.5)
    # Features 10-14: Weak predictors (coefficient 0.1)
    # Features 15-49: Random noise (no relationship)

    # Generate all features
    X = np.random.randn(n_samples, n_features)

    # Create target with specific dependencies
    target = (
        5 * X[:, 0]  # Strongest predictor
        + 4 * X[:, 1]
        + 3 * X[:, 2]
        + 2 * X[:, 3]
        + 1 * X[:, 4]
        + 0.5 * X[:, 5]  # Moderate predictors
        + 0.5 * X[:, 6]
        + 0.5 * X[:, 7]
        + 0.5 * X[:, 8]
        + 0.5 * X[:, 9]
        + 0.1 * X[:, 10]  # Weak predictors
        + 0.1 * X[:, 11]
        + 0.1 * X[:, 12]
        + 0.1 * X[:, 13]
        + 0.1 * X[:, 14]
        + 0.05 * np.random.randn(n_samples)  # Small noise
    )

    # Create DataFrame with meaningful column names
    column_names = []
    for i in range(5):
        column_names.append(f"strong_{i}")
    for i in range(5):
        column_names.append(f"moderate_{i}")
    for i in range(5):
        column_names.append(f"weak_{i}")
    for i in range(35):
        column_names.append(f"noise_{i}")

    df = pd.DataFrame(X, columns=column_names)
    df["target"] = target

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "dataframe_test_split_ratio_float": 0.25,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
            },
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    # Verify we got results
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Should have exactly 50 features (all columns except target)
    assert len(result_df) == 50

    # Get importance dictionary
    importance_dict = dict(zip(result_df["feature"], result_df["importance"]))

    # Verify strong features have highest importance
    strong_importances = [importance_dict[f"strong_{i}"] for i in range(5)]
    moderate_importances = [importance_dict[f"moderate_{i}"] for i in range(5)]
    weak_importances = [importance_dict[f"weak_{i}"] for i in range(5)]
    noise_importances = [importance_dict[f"noise_{i}"] for i in range(35)]

    # Check that strong_0 (coefficient 5) has highest importance
    assert importance_dict["strong_0"] == max(importance_dict.values())

    # Check ordering within strong features (should roughly follow coefficients)
    assert importance_dict["strong_0"] > importance_dict["strong_1"]
    assert importance_dict["strong_1"] > importance_dict["strong_2"]

    # Check that the top 3 strong features have higher average importance than others
    # This is more robust as XGBoost may not perfectly capture all relationships
    assert np.mean(strong_importances[:3]) > np.mean(moderate_importances)

    # Check that at least 3 of the top 5 features are strong features
    top_5_features = result_df.head(5)["feature"].tolist()
    strong_in_top_5 = sum(1 for f in top_5_features if f.startswith("strong_"))
    assert (
        strong_in_top_5 >= 3
    ), f"Only {strong_in_top_5} strong features in top 5: {top_5_features}"

    # Check that the majority of noise features have lower importance than signal features
    signal_features_mean = np.mean(
        strong_importances + moderate_importances + weak_importances
    )
    noise_features_mean = np.mean(noise_importances)
    assert signal_features_mean > noise_features_mean

    # Test with classification on wide dataset
    np.random.seed(42)

    # Create binary classification target based on strong features
    # Use a threshold on linear combination of strong features
    linear_combination = 3 * X[:, 0] + 2 * X[:, 1] + 1 * X[:, 2]
    binary_target = (linear_combination > np.median(linear_combination)).astype(int)

    df_classification = pd.DataFrame(X, columns=column_names)
    df_classification["target"] = binary_target

    msg_classification = ServiceMessage(
        metadata={},
        data={"input": ServiceData(uri="about:blank", dataframe=df_classification)},
    )

    config_classification = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.25,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 75,
                "max_depth": 4,
                "subsample": 0.8,
            },
        },
    )

    results_classification = tools["calculate_feature_importance_agent"](
        msg_classification, config_classification
    )

    result_df_classification = results_classification.data["output"].dataframe
    importance_dict_classification = dict(
        zip(result_df_classification["feature"], result_df_classification["importance"])
    )

    # For classification, the first 3 strong features should have highest importance
    strong_class_importances = [
        importance_dict_classification[f"strong_{i}"] for i in range(3)
    ]
    other_importances = [importance_dict_classification[f] for f in column_names[3:50]]

    # Check that the features used to create the target have highest importance
    assert (
        min(strong_class_importances) > max(other_importances) * 0.5
    )  # Allow some overlap

    # Verify all importance values are non-negative
    assert all(result_df_classification["importance"] >= 0)

    print("Wide dataset test passed! Top 5 features for regression:")
    print(result_df.head())
    print("\nTop 5 features for classification:")
    print(result_df_classification.head())


def test_calculate_feature_importance_agent_string_labels():
    """Test that calculate_feature_importance_agent handles string labels correctly."""
    # Create a dataset with string labels ('0', '1') instead of integers
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "category": np.random.choice(["A", "B", "C"], 50),
            "target": np.random.choice(["0", "1"], 50),  # String labels
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.3,
            "process_random_seed_int": 42,
        },
    )

    # Should handle string labels without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that all features are present
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert "category" in feature_names

    # Check importance values are valid
    assert (result_df["importance"] >= 0).all()

    # Check that the dataframe is sorted by importance (descending)
    assert result_df["importance"].is_monotonic_decreasing


def test_calculate_feature_importance_agent_string_labels_multiclass():
    """Test that calculate_feature_importance_agent handles string labels for multiclass classification."""
    # Create a dataset with string labels for multiclass classification
    np.random.seed(42)
    n_samples = 60

    df = pd.DataFrame(
        {
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.randn(n_samples) * 2,
            "feature3": np.random.uniform(0, 10, n_samples),
            "categorical_col": np.random.choice(["cat_A", "cat_B", "cat_C"], n_samples),
            # String labels for multiclass: 'class_0', 'class_1', 'class_2', 'class_3'
            "target": np.random.choice(
                ["class_0", "class_1", "class_2", "class_3"], n_samples
            ),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "dataframe_test_split_ratio_float": 0.2,
            "process_random_seed_int": 42,
            "xgboost_hyperparameters_dict": {
                "n_estimators": 50,
                "max_depth": 3,
            },
        },
    )

    # Should handle multiclass string labels without errors
    results = tools["calculate_feature_importance_agent"](msg, config)

    # Check that we got a result
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure of output
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Check that all features are present
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert "feature3" in feature_names
    assert "categorical_col" in feature_names

    # Check importance values are valid
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_missing_target_auto_drop_under_threshold():
    """Test that rows with missing target values are dropped when <50% missing."""
    # Create dataset with 20% missing target values (13 out of 65)
    # Using larger dataset to ensure we have 50+ rows after dropping 20%
    # 65 rows - 13 missing (20%) = 52 rows remaining (above MIN_ROWS_REQUIRED)
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 65).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 65).tolist()
    target = np.random.randint(0, 2, 65).tolist()

    # Set 13 random values to None (20%)
    missing_indices = np.random.choice(65, 13, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should handle missing values by dropping rows
    results = tools["calculate_feature_importance_agent"](msg, config)

    # Verify results are valid
    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) > 0
    assert (result_df["importance"] >= 0).all()


def test_missing_target_error_over_threshold():
    """Test that error is raised when ≥50% of target values are missing."""
    # Create dataset with 60% missing target values (30 out of 50)
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.randint(0, 2, 50).tolist()

    # Set 30 random values to None (60%)
    missing_indices = np.random.choice(50, 30, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError for too many missing values
    with pytest.raises(ValueError, match="has.*missing values.*Cannot train model"):
        tools["calculate_feature_importance_agent"](msg, config)


def test_missing_target_with_fill_parameter_numeric():
    """Test filling missing target values with a numeric fill parameter."""
    # Create dataset with missing values
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.choice([0.0, 1.0], 50).tolist()

    # Set 5 random values to None (10%)
    missing_indices = np.random.choice(50, 5, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "fill_target_missing_value": 0.0,  # Fill with 0.0
        },
    )

    # Should fill missing values and proceed
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) > 0
    assert (result_df["importance"] >= 0).all()


def test_missing_target_with_fill_parameter_string():
    """Test filling missing target values with a string fill parameter."""
    # Create dataset with string targets and missing values
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.choice(["yes", "no"], 50).tolist()

    # Set 5 random values to None (10%)
    missing_indices = np.random.choice(50, 5, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "fill_target_missing_value": "UNKNOWN",  # Fill with "UNKNOWN"
        },
    )

    # Should fill missing values and treat as valid class
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) > 0


def test_missing_target_ignore_errors_return_empty():
    """Test that ignore_errors_return_empty returns empty DataFrame instead of raising error."""
    # Create dataset with ≥50% missing (would normally error)
    # Need 50+ rows for validation, but set 70% to None to trigger the error path
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.randint(0, 2, 50).tolist()

    # Set 35 random values to None (70%)
    missing_indices = np.random.choice(50, 35, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "ignore_errors_return_empty": True,  # Return empty instead of error
        },
    )

    # Should return empty DataFrame with correct schema
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0  # Empty DataFrame
    assert result_df.shape == (0, 2)  # 0 rows, 2 columns


def test_regression_missing_target_auto_drop():
    """Test that missing target values are handled in regression tasks."""
    # Create regression dataset with missing target values
    # Using 65 rows so after dropping 20% (13 rows), we have 52 rows remaining
    np.random.seed(42)
    x1 = np.linspace(1.0, 10.0, 65).tolist()
    x2 = np.random.uniform(2.5, 11.5, 65).tolist()
    y = (np.linspace(5.0, 35.0, 65) + np.random.normal(0, 2, 65)).tolist()

    # Set 13 random values to None (20%)
    missing_indices = np.random.choice(65, 13, replace=False)
    for idx in missing_indices:
        y[idx] = None

    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "y": y,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "y",
            "model_type_str": "regression",
            "process_random_seed_int": 42,
        },
    )

    # Should handle missing values in regression same as classification
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) > 0
    assert (result_df["importance"] >= 0).all()


def test_all_missing_target_values():
    """Test edge case where 100% of target values are missing."""
    # Create dataset with all missing target values
    # Need 50+ rows for initial validation even though all targets are None
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": [None] * 50,  # 100% missing
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise error for 100% missing
    with pytest.raises(ValueError, match="has.*missing values.*Cannot train model"):
        tools["calculate_feature_importance_agent"](msg, config)

    # Test with ignore_errors_return_empty flag
    config_ignore = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "ignore_errors_return_empty": True,
        },
    )

    results_ignore = tools["calculate_feature_importance_agent"](msg, config_ignore)
    result_df_ignore = results_ignore.data["output"].dataframe
    assert len(result_df_ignore) == 0  # Empty DataFrame


def test_exactly_50_percent_missing_target():
    """Test edge case where exactly 50% of target values are missing."""
    # Create dataset with exactly 50% missing (25 out of 50)
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.randint(0, 2, 50).tolist()

    # Set exactly 25 random values to None (50%)
    missing_indices = np.random.choice(50, 25, replace=False)
    for idx in missing_indices:
        target[idx] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise error for ≥50% missing (boundary condition)
    with pytest.raises(ValueError, match="has.*missing values.*Cannot train model"):
        tools["calculate_feature_importance_agent"](msg, config)


def test_filter_univariate_features():
    """Test that univariate features (constant columns) are automatically filtered out."""
    # Create dataset with 2 univariate features (constant values)
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "constant1": [5.0] * 50,  # Univariate - same value
            "constant2": [0.0] * 50,  # Univariate - same value
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": True,  # Enable filtering (default)
        },
    )

    # Should filter out constant1 and constant2, train on feature1 and feature2 only
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that only non-constant features are in results
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert "constant1" not in feature_names
    assert "constant2" not in feature_names

    # Should have exactly 2 features
    assert len(result_df) == 2


def test_filter_perfect_collinearity_classification():
    """Test that features perfectly correlated with target are filtered (classification)."""
    np.random.seed(42)
    n_samples = 50

    # Create a perfect predictor - exactly matches target
    target_values = np.random.randint(0, 2, n_samples)

    df = pd.DataFrame(
        {
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.randn(n_samples),
            "perfect_predictor": target_values,  # Perfectly correlates with target
            "target": target_values,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": True,
        },
    )

    # Should filter out perfect_predictor
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that perfect predictor was filtered
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert "perfect_predictor" not in feature_names

    # Should have exactly 2 features
    assert len(result_df) == 2


def test_filter_perfect_collinearity_regression():
    """Test that features perfectly correlated with target are filtered (regression)."""
    np.random.seed(42)
    n_samples = 50

    # Create features
    feature1 = np.random.randn(n_samples)
    feature2 = np.random.randn(n_samples)

    # Create target with perfect linear relationship to feature1
    target_values = 3.0 * feature1  # Perfect correlation

    df = pd.DataFrame(
        {
            "perfect_feature": feature1,  # Perfectly correlates with target
            "normal_feature": feature2,
            "target": target_values,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "process_random_seed_int": 42,
            "filter_features_bool": True,
        },
    )

    # Should filter out perfect_feature
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that perfect feature was filtered
    feature_names = result_df["feature"].tolist()
    assert "normal_feature" in feature_names
    assert "perfect_feature" not in feature_names

    # Should have exactly 1 feature
    assert len(result_df) == 1


def test_filter_all_features_removed_error():
    """Test that error is raised when all features are filtered out."""
    # Create dataset where all features are univariate
    # Need 50+ rows for validation
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "constant1": [1.0] * 50,
            "constant2": [5.0] * 50,
            "constant3": [0.0] * 50,
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": True,
        },
    )

    # Should raise error when all features filtered
    with pytest.raises(ValueError, match="All features were filtered out"):
        tools["calculate_feature_importance_agent"](msg, config)


def test_filter_all_features_removed_ignore_errors():
    """Test that empty DataFrame is returned when all features filtered and ignore_errors=True."""
    # Create dataset where all features are univariate
    # Need 50+ rows for validation
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "constant1": [1.0] * 50,
            "constant2": [5.0] * 50,
            "constant3": [0.0] * 50,
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": True,
            "ignore_errors_return_empty": True,  # Return empty instead of error
        },
    )

    # Should return empty DataFrame
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert len(result_df) == 0  # Empty DataFrame
    assert result_df.shape == (0, 2)  # 0 rows, 2 columns
    assert list(result_df.columns) == ["feature", "importance"]


def test_filter_disabled():
    """Test that filtering can be disabled with filter_features_bool=False."""
    # Create dataset with univariate features
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "constant": [5.0] * 50,  # Univariate
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": False,  # Disable filtering
        },
    )

    # Should NOT filter - constant feature should appear in results
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that both features are present (including constant)
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "constant" in feature_names

    # Should have 2 features (constant will likely have 0 importance)
    assert len(result_df) == 2


def test_filter_edge_case_one_feature_remaining():
    """Test that warning is logged but processing continues when only 1 feature remains."""
    np.random.seed(42)

    # Create dataset where only one useful feature remains after filtering
    target_values = np.random.randint(0, 2, 50)

    df = pd.DataFrame(
        {
            "good_feature": np.random.randn(50),  # Only good feature
            "constant1": [1.0] * 50,  # Will be filtered
            "constant2": [0.0] * 50,  # Will be filtered
            "perfect": target_values,  # Will be filtered (perfect collinearity)
            "target": target_values,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "filter_features_bool": True,
        },
    )

    # Should succeed but log warning about having only 1 feature
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Should have exactly 1 feature
    assert len(result_df) == 1
    feature_names = result_df["feature"].tolist()
    assert "good_feature" in feature_names


def test_fill_target_missing_with_castable_string_to_int():
    """Test that string fill value is cast to int when target is numeric int."""
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.randint(0, 2, 50).tolist()

    # Set 1 value to None
    target[5] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,  # Int target with one missing
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "fill_target_missing_value": "0",  # String value should cast to int 0
        },
    )

    # Should succeed by casting "0" to 0
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert len(result_df) > 0


def test_fill_target_missing_with_castable_string_to_float():
    """Test that string fill value is cast to float when target is numeric float."""
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.uniform(10.0, 26.0, 50).tolist()

    # Set 1 value to None
    target[5] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,  # Float target with one missing
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "process_random_seed_int": 42,
            "fill_target_missing_value": "0.0",  # String value should cast to float 0.0
        },
    )

    # Should succeed by casting "0.0" to 0.0
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert len(result_df) > 0


def test_fill_target_missing_with_castable_int_to_string():
    """Test that int fill value is cast to string when target is string."""
    # Create larger dataset to avoid train/test split issues
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.choice(["OK", "ERROR", "WARNING"], 50).tolist()

    # Set 1 value to None
    target[5] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,  # String target
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "fill_target_missing_value": 0,  # Int value should cast to string "0"
        },
    )

    # Should succeed by casting 0 to "0"
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert len(result_df) > 0


def test_fill_target_missing_with_castable_float_to_string():
    """Test that float fill value is cast to string when target is string."""
    # Create larger dataset to avoid train/test split issues
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()
    target = np.random.choice(["A", "B", "C"], 50).tolist()

    # Set 1 value to None
    target[5] = None

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": target,  # String target
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "fill_target_missing_value": 1.5,  # Float value should cast to string "1.5"
        },
    )

    # Should succeed by casting 1.5 to "1.5"
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe
    assert len(result_df) > 0


def test_missing_feature_values_handled_by_xgboost():
    """Test that missing values in feature columns are handled correctly by XGBoost."""
    # Create dataset with missing values in features (not target)
    np.random.seed(42)
    feature1 = np.random.uniform(0.5, 5.5, 50).tolist()
    feature2 = np.random.uniform(1.0, 4.5, 50).tolist()

    # Set 20% of values to None/NaN
    missing_indices_f1 = np.random.choice(50, 10, replace=False)
    for idx in missing_indices_f1:
        feature1[idx] = None

    missing_indices_f2 = np.random.choice(50, 10, replace=False)
    for idx in missing_indices_f2:
        feature2[idx] = np.nan

    df = pd.DataFrame(
        {
            "feature1": feature1,
            "feature2": feature2,
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should handle missing feature values successfully
    # XGBoost has built-in support for missing values in features
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Verify we got feature importance results
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 2  # Should have 2 features
    assert "feature1" in result_df["feature"].values
    assert "feature2" in result_df["feature"].values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].notna().all()


def test_datetime_features_extracted_and_aggregated():
    """Test that datetime columns are extracted into temporal features and aggregated."""
    # Create dataset with datetime column
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "order_date": pd.date_range("2023-01-01", periods=50, freq="D"),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # In summary mode (default), datetime column should appear as single feature
    feature_names = result_df["feature"].tolist()
    assert "order_date" in feature_names
    assert "feature1" in feature_names

    # Datetime extracted features should be aggregated back
    assert "order_date_year" not in feature_names
    assert "order_date_month" not in feature_names
    assert "order_date_day" not in feature_names

    # Check importance values
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].is_monotonic_decreasing


def test_timedelta_converted_to_seconds():
    """Test that timedelta columns are converted to total seconds."""
    # Create dataset with timedelta column
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "duration": pd.to_timedelta(np.random.randint(1, 25, 50), unit="hours"),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that duration feature is present
    feature_names = result_df["feature"].tolist()
    assert "duration" in feature_names
    assert "feature1" in feature_names

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_mixed_datetime_numeric_categorical():
    """Test handling of mixed datetime, numeric, and categorical columns."""
    # Create dataset with all three types
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "numeric_feature": np.random.uniform(0.5, 5.5, 50),
            "category": np.random.choice(["A", "B", "C"], 50),
            "timestamp": pd.date_range("2023-01-01 10:00", periods=50, freq="h"),
            "duration": pd.to_timedelta(np.random.randint(1, 25, 50), unit="min"),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that all original features are present in summary mode
    feature_names = result_df["feature"].tolist()
    assert "numeric_feature" in feature_names
    assert "category" in feature_names
    assert "timestamp" in feature_names
    assert "duration" in feature_names

    # Check that extracted/encoded features are aggregated back
    assert "timestamp_year" not in feature_names
    assert "category_B" not in feature_names

    # Verify all 4 features present
    assert len(result_df) == 4

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_datetime_with_missing_values():
    """Test that datetime columns with NaT values are handled correctly."""
    # Create dataset with missing datetime values
    dates = pd.date_range("2023-01-01", periods=45, freq="D").tolist()
    dates.extend([pd.NaT] * 5)  # Add missing values (10%)

    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "event_date": dates,
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should handle NaT values without errors (XGBoost handles NaN)
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check that event_date feature is present
    feature_names = result_df["feature"].tolist()
    assert "event_date" in feature_names

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_datetime_target_column():
    """Test that datetime target columns are converted to Unix timestamps."""
    # Create dataset with datetime target
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target_date": pd.date_range(
                "2023-01-01", periods=50, freq="D"
            ),  # Datetime target
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target_date",
            # No model_type specified - should auto-detect as regression
            "process_random_seed_int": 42,
        },
    )

    # Should convert datetime target to numeric for regression
    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # Check structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns

    # Should have 2 features
    feature_names = result_df["feature"].tolist()
    assert "feature1" in feature_names
    assert "feature2" in feature_names
    assert len(result_df) == 2

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_datetime_feature_importance_detail_mode():
    """Test that detail mode shows individual datetime extracted features."""
    # Create dataset with datetime column
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "created_at": pd.date_range("2023-01-01 10:30:45", periods=50, freq="h"),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "output_level_str": "detail",  # Detail mode
            "filter_features_bool": False,  # Disable filtering to show all datetime features
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # In detail mode, individual extracted features should be shown
    feature_names = result_df["feature"].tolist()

    # Check that extracted datetime features are present
    assert "created_at_year" in feature_names
    assert "created_at_month" in feature_names
    assert "created_at_day" in feature_names
    assert "created_at_hour" in feature_names
    assert "created_at_minute" in feature_names
    assert "created_at_second" in feature_names

    # Original datetime column should not appear
    assert "created_at" not in feature_names

    # feature1 should still be present
    assert "feature1" in feature_names

    # Should have 7 features total (1 numeric + 6 datetime components)
    assert len(result_df) == 7

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_multiple_datetime_columns():
    """Test that multiple datetime columns are all handled properly."""
    # Create dataset with multiple datetime columns
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "start_date": pd.date_range("2023-01-01", periods=50, freq="D"),
            "end_date": pd.date_range("2023-01-15", periods=50, freq="D"),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)

    assert results.data["output"].dataframe is not None
    result_df = results.data["output"].dataframe

    # In summary mode, both datetime columns should appear as single features
    feature_names = result_df["feature"].tolist()
    assert "start_date" in feature_names
    assert "end_date" in feature_names
    assert "feature1" in feature_names

    # Should have 3 features total
    assert len(result_df) == 3

    # Check importance values
    assert (result_df["importance"] >= 0).all()


def test_datetime_column_name_collision_raises_error():
    """Test that datetime extraction raises error when feature names collide with existing columns."""
    # Create dataset where extracted feature name would collide
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "order_date": pd.date_range("2023-01-01", periods=50, freq="D"),
            "order_date_year": [2023] * 50,  # Collision!
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about collision
    with pytest.raises(
        ValueError,
        match="Cannot extract datetime features from 'order_date'.*'order_date_year' already exists",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


# TDD Tests for Issue 1: Univariate Target Validation
def test_univariate_boolean_target_raises_error():
    """Test that classification with univariate boolean target raises clear error."""
    # Create dataset where target has only one value (all False)
    # Need 50+ rows for initial validation, but all targets are same to test univariate
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": [False] * 50,  # All same value
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about needing at least 2 classes
    with pytest.raises(
        ValueError,
        match="Target column 'target' has only 1 unique value.*Classification requires at least 2 classes",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_univariate_string_target_raises_error():
    """Test that classification with univariate string target raises clear error."""
    # Create dataset where target has only one value (all 'OK')
    # Need 50+ rows for initial validation, but all targets are same to test univariate
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": ["OK"] * 50,  # All same value
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about needing at least 2 classes
    with pytest.raises(
        ValueError,
        match="Target column 'target' has only 1 unique value.*Classification requires at least 2 classes",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_univariate_target_with_ignore_errors_returns_empty():
    """Test that univariate target returns empty DataFrame when ignore_errors_return_empty=True."""
    # Create dataset where target has only one value
    df = pd.DataFrame(
        {
            "feature1": [1.2, 0.8, 2.1, 5.0, 3.5],
            "feature2": [2.5, 1.1, 3.3, 1.5, 2.8],
            "target": [0, 0, 0, 0, 0],  # All same value
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "ignore_errors_return_empty": True,  # Should return empty instead of error
            "process_random_seed_int": 42,
        },
    )

    # Should return empty DataFrame instead of raising error
    result = tools["calculate_feature_importance_agent"](msg, config)

    assert result.data["output"].dataframe is not None
    result_df = result.data["output"].dataframe

    # Check that it's empty but has correct structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_regression_zero_variance_target_raises_error():
    """Test that regression with zero variance target raises clear error."""
    # Create dataset where target has zero variance (all same value)
    # Need 50+ rows for initial validation, but all targets are same to test zero variance
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": [5.0] * 50,  # All same value
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about zero variance
    with pytest.raises(
        ValueError, match="Target column 'target' has zero variance.*all values are"
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_classification_two_classes_passes_validation():
    """Test that classification with 2 classes passes validation successfully."""
    # Create dataset with exactly 2 classes (edge case)
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": np.random.randint(0, 2, 50),  # Exactly 2 classes
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should succeed without raising error
    result = tools["calculate_feature_importance_agent"](msg, config)

    assert result.data["output"].dataframe is not None
    result_df = result.data["output"].dataframe

    # Check that we got valid results
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 2  # Should have 2 features
    assert (result_df["importance"] >= 0).all()


# TDD Tests for Additional Defensive Validations
def test_invalid_model_type_raises_error():
    """Test that invalid model_type_str raises clear error."""
    # This test validates parameter validation, not model training
    # But we still need 50+ rows in case validation happens after preprocessing
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "boosting",  # Invalid model type
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about invalid model type
    with pytest.raises(
        ValueError,
        match="Invalid model_type_str 'boosting'.*Must be 'classification' or 'regression'",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_model_type_typo_raises_error():
    """Test that typo in model_type_str raises clear error."""
    # This test validates parameter validation, not model training
    # But we still need 50+ rows in case validation happens after preprocessing
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classificaton",  # Typo: missing 'i'
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about invalid model type
    with pytest.raises(
        ValueError,
        match="Invalid model_type_str 'classificaton'.*Must be 'classification' or 'regression'",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_model_type_case_sensitive_raises_error():
    """Test that model_type_str is case-sensitive."""
    # This test validates parameter validation, not model training
    # But we still need 50+ rows in case validation happens after preprocessing
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "Classification",  # Incorrect capitalization
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about invalid model type
    with pytest.raises(
        ValueError,
        match="Invalid model_type_str 'Classification'.*Must be 'classification' or 'regression'",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_zero_rows_after_preprocessing_raises_error():
    """Test that 1 row (insufficient) after preprocessing raises clear error."""
    # Create dataset with only 1 row - insufficient for training
    df = pd.DataFrame(
        {
            "feature1": [1.2],
            "feature2": [2.5],
            "target": [0],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about insufficient rows
    with pytest.raises(
        ValueError,
        match="Insufficient data: only 1 row remaining after preprocessing.*at least 50 rows",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_one_row_after_preprocessing_raises_error():
    """Test that 1 row raises clear error (regression variant)."""
    # Test with regression model type and 1 row
    df = pd.DataFrame(
        {
            "feature1": [1.2],
            "feature2": [2.5],
            "target": [5.0],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "regression",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about insufficient rows
    with pytest.raises(
        ValueError,
        match="Insufficient data: only 1 row remaining after preprocessing.*at least 50 rows",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_two_rows_after_preprocessing_raises_error():
    """Test that 2 rows (insufficient) raises clear error."""
    # Create dataset with only 2 rows - insufficient for meaningful feature importance
    df = pd.DataFrame(
        {
            "feature1": [1.2, 0.8],
            "feature2": [2.5, 1.1],
            "target": [0, 1],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about insufficient rows
    with pytest.raises(
        ValueError,
        match="Insufficient data: only 2 rows remaining after preprocessing.*at least 50 rows",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_insufficient_rows_with_ignore_errors_returns_empty():
    """Test that insufficient rows returns empty DataFrame when ignore_errors_return_empty=True."""
    df = pd.DataFrame(
        {
            "feature1": [1.2],
            "feature2": [2.5],
            "target": [0],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "ignore_errors_return_empty": True,
            "process_random_seed_int": 42,
        },
    )

    # Should return empty DataFrame instead of raising error
    result = tools["calculate_feature_importance_agent"](msg, config)

    assert result.data["output"].dataframe is not None
    result_df = result.data["output"].dataframe

    # Check that it's empty but has correct structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_no_features_only_target_raises_error():
    """Test that dataset with only target column (no features) raises clear error."""
    df = pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    # Should raise ValueError about no features
    with pytest.raises(
        ValueError,
        match="No feature columns found.*only contains the target column",
    ):
        tools["calculate_feature_importance_agent"](msg, config)


def test_no_features_with_ignore_errors_returns_empty():
    """Test that no features returns empty DataFrame when ignore_errors_return_empty=True."""
    df = pd.DataFrame(
        {
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "ignore_errors_return_empty": True,
            "process_random_seed_int": 42,
        },
    )

    # Should return empty DataFrame instead of raising error
    result = tools["calculate_feature_importance_agent"](msg, config)

    assert result.data["output"].dataframe is not None
    result_df = result.data["output"].dataframe

    # Check that it's empty but has correct structure
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_high_cardinality_categorical_dropped():
    """Categorical columns with >250 unique values are dropped to prevent memory explosion."""
    np.random.seed(42)
    n_samples = 300

    # 300 unique values exceeds the 250 threshold
    df = pd.DataFrame(
        {
            "numeric_feature": np.random.uniform(0, 10, n_samples),
            "low_cardinality_cat": np.random.choice(["A", "B", "C", "D"], n_samples),
            "high_cardinality_cat": [f"id_{i}" for i in range(n_samples)],
            "target": np.random.randint(0, 2, n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    feature_names = results.data["output"].dataframe["feature"].tolist()

    assert "high_cardinality_cat" not in feature_names
    assert "numeric_feature" in feature_names
    assert "low_cardinality_cat" in feature_names


def test_cardinality_boundary_250_kept_251_dropped():
    """Boundary test: exactly 250 unique values kept, 251 dropped."""
    np.random.seed(42)
    n_samples = 260  # Need enough rows for 251 unique values

    # Column with exactly 250 unique values (at threshold) - should be KEPT
    at_threshold = [f"cat_{i % 250}" for i in range(n_samples)]
    # Column with 251 unique values (just over threshold) - should be DROPPED
    over_threshold = [f"cat_{i}" for i in range(251)] + ["cat_0"] * (n_samples - 251)

    df = pd.DataFrame(
        {
            "numeric_feature": np.random.uniform(0, 10, n_samples),
            "at_250_kept": at_threshold,
            "at_251_dropped": over_threshold,
            "target": np.random.randint(0, 2, n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    feature_names = results.data["output"].dataframe["feature"].tolist()

    assert "at_250_kept" in feature_names, "250 unique values should be kept"
    assert "at_251_dropped" not in feature_names, "251 unique values should be dropped"
    assert "numeric_feature" in feature_names


def test_numeric_columns_unaffected_by_cardinality_filter():
    """Cardinality filter only applies to categorical dtypes, not numeric."""
    np.random.seed(42)
    n_samples = 500

    df = pd.DataFrame(
        {
            "numeric_many_unique": np.random.uniform(0, 1000, n_samples),
            "numeric_few_unique": np.random.choice([1.0, 2.0, 3.0], n_samples),
            "target": np.random.randint(0, 2, n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    feature_names = results.data["output"].dataframe["feature"].tolist()

    # Numeric columns kept regardless of unique value count
    assert "numeric_many_unique" in feature_names
    assert "numeric_few_unique" in feature_names


def test_all_categoricals_dropped_still_produces_result():
    """When all categoricals are dropped, tool still works with remaining numeric features."""
    np.random.seed(42)
    n_samples = 300

    df = pd.DataFrame(
        {
            "numeric1": np.random.uniform(0, 10, n_samples),
            "numeric2": np.random.uniform(0, 5, n_samples),
            "high_card_cat1": [f"a_{i}" for i in range(n_samples)],
            "high_card_cat2": [f"b_{i}" for i in range(n_samples)],
            "target": np.random.randint(0, 2, n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    feature_names = results.data["output"].dataframe["feature"].tolist()

    assert "high_card_cat1" not in feature_names
    assert "high_card_cat2" not in feature_names
    assert "numeric1" in feature_names
    assert "numeric2" in feature_names
    assert len(results.data["output"].dataframe) == 2


def test_non_zero_indexed_integer_labels_classification():
    """Test that non-0-indexed integer labels (e.g. [1, 5]) are remapped for XGBoost."""
    np.random.seed(42)
    n_samples = 60
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0, 10, n_samples),
            "feature2": np.random.uniform(0, 5, n_samples),
            "target": np.random.choice([1, 5], n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    result_df = results.data["output"].dataframe

    assert result_df is not None
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 2
    assert (result_df["importance"] >= 0).all()


def test_non_zero_indexed_integer_labels_multiclass():
    """Test that non-0-indexed multiclass integer labels (e.g. [10, 20, 30]) are remapped."""
    np.random.seed(42)
    n_samples = 80
    df = pd.DataFrame(
        {
            "feature1": np.random.randn(n_samples),
            "feature2": np.random.uniform(0, 10, n_samples),
            "feature3": np.random.randn(n_samples) * 3,
            "target": np.random.choice([10, 20, 30], n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    result_df = results.data["output"].dataframe

    assert result_df is not None
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 3
    assert (result_df["importance"] >= 0).all()
    assert result_df["importance"].is_monotonic_decreasing


def test_model_fit_error_with_ignore_errors_returns_empty():
    """Test that model training errors return empty DataFrame when ignore_errors_return_empty=True."""
    np.random.seed(42)
    n_samples = 60
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0, 10, n_samples),
            "target": np.random.choice([0, 1], n_samples),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )
    config = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "process_random_seed_int": 42,
            "ignore_errors_return_empty": True,
            # Invalid hyperparameter to force a training error
            "xgboost_hyperparameters_dict": {"n_estimators": -1},
        },
    )

    results = tools["calculate_feature_importance_agent"](msg, config)
    result_df = results.data["output"].dataframe

    assert result_df is not None
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_target_not_in_dataframe_ignore_errors():
    """Test that missing target column returns empty DataFrame when ignore_errors_return_empty=True."""
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Without flag: raises ValueError
    config_no_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "nonexistent_target",
        },
    )
    with pytest.raises(ValueError, match="not found in DataFrame"):
        tools["calculate_feature_importance_agent"](msg, config_no_flag)

    # With flag: returns empty DataFrame
    config_with_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "nonexistent_target",
            "ignore_errors_return_empty": True,
        },
    )
    results = tools["calculate_feature_importance_agent"](msg, config_with_flag)
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_fill_value_cast_error_ignore_errors():
    """Test that uncastable fill value returns empty DataFrame when ignore_errors_return_empty=True."""
    np.random.seed(42)
    target = np.random.randint(0, 10, 50).tolist()
    # Set some values to None to trigger fill logic
    for i in range(10):
        target[i] = None

    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": target,
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Without flag: raises ValueError
    config_no_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "fill_target_missing_value": "not_a_number",
        },
    )
    with pytest.raises(ValueError, match="Cannot cast fill_target_missing_value"):
        tools["calculate_feature_importance_agent"](msg, config_no_flag)

    # With flag: returns empty DataFrame
    config_with_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "fill_target_missing_value": "not_a_number",
            "ignore_errors_return_empty": True,
        },
    )
    results = tools["calculate_feature_importance_agent"](msg, config_with_flag)
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_datetime_column_collision_ignore_errors():
    """Test that datetime column collision returns empty DataFrame when ignore_errors_return_empty=True."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=50, freq="D")
    df = pd.DataFrame(
        {
            "timestamp": dates,
            "timestamp_year": np.random.uniform(0, 1, 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Without flag: raises ValueError
    config_no_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
        },
    )
    with pytest.raises(ValueError, match="already exists in the DataFrame"):
        tools["calculate_feature_importance_agent"](msg, config_no_flag)

    # With flag: returns empty DataFrame
    config_with_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "ignore_errors_return_empty": True,
        },
    )
    results = tools["calculate_feature_importance_agent"](msg, config_with_flag)
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_invalid_output_level_ignore_errors():
    """Test that invalid output_level_str returns empty DataFrame when ignore_errors_return_empty=True."""
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "feature1": np.random.uniform(0.5, 5.5, 50),
            "feature2": np.random.uniform(1.0, 4.5, 50),
            "target": np.random.randint(0, 2, 50),
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"input": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Without flag: raises ValueError
    config_no_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "output_level_str": "invalid_level",
        },
    )
    with pytest.raises(ValueError, match="output_level_str"):
        tools["calculate_feature_importance_agent"](msg, config_no_flag)

    # With flag: returns empty DataFrame
    config_with_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "model_type_str": "classification",
            "output_level_str": "invalid_level",
            "ignore_errors_return_empty": True,
        },
    )
    results = tools["calculate_feature_importance_agent"](msg, config_with_flag)
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0


def test_missing_input_source_ignore_errors():
    """Test that missing input source returns empty DataFrame when ignore_errors_return_empty=True."""
    df = pd.DataFrame(
        {
            "feature1": [1.0, 2.0],
            "target": [0, 1],
        }
    )

    msg = ServiceMessage(
        metadata={}, data={"wrong_key": ServiceData(uri="about:blank", dataframe=df)}
    )

    # Without flag: raises KeyError
    config_no_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
        },
    )
    with pytest.raises(KeyError):
        tools["calculate_feature_importance_agent"](msg, config_no_flag)

    # With flag: returns empty DataFrame
    config_with_flag = ServiceConfig(
        input_sources={"input": "input"},
        parameters={
            "dataframe_target_column_name": "target",
            "ignore_errors_return_empty": True,
        },
    )
    results = tools["calculate_feature_importance_agent"](msg, config_with_flag)
    result_df = results.data["output"].dataframe
    assert "feature" in result_df.columns
    assert "importance" in result_df.columns
    assert len(result_df) == 0
