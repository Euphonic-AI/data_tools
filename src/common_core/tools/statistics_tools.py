"""Tools for statistical Analysis."""

# Standard Libraries
from logging import Logger
import collections

# Third-party Libraries
import pandas as pd

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger


@define_tool(
    optional_parameters=["dataframe_extended_info_bool"],
    category="inspect",
    display_name="Columns Info",
    parameter_types={
        "dataframe_extended_info_bool": "bool",
    },
)
def inspect_columns_info(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("inspect_columns_info"),
) -> ServiceMessage:
    r"""
    Provide data type and descriptive statistics for each column in a DataFrame.

    ## Function Description
    This function analyzes each DataFrame within the input ServiceMessage. It generates a DataFrame containing
    information about each column, including its data type, unique values, null counts, top value, frequency,
    and count.  Additionally, if the 'extended_info' parameter in the 'config.parameters' dictionary is set to True,
    it will calculate and include extended statistics such as mean, standard deviation, minimum, maximum, median,
    quartiles, skewness, kurtosis, and interquartile range (IQR) for numeric columns.
    **Note:** If a column contains non-hashable types (e.g., lists, dicts), it will not calculate extended statistics
    for that column, but will still include basic information.

    ### Required Input Sources:
    - Any DataFrame contained in the ServiceMessage's `data` dictionary.

    ### Optional Parameters:
    - dataframe_extended_info_bool: Boolean flag (default: False). If True, calculate extended statistics for numeric columns.

    ### Returns:
        ServiceMessage: A new message containing DataFrames, each representing the column information of the
        corresponding input DataFrame.
        The output DataFrames will have columns for 'name', 'dtype', 'unique', 'null', 'top', 'freq', 'count'.
        If 'extended_info' is True, additional columns will be included for 'mean', 'std', 'min', 'max',
        'median', 'q1', 'q2', 'q3', 'skew', 'kurtosis', and 'iqr'.

    ## Node Usage Example:
    ### Input Data:
    #### input-data.output    |email|firstname|lastname|jobtitle|age|
    |-----|---------|--------|--------|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32|

    ### Node Configuration:
    ```json
        [
            {
              "name": "column-info",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"input-data.output\"},\n    \"parameters\": {\n        \"dataframe_extended_info_bool\": true\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "inspect_columns_info"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"input-data\"]"
                  }
                ]
              },
              "dependencies": [
                "input-data"
              ]
            }
          ]
    ```
    ### Results:
    #### output
    |name|source|dtype|unique|null|top|freq|count|mean|std|min|max|median|q1|q2|q3|skew|kurtosis|iqr|
    |----|----|-----|----|---|----|-----|----|---|---|---|------|--|--|--|----|--------|---|
    |email|input|object|1|0|aiden.kelly@org047.example.com|1|1|None|None|None|None|None|None|None|None|None|None|None|
    |firstname|input|object|1|0|Aiden|1|1|None|None|None|None|None|None|None|None|None|None|None|
    |lastname|input|object|1|0|Kelly|1|1|None|None|None|None|None|None|None|None|None|None|None|
    |jobtitle|input|object|1|0|Software Engineer|1|1|None|None|None|None|None|None|None|None|None|None|None|
    |age|int64|input|1|0|32|1|1|32.0|0.0|32.0|32.0|32.0|32.0|32.0|32.0|0.0|0.0|0.0|
    """  # noqa: E501
    temp_df = pd.DataFrame()

    for servicedata_name, servicedata in msg.data.items():
        input_df: pd.DataFrame = servicedata.dataframe

        col_info = []
        for col in input_df.columns:
            # Check if the column contains hashable types before calculating stats.
            is_hashable = True
            first_valid_item = (
                input_df[col].dropna().iloc[0]
                if not input_df[col].dropna().empty
                else None
            )

            if first_valid_item is not None and not isinstance(
                first_valid_item, collections.abc.Hashable
            ):
                is_hashable = False

            if is_hashable:

                temp_top = (
                    input_df[col].mode().values[0]
                    if not input_df[col].mode().empty
                    else None
                )
                temp_freq = (
                    input_df[col].value_counts().values[0]
                    if not input_df[col].value_counts().empty
                    else None
                )

                # Append Common Column Information
                statistics = {
                    "name": col,
                    "source": servicedata_name,
                    "dtype": str(input_df[col].dtype),
                    "unique": input_df[col].nunique(),
                    "null": input_df[col].isnull().sum(),
                    "top": temp_top,
                    "freq": temp_freq,
                    "count": input_df[col].count(),
                }

                # Append Extended Column Information
                if config.parameters.get("dataframe_extended_info_bool", False):
                    # Initialize all extended statistics to None
                    statistics.update(
                        {
                            "mean": None,
                            "std": None,
                            "min": None,
                            "max": None,
                            "median": None,
                            "q1": None,
                            "q2": None,
                            "q3": None,
                            "skew": None,
                            "kurtosis": None,
                            "iqr": None,
                        }
                    )

                    if input_df[col].dtype in [int, float]:
                        statistics.update(
                            {
                                "mean": input_df[col].mean(),
                                "std": input_df[col].std(),
                                "min": input_df[col].min(),
                                "max": input_df[col].max(),
                                "median": input_df[col].median(),
                                "q1": input_df[col].quantile(0.25),
                                "q2": input_df[col].quantile(0.5),
                                "q3": input_df[col].quantile(0.75),
                                "skew": input_df[col].skew(),
                                "kurtosis": input_df[col].kurt(),
                                "iqr": input_df[col].quantile(0.75)
                                - input_df[col].quantile(0.25),
                            }
                        )
                col_info.append(statistics)
            else:
                # If the column is not hashable, we still want to include it but without extended stats
                statistics = {
                    "name": col,
                    "source": servicedata_name,
                    "dtype": str(input_df[col].dtype),
                    "unique": None,
                    "null": input_df[col].isnull().sum(),
                    "top": None,
                    "freq": None,
                    "count": input_df[col].count(),
                }
                col_info.append(statistics)

        temp_df = pd.concat([temp_df, pd.DataFrame.from_dict(col_info)])

    # Replace all NaN with None
    temp_df = temp_df.replace({pd.NA: None})

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
    )


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_sampling_method_str", "dataframe_sample_size"],
    optional_parameters=[
        "dataframe_random_seed_int",
        "dataframe_groupby_column_names_list",
    ],
    category="transform",
    display_name="Sample Dataframe",
    parameter_types={
        "dataframe_sampling_method_str": "str",
        "dataframe_sample_size": "float",
        "dataframe_random_seed_int": "int",
        "dataframe_groupby_column_names_list": "list",
    },
    parameter_enums={
        "dataframe_sampling_method_str": ["first", "last", "random", "random_fraction"],
    },
)
def transform_sample_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_sample_dataframe"),
) -> ServiceMessage:
    r"""
    Sample rows from a DataFrame based on specified method and size.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary. It then samples rows from this DataFrame according to the method specified in 'dataframe_sampling_method_str'
    and the size specified in 'dataframe_sample_size'.

    ### Required Input Sources:
    - input: DataFrame to sample rows from.

    ### Required Parameters:
    - dataframe_sampling_method_str: The sampling method to use. Valid options are:
        - 'first': Select the first N rows.
        - 'last': Select the last N rows.
        - 'random': Select N rows randomly.
        - 'random_fraction': Select a fraction of rows randomly.
    - dataframe_sample_size: The number of rows (N) or fraction (F) to sample.
        - For 'first', 'last', 'random': This must be a positive integer (N).
        - For 'random_fraction': This must be a float (F) between 0.0 and 1.0.

    ### Optional Parameters:
    - dataframe_random_seed_int: An integer seed for the random number generator used in 'random' and 'random_fraction' methods.
      Ensures reproducibility of the random sample. If not provided, the sample will vary on each run.
    - dataframe_groupby_column_names_list: List of columns to group by before sampling. When specified, the sampling will be performed
      within each group independently, ensuring that each group is sampled according to the specified method and size.

    ### Returns:
        ServiceMessage: A new message containing the sampled DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Examples:

    ### Input Data:
    #### input_data.output    |id|value|category|
    |---|---|---|
    |1|10|A|
    |2|25|B|
    |3|5|A|
    |4|30|C|
    |5|15|B|
    |6|20|A|
    |7|35|C|
    |8|12|A|
    |9|18|B|
    |10|22|C|

    ### Example 1: Get First 3 Rows
    #### Node Configuration:
    ```json
        [
            {
              "name": "sample-first-3",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  { "name": "config", "value": "{\n\"input_sources\": {\"input\": \"input_data.output\"},\n\"parameters\": {\n\"dataframe_sampling_method_str\": \"first\",\n\"dataframe_sample_size\": 3\n}\n}\n" },
                  { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                  { "name": "node_type", "value": "transform_sample_dataframe" },
                  { "name": "dependencies", "value": "[\"input-node\"]" }
                ]
              },
              "dependencies": ["input-node"]
            }
        ]
    ```
    #### Results:
    ##### output
    |id|value|category|
    |---|---|---|
    |1|10|A|
    |2|25|B|
    |3|5|A|

    ### Example 2: Get Last 2 Rows
    #### Node Configuration:
    ```json
        [
            {
              "name": "sample-last-2",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  { "name": "config", "value": "{\n\"input_sources\": {\"input\": \"input_data.output\"},\n\"parameters\": {\n\"dataframe_sampling_method_str\": \"last\",\n\"dataframe_sample_size\": 2\n}\n}\n" },
                  { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                  { "name": "node_type", "value": "transform_sample_dataframe" },
                  { "name": "dependencies", "value": "[\"input-node\"]" }
                ]
              },
              "dependencies": ["input-node"]
            }
        ]
    ```
    #### Results:
    ##### output
    |id|value|category|
    |---|---|---|
    |9|18|B|
    |10|22|C|

    ### Example 3: Get 4 Random Rows (Reproducible)
    #### Node Configuration:
    ```json
        [
            {
              "name": "sample-random-4",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  { "name": "config", "value": "{\n\"input_sources\": {\"input\": \"input_data.output\"},\n\"parameters\": {\n\"dataframe_sampling_method_str\": \"random\",\n\"dataframe_sample_size\": 4,\n\"dataframe_random_seed_int\": 42\n}\n}\n" },
                  { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                  { "name": "node_type", "value": "transform_sample_dataframe" },
                  { "name": "dependencies", "value": "[\"input-node\"]" }
                ]
              },
              "dependencies": ["input-node"]
            }
        ]
    ```
    #### Results (with seed 42):
    ##### output
    |id|value|category|
    |---|---|---|
    |9|18|B|
    |1|10|A|
    |7|35|C|
    |4|30|C|


    ### Example 4: Get 30% Random Rows (Reproducible)
    #### Node Configuration:
    ```json
        [
            {
              "name": "sample-random-fraction",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  { "name": "config", "value": "{\n\"input_sources\": {\"input\": \"input_data.output\"},\n\"parameters\": {\n\"dataframe_sampling_method_str\": \"random_fraction\",\n\"dataframe_sample_size\": 0.3,\n\"dataframe_random_seed_int\": 123\n}\n}\n" },
                  { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                  { "name": "node_type", "value": "transform_sample_dataframe" },
                  { "name": "dependencies", "value": "[\"input-node\"]" }
                ]
              },
              "dependencies": ["input-node"]
            }
        ]
    ```
    #### Results (with seed 123, 30% of 10 rows = 3 rows):
    ##### output
    |id|value|category|
    |---|---|---|
    |7|35|C|
    |2|25|B|
    |5|15|B|

    ### Example 5: Sample 2 Random Rows per Category (Group Sampling)
    #### Node Configuration:
    ```json
        [
            {
              "name": "sample-by-category",
              "templateRef": { "name": "eai-tools", "template": "eai-tools" },
              "arguments": {
                "parameters": [
                  { "name": "config", "value": "{\n\"input_sources\": {\"input\": \"input_data.output\"},\n\"parameters\": {\n\"dataframe_sampling_method_str\": \"random\",\n\"dataframe_sample_size\": 2,\n\"dataframe_random_seed_int\": 42,\n\"dataframe_groupby_column_names_list\": [\"category\"]\n}\n}\n" },
                  { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                  { "name": "node_type", "value": "transform_sample_dataframe" },
                  { "name": "dependencies", "value": "[\"input-node\"]" }
                ]
              },
              "dependencies": ["input-node"]
            }
        ]
    ```
    #### Results (with seed 42, 2 random rows from each category):
    ##### output
    |id|value|category|
    |---|---|---|
    |3|5|A|
    |6|20|A|
    |2|25|B|
    |9|18|B|
    |4|30|C|
    |10|22|C|

    """  # noqa: E501
    # Get the input dataframe
    input_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe
    output_df: pd.DataFrame = pd.DataFrame(columns=input_df.columns).astype(
        input_df.dtypes
    )  # Initialize empty with same columns and dtypes

    # Get parameters
    method = config.parameters["dataframe_sampling_method_str"]
    size_param = config.parameters["dataframe_sample_size"]
    random_seed = config.parameters.get("dataframe_random_seed_int", None)
    groupby_columns = config.parameters.get("dataframe_groupby_column_names_list", [])

    # Handle empty input dataframe
    if input_df.empty:
        logger.warning("Input DataFrame is empty. Returning empty DataFrame.")
        return ServiceMessage(
            metadata=msg.metadata,
            data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
        )

    # Perform sampling based on method
    try:
        # Validate groupby columns exist if specified
        if groupby_columns:
            missing_cols = set(groupby_columns) - set(input_df.columns)
            if missing_cols:
                raise ValueError(
                    f"Group by columns not found in DataFrame: {missing_cols}"
                )

        # Helper function to sample within a group
        def sample_group(group_df):
            group_rows = len(group_df)

            if method == "first":
                n = int(size_param)
                if n < 0:
                    raise ValueError(
                        "Sample size (N) for 'first' method must be non-negative."
                    )
                return group_df.head(n)

            elif method == "last":
                n = int(size_param)
                if n < 0:
                    raise ValueError(
                        "Sample size (N) for 'last' method must be non-negative."
                    )
                return group_df.tail(n)

            elif method == "random":
                n = int(size_param)
                if n < 0:
                    raise ValueError(
                        "Sample size (N) for 'random' method must be non-negative."
                    )
                if n > group_rows:
                    n = group_rows  # Sample all rows in group if n is too large
                return group_df.sample(n=n, random_state=random_seed, replace=False)

            elif method == "random_fraction":
                frac = float(size_param)
                if not (0.0 <= frac <= 1.0):
                    raise ValueError(
                        f"Fraction ({frac}) for 'random_fraction' method must be between 0.0 and 1.0."
                    )
                return group_df.sample(
                    frac=frac, random_state=random_seed, replace=False
                )

            else:
                valid_methods = ["first", "last", "random", "random_fraction"]
                raise ValueError(
                    f"Invalid sampling method '{method}'. Must be one of {valid_methods}."
                )

        # Apply sampling to each group
        # Use a list to collect sampled groups to avoid pandas deprecation warnings
        if groupby_columns:
            sampled_groups = []
            for name, group in input_df.groupby(groupby_columns):
                sampled = sample_group(group)
                sampled_groups.append(sampled)
            output_df = pd.concat(sampled_groups, ignore_index=True)
        else:
            # When no groupby columns, treat entire dataframe as one group
            output_df = sample_group(input_df)

        # Log appropriate message based on whether grouping was used
        if groupby_columns:
            logger.info(
                f"Sampled within {len(input_df.groupby(groupby_columns))} groups. "
                f"Total rows selected: {len(output_df)} (method={method}, seed={random_seed})."
            )
        else:
            logger.info(
                f"Selected {len(output_df)} rows (method={method}, seed={random_seed})."
            )

    except ValueError as ve:
        logger.error(f"Configuration error for sampling: {ve}")
        raise ve
    except TypeError as te:
        logger.error(
            f"Type error in sample size parameter: {te}. Ensure it's integer for N or float for fraction."
        )
        raise TypeError(
            f"Type error in sample size parameter: {te}. Ensure it's integer for N or float for fraction."
        ) from te
    except Exception as e:
        logger.error(f"An unexpected error occurred during sampling: {e}")
        raise e

    # reset index
    output_df.reset_index(drop=True, inplace=True)
    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )
