"""This module contains the transform_apply_formula tool."""

# Standard Libraries
from logging import Logger

# Third Party Libraries
import pandas as pd

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceData,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.tools.tool_utilities import (
    strip_special_characters_from_string,
    safe_eval_globals,
    formula_available_libraries,
)
from common_core.utils.logger_utils import get_logger
from common_core.utils.dtype_utils import convert_column_dtype


@define_tool(
    required_input_sources=["input"],
    required_parameters=[],
    optional_parameters=[
        "dataframe_column_name",
        "dataframe_formula",
        "dataframe_formula_list",
        "dataframe_ignore_errors_bool",
    ],
    category="transform",
    display_name="Apply Formula",
    parameter_types={
        "dataframe_column_name": "str",
        "dataframe_formula": "str",
        "dataframe_formula_list": "list",
        "dataframe_ignore_errors_bool": "bool",
    },
)
def transform_apply_formula(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_apply_formula"),
) -> ServiceMessage:
    r"""
    Apply one or more formulas to columns in a DataFrame.

    ## Function Description
    This function takes a DataFrame from the specified input source and applies formulas to create or modify columns.
    It can operate in two modes:
    1.  **Single Formula Mode:** Apply a single formula to a single column using `dataframe_column_name` and `dataframe_formula`.
    2.  **List Formula Mode:** Apply a series of formulas sequentially using `dataframe_formula_list`. This allows a later formula to reference a column created by an earlier formula in the same list.

    **Note:** Formulas are evaluated per row — each column reference resolves
    to a Python scalar (e.g. a ``pd.Timestamp``), not a pandas ``Series``. Use
    scalar-style attribute access (``CreatedDate.year``), not the ``.dt``
    accessor (``CreatedDate.dt.year``), which only exists on Series.

    The formula(s) can utilize predefined functions and variables from the following Python libraries:
    - random
    - math
    - datetime
    - uuid
    - re
    - json
    - pystache
    - markdown2
    - dateutil.parser (as `parser`)
    - hashlib
    - urllib.parse (as `urllib`)
    - ast
    - base64
    - pandas (as `pd` or `pandas`)

    Python built-ins are restricted to a safe allowlist: arithmetic
    (`abs`, `min`, `max`, `sum`, `round`, `pow`, `divmod`), type
    constructors (`int`, `float`, `str`, `bool`, `bytes`, `list`,
    `tuple`, `dict`, `set`, `frozenset`), sequence helpers (`len`,
    `range`, `enumerate`, `zip`, `sorted`, `reversed`, `map`, `filter`,
    `iter`, `next`), predicates (`any`, `all`), `isinstance`/`type`,
    and simple conversions / formatting (`chr`, `ord`, `bin`, `hex`,
    `oct`, `format`, `repr`, `hash`). Code-execution (`eval`, `exec`,
    `compile`), I/O (`open`, `input`, `print`), and namespace
    introspection (`getattr`, `globals`, `locals`, etc.) are blocked.
    `__import__` is allowed so stdlib functions that lazy-import
    (e.g. `datetime.strftime`) keep working.

    ### Required Input Sources:
    - input: DataFrame to apply the formula(s) to.

    ### Optional Parameters:
    - dataframe_column_name (str): Name of the column to apply the formula to (for single formula mode).
    - dataframe_formula (str): Formula to apply to the specified column (for single formula mode).
        - The formula must be a valid Python expression that can be evaluated using the `eval` function.
        - Static string values must be enclosed in single quotes, e.g., `'static_value'`.
        - Example: `email.find('@gmail.com') != -1`
        - Example: `math.ceil(age / 10) * 10`
        - Example (dateutil): `parser.parse(date_col).strftime('%Y-%m')`
        - Example (hashlib): `hashlib.md5(email_col.encode()).hexdigest()`
        - Example (urllib): `urllib.urlparse(url_col).netloc`
    - dataframe_formula_list (list): An ordered list of formula objects to apply sequentially. Each object in the list should be a dictionary with "column_name" and "formula" keys, and an optional "dtype" key for type conversion.
        - Required keys:
            - "column_name" (str): Name of the column to create or modify
            - "formula" (str): Python expression to evaluate
        - Optional keys:
            - "dtype" (str): Target data type for the column. Supported types:
                - Python types: "int", "float", "str", "bool", "list", "dict"
                - Pandas nullable types: "Int64", "Float64", "string", "boolean"
                - Other pandas types: "int64", "float64"
        - Example (basic): `[{"column_name": "age_group", "formula": "math.ceil(age / 10) * 10"}, {"column_name": "age_group_label", "formula": f"'Age Group: {age_group}'"}]`
        - Example (with dtype): `[{"column_name": "age_double", "formula": "age * 2", "dtype": "int"}, {"column_name": "score", "formula": "points / 10", "dtype": "Float64"}]`
    - dataframe_ignore_errors_bool (bool): Flag indicating whether to ignore errors during formula evaluation and dtype conversion. If True, errors are logged and original values are used; if False, the function fails. Defaults to False.

    ### Returns:
        ServiceMessage: A new message containing the modified DataFrame in the 'output' key of the `data` dictionary.

    **Notes:**
    - Any columns with special characters will have the special characters replaced with underscores. For example, a column named `age group` will be renamed to `age_group`.
    - This only applies to the formula context, not the DataFrame itself. The original DataFrame column names remain unchanged.


    ## Node Usage Example (Single Formula):
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|age|
    |---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32|

    ### Node Configuration:
    ```json
        [
            {
                "name": "apply-age-formula",
                "templateRef": { "name": "eai-tools", "template": "eai-tools" },
                "arguments": {
                    "parameters": [
                        {
                            "name": "config",
                            "value": "{\n  \"input_sources\": {\"input\": \"select-contact-info.output\"},\n  \"parameters\": {\n    \"dataframe_column_name\": \"age_group\",\n    \"dataframe_formula\": \"math.ceil(age / 10) * 10\"\n  }\n}\n"
                        },
                        { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                        { "name": "node_type", "value": "transform_apply_formula" },
                        { "name": "dependencies", "value": "[\"select-contact-info\"]" }
                    ]
                },
                "dependencies": ["select-contact-info"]
            }
        ]
    ```
    ### Results:
    |email|firstname|lastname|jobtitle|age|age_group|
    |---|---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32|40|

    ## Node Usage Example (Multiple Formulas):
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|age|
    |---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32|

    ### Node Configuration:
    ```json
        [
            {
                "name": "apply-sequential-formulas",
                "templateRef": { "name": "eai-tools", "template": "eai-tools" },
                "arguments": {
                    "parameters": [
                        {
                            "name": "config",
                            "value": "{\n  \"input_sources\": {\"input\": \"select-contact-info.output\"},\n  \"parameters\": {\n    \"dataframe_formula_list\": [\n      {\"column_name\": \"full_name\", \"formula\": \"firstname + ' ' + lastname\"},\n      {\"column_name\": \"name_length\", \"formula\": \"len(full_name)\"}\n    ]\n  }\n}\n"
                        },
                        { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                        { "name": "node_type", "value": "transform_apply_formula" },
                        { "name": "dependencies", "value": "[\"select-contact-info\"]" }
                    ]
                },
                "dependencies": ["select-contact-info"]
            }
        ]
    ```
    ### Results:
    |email|firstname|lastname|jobtitle|age|full_name|name_length|
    |---|---|---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32|Aiden Kelly|11|

    ## Node Usage Example (With Dtype Specification):
    ### Input Data:
    #### contact-data.output    |name|age|points|
    |---|---|---|
    |Alice|25|85.5|
    |Bob|30|92.3|

    ### Node Configuration:
    ```json
        [
            {
                "name": "apply-formulas-with-types",
                "templateRef": { "name": "eai-tools", "template": "eai-tools" },
                "arguments": {
                    "parameters": [
                        {
                            "name": "config",
                            "value": "{\n  \"input_sources\": {\"input\": \"contact-data.output\"},\n  \"parameters\": {\n    \"dataframe_formula_list\": [\n      {\"column_name\": \"age_double\", \"formula\": \"age * 2\", \"dtype\": \"int\"},\n      {\"column_name\": \"score\", \"formula\": \"points / 10\", \"dtype\": \"Float64\"},\n      {\"column_name\": \"name_upper\", \"formula\": \"name.upper()\", \"dtype\": \"str\"}\n    ]\n  }\n}\n"
                        },
                        { "name": "metadata", "value": "{{workflow.parameters.metadata}}" },
                        { "name": "node_type", "value": "transform_apply_formula" },
                        { "name": "dependencies", "value": "[\"contact-data\"]" }
                    ]
                },
                "dependencies": ["contact-data"]
            }
        ]
    ```
    ### Results:
    |name|age|points|age_double|score|name_upper|
    |---|---|---|---|---|---|
    |Alice|25|85.5|50|8.55|ALICE|
    |Bob|30|92.3|60|9.23|BOB|

    Note: age_double is converted to int, score uses nullable Float64, name_upper is explicitly str.
    """  # noqa: E501
    available_libraries = formula_available_libraries()
    eval_globals = safe_eval_globals(available_libraries)

    # Set defaults and get a copy of the dataframe
    temp_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy(
        deep=True
    )
    ignore_errors = config.parameters.get("dataframe_ignore_errors_bool", False)

    # --- Input Validation ---
    has_single_formula = (
        "dataframe_column_name" in config.parameters
        and "dataframe_formula" in config.parameters
    )
    has_formula_list = "dataframe_formula_list" in config.parameters

    if has_single_formula and has_formula_list:
        raise ValueError(
            "Provide either 'dataframe_column_name' and 'dataframe_formula' OR 'dataframe_formula_list', but not both."
        )

    if not has_single_formula and not has_formula_list:
        raise ValueError(
            "Missing required parameters."
            "Provide either 'dataframe_column_name' and 'dataframe_formula' OR 'dataframe_formula_list'."
        )

    # --- Prepare list of formulas to apply ---
    formulas_to_apply = []
    if has_single_formula:
        formulas_to_apply.append(
            {
                "column_name": config.parameters["dataframe_column_name"],
                "formula": config.parameters["dataframe_formula"],
            }
        )
    else:  # has_formula_list
        formulas_to_apply = config.parameters["dataframe_formula_list"]
        if not isinstance(formulas_to_apply, list):
            raise TypeError(
                "Parameter 'dataframe_formula_list' must be a list of dictionaries."
            )

    # --- Apply formulas sequentially ---
    # WARNING: This iterates row by row and can be slow on very large datasets.
    # It is necessary to allow formulas to reference columns created in previous steps of the list.
    for formula_item in formulas_to_apply:
        if (
            not isinstance(formula_item, dict)
            or "column_name" not in formula_item
            or "formula" not in formula_item
        ):
            raise ValueError(
                "Each item in 'dataframe_formula_list' must be a dictionary with 'column_name' and 'formula' keys."
            )

        column_name = formula_item["column_name"]
        formula_str = formula_item["formula"]
        dtype_spec = formula_item.get("dtype", None)  # Optional dtype specification

        # Add the column if it does not exist
        if column_name not in temp_df.columns:
            temp_df[column_name] = None

        # Use apply to iterate over rows and execute the formula for each row
        # This allows sequential dependency as the dataframe `temp_df` is updated after each formula in the list
        new_column_values = []
        if len(temp_df) != 0:
            for index, row in temp_df.iterrows():
                row_dict = row.to_dict()
                row_dict = {
                    strip_special_characters_from_string(k): v
                    for k, v in row_dict.items()
                }

                try:
                    # eval_globals carries our curated libraries plus an immutable
                    # builtins allowlist; row_dict supplies the row-local names.
                    result = eval(formula_str, eval_globals, row_dict)
                    new_column_values.append(result)
                except Exception as e:
                    if ignore_errors:
                        logger.warning(
                            f"Error evaluating formula for column '{column_name}' at row {index}: {e}"
                        )
                        new_column_values.append(str(e))
                    else:
                        logger.error(
                            f"Failed to evaluate formula for column '{column_name}' at row {index}: {e}"
                        )
                        raise e

        # Apply dtype conversion if specified
        if dtype_spec:
            converted_series = convert_column_dtype(
                new_column_values,
                dtype_spec,
                column_name,
                ignore_errors=ignore_errors,
                logger=logger,
            )
            temp_df[column_name] = converted_series
        else:
            temp_df[column_name] = new_column_values

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=temp_df)},
    )
