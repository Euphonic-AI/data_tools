"""This module contains the transform_filter_dataframe tool."""

# Standard Libraries
from logging import Logger
import re
import uuid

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


@define_tool(
    required_input_sources=["input"],
    required_parameters=["dataframe_formula"],
    optional_parameters=["dataframe_ignore_errors_bool"],
    category="transform",
    display_name="Filter Dataframe",
    parameter_types={
        "dataframe_formula": "str",
        "dataframe_ignore_errors_bool": "bool",
    },
)
def transform_filter_dataframe(
    msg: ServiceMessage,
    config: ServiceConfig = ServiceConfig(),
    logger: Logger = get_logger("transform_filter_dataframe"),
) -> ServiceMessage:
    r"""
    Filter a DataFrame based on a formula.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then applies the formula defined in the 'formula' key of the `config.parameters` dictionary to each row of the
    DataFrame.
    Rows where the formula evaluates to True are kept in the output DataFrame.

    ### Required Input Sources:
    - input: DataFrame to filter

    ### Required Parameters:
    - dataframe_formula: Formula to apply to each row. The formula must be a valid Python expression that can be evaluated using
        the `eval` function. Additionally, any static values must be inclosed in single quotes,
        eg. `'static_value'`.
        - Example: ```email.find('@gmail.com') != -1``` will return `True` if the email contains '@gmail.com'.
        - Example: ```name == 'John'``` will return `True` if the name is 'John'.
        - Example: ```age > 18``` will return `True` if the age is greater than 18.

        The formula can reference columns in the DataFrame by their name, and it can use standard Python operators and
        functions.
        The following Python libraries are supported:
            - `random`: for random number generation
            - `math`: for mathematical functions
            - `datetime`: for date and time operations
            - `uuid`: for generating unique identifiers
            - `re`: for regular expressions
            - `json`: for JSON encoding and decoding
            - `ast`: for abstract syntax tree operations
            - `pandas` (as `pd` or `pandas`): e.g. `pd.isna(col)`
            - `pystache`, `markdown2`, `dateutil.parser` (as `parser`), `hashlib`, `urllib.parse` (as `urllib`)
            - `base64`

        Python built-ins are restricted to a safe allowlist (arithmetic, type
        constructors, sequence helpers, predicates). Code-execution
        (`eval`, `exec`, `__import__`), I/O (`open`, `print`), and namespace
        introspection (`getattr`, `globals`, etc.) are blocked.

    ### Optional Parameters:
    - dataframe_ignore_errors_bool: Boolean flag indicating whether to ignore errors that occur during formula evaluation. If set to
        `True`, any row whose formula raises is treated as if it evaluated to `True` and is kept in the output DataFrame;
        the error itself is swallowed. If `False` (default), the error is re-raised and filtering fails.

    ### Returns:
        ServiceMessage: A new message containing the filtered DataFrame in the 'output' key of the `data` dictionary.

    ### Notes:
    - **WARNING**: "null" doesn't exist in Python and the filter strings must be valid Python expressions.
      - Therefore, to filter for null values use: `mycolumn is None or str(mycolumn) == 'nan' or str(mycolumn) == 'null' or str(mycolumn) == ''`.
      - To filter for not null values use: `mycolumn is not None and str(mycolumn) != 'nan' and str(mycolumn) != 'null' and str(mycolumn) != ''`.
    - Any columns with special characters will have the special characters replaced with underscores. For example, a column named `age group` will be renamed to `age_group`.
    - This only applies to the formula context, not the DataFrame itself. The original DataFrame column names remain unchanged.

    ## Node Usage Example 1:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|salary|
    |---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|100000|
    |john.smith@org047.example.com|John|Smith|Data Scientist|120000|
    |jane.doe@org047.example.com|Jane|Doe|Project Manager|150000|

    ### Node Configuration:
    ```json
        [
            {
              "name": "filter-high-salaries",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"dataframe_formula\": \"salary > 120000\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_filter_dataframe"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |email|firstname|lastname|jobtitle|salary|
    |---|---|---|---|---|
    |jane.doe@org047.example.com|Jane|Doe|Project Manager|150000|

    ## Node Usage Example 2:
    ### Input Data:
    #### select-contact-info.output    |email|firstname|lastname|jobtitle|salary|
    |---|---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|100000|
    |john.smith@org047.example.com|John|Smith|Data Scientist|120000|
    |jane.doe@org047.example.com|Jane|Doe|Project Manager|150000|

    ### Node Configuration:
    ```json
      [
            {
              "name": "filter-high-salaries",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n    \"input_sources\": {\"input\": \"select-contact-info.output\"},\n    \"parameters\": {\n        \"dataframe_formula\": \"lastname.find('Smith') != -1\"\n    }\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_filter_dataframe"
                  },
                  {
                    "name": "dependencies",
                    "value": "[\"select-contact-info\"]"
                  }
                ]
              },
              "dependencies": [
                "select-contact-info"
              ]
            }
          ]
    ```

    ### Results:
    #### output
    |email|firstname|lastname|jobtitle|salary|
    |---|---|---|---|---|
    |john.smith@org047.example.com|John|Smith|Data Scientist|120000|

    """  # noqa: E501
    available_libraries = formula_available_libraries()
    eval_globals = safe_eval_globals(available_libraries)

    temp_df: pd.DataFrame = msg.data[config.input_sources["input"]].dataframe.copy(
        deep=True
    )
    temp_df.reset_index(drop=True, inplace=True)

    output_df: pd.DataFrame = pd.DataFrame(columns=temp_df.columns).astype(
        temp_df.dtypes
    )
    column_name = f"u{uuid.uuid4().hex}"
    formula = re.sub(r"(?<![\\])'", '"', config.parameters.get("dataframe_formula", ""))
    ignore_errors = config.parameters.get("dataframe_ignore_errors_bool", False)
    # Apply the formula to the column, note this should be changed
    # to a more secure method

    if len(temp_df) != 0:
        for index, row in temp_df.iterrows():
            row_dict = row.to_dict()
            # for each row key replace special characters with underscores
            row_dict = {
                strip_special_characters_from_string(k): v for k, v in row_dict.items()
            }
            try:
                temp_df.at[index, column_name] = eval(formula, eval_globals, row_dict)
            except Exception:
                if ignore_errors:
                    temp_df.at[index, column_name] = True
                else:
                    raise

        # Filter the dataframe to only include rows where the formula is true
        output_df = temp_df.query(f"{column_name} == True").drop(columns=[column_name])

    return ServiceMessage(
        metadata=msg.metadata,
        data={"output": ServiceData(uri="about:blank", dataframe=output_df)},
    )
