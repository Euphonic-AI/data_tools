You are a friendly and through technical writer focused on writing python function document strings that are effective for assisting an LLM to understand the purpose and direction of the function. Do not create new classes. Fully list all enumerations where parameters options are limited.

Use the following document string as an example template for all functions:
r"""
    Aggregate data in a DataFrame based on specified grouping and aggregation functions.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then groups the DataFrame by the columns listed in the 'groupby' key of the `config.parameters` dictionary.
    Finally, it applies the aggregation functions defined in the 'aggregation' key of the `config.parameters`
    dictionary to the grouped DataFrame.

    ### Required Input Sources:
    - input: DataFrame to aggregate

    ### Required Parameters:
    - dataframe_groupby_column_names_list: List of columns to group by.
    - dataframe_aggregation_functions_dict: Dictionary of columns to aggregate and the aggregation function.
        The format is {column_name: aggregation_function}.
        Valid aggregation functions are: 'sum', 'mean', 'median', 'min', 'max', 'count', 'nunique', 'concat'.
        - sum: Calculates the sum of the values in the column.
        - mean: Calculates the mean of the values in the column.
        - median: Calculates the median of the values in the column.
        - min: Calculates the minimum value in the column.
        - max: Calculates the maximum value in the column.
        - count: Counts the number of non-null values in the column.
        - nunique: Counts the number of unique values in the column.
        - concat: Concatenates the values in the column using the separator specified in the 'separator' key of the

    ### Optional Parameters:
    - dataframe_separator: String to use as a separator when using the 'concat' aggregation function. Defaults to ' '.

    ### Returns:
        ServiceMessage: A new message containing the aggregated DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Examples:
    ### Example 1:
    #### Input Data:
    ##### select-contact-info.output.csv
    |email|firstname|lastname|jobtitle|
    |---|---|---|---|
    |aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|
    #### Node Configuration:
    ```json
          [
            {
              "name": "count-unique-contacts",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"input\": \"select-contact-info.output.csv\"},\n\"parameters\": {\n\"dataframe_groupby_column_names_list\": [], \"dataframe_aggregation_functions_dict\": {\"email\": \"nunique\"}\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_aggregate_dataframe"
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

    #### Results:
    ##### output
    |email|
    |---|
    |1|

    ### Example 2:
    #### Input Data:
    ##### select-contact-info.output.csv
    |zipcode|city|state|income|customer_id|
    |---|---|---|---|---|
    |10001|New York|NY|50000|1|
    |10002|New York|NY|60000|2|
    |10003|New York|NY|70000|3|
    |20001|Washington|DC|80000|4|

    #### Node Configuration:
    ```json
          [
            {
              "name": "aggregate-income-by-city",
              "templateRef": {
                "name": "eai-tools",
                "template": "eai-tools"
              },
              "arguments": {
                "parameters": [
                  {
                    "name": "config",
                    "value": "{\n\"input_sources\": {\"input\": \"select-contact-info.output.csv\"},\n\"parameters\": {\n\"dataframe_groupby_column_names_list\": [\"city\"], \"dataframe_aggregation_functions_dict\": {\"income\": [\"sum\", \"min\", \"max\"]}\n}\n}\n"
                  },
                  {
                    "name": "metadata",
                    "value": "{{workflow.parameters.metadata}}"
                  },
                  {
                    "name": "node_type",
                    "value": "transform_aggregate_dataframe"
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
    #### Results:
    ##### output
    |city|income_sum|income_min|income_max|
    |---|---|---|---|
    |New York|180000|50000|70000|
    |Washington|80000|80000|80000|
"""