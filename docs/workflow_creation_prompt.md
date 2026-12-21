# Instructions
You are a Senior Data Scientist with a background in Argo Workflow development.
1. Examine the example.
2. Review the list of available tools.
3. Using the same style, develop workflow dag that fills the user request.
4. Only return the portion of the dag after: "# Start your workflow with the following command:"

# Available Tools
# Common Core Tools Documentation
# inspect_columns_info

    Provide data type and descriptive statistics for each column in a DataFrame.

    ## Function Description
    This function analyzes each DataFrame within the input ServiceMessage. It generates a DataFrame containing
    information about each column, including its data type, unique values, null counts, top value, frequency,
    and count.  Additionally, if the 'extended_info' parameter in the 'config.parameters' dictionary is set to True,
    it will calculate and include extended statistics such as mean, standard deviation, minimum, maximum, median,
    quartiles, skewness, kurtosis, and interquartile range (IQR) for numeric columns.

    ### Required Input Sources:
    - Any DataFrame contained in the ServiceMessage's `data` dictionary.

    ### Required Parameters:
    - extended_info: Boolean flag (default: False). If True, calculate extended statistics for numeric columns.

    ### Returns:
        ServiceMessage: A new message containing DataFrames, each representing the column information of the
        corresponding input DataFrame.
        The output DataFrames will have columns for 'name', 'dtype', 'unique', 'null', 'top', 'freq', 'count'.
        If 'extended_info' is True, additional columns will be included for 'mean', 'std', 'min', 'max',
        'median', 'q1', 'q2', 'q3', 'skew', 'kurtosis', and 'iqr'.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### input-data.output.csv
    email|firstname|lastname|jobtitle|age
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|32
    ```
    ### Node Configuration:
    ```yaml
      - name: column-info
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "input-data.output.csv"},
                  "parameters": {
                      "extended_info": true
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "inspect_columns_info"
    ```
    ### Results:
    ```yaml
    #### output
    name|dtype|unique|null|top|freq|count|mean|std|min|max|median|q1|q2|q3|skew|kurtosis|iqr
    email|object|1|0|aiden.kelly@org047.example.com|1|1|None|None|None|None|None|None|None|None|None|None|None
    firstname|object|1|0|Aiden|1|1|None|None|None|None|None|None|None|None|None|None|None
    lastname|object|1|0|Kelly|1|1|None|None|None|None|None|None|None|None|None|None|None
    jobtitle|object|1|0|Software Engineer|1|1|None|None|None|None|None|None|None|None|None|None|None
    age|int64|1|0|32|1|1|32.0|0.0|32.0|32.0|32.0|32.0|32.0|32.0|0.0|0.0|0.0
    ```
    

# retrieve_uris

    Fetch data from a specified URI and returns it as a ServiceMessage.

    ## Function Description
    This function retrieves data from the URI provided in the 'uri' key of the `config.parameters` dictionary.
    The retrieved data is then packaged into a new ServiceMessage.

    ### Required Parameters:
    - uri: The URI to fetch data from.

    ### Returns:
        ServiceMessage: A new message containing the fetched data in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: fetch-data
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "parameters": {
                      "uri": "https://www.example.com/data.csv"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "retrieve_uris"
    ```

    ### Results:
    ```yaml
    #### output
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    

# calculate_llm_predictions

    Generate predictions for a DataFrame using the Google Gemini model.

    ## Function Description
    This function uses the Google Gemini model to generate predictions based on prompts in a DataFrame.
    It takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources` dictionary.
    The prompts are extracted from the column specified in the 'prompt_column' key of the `config.parameters`
    dictionary.
    The model name is specified in the 'model_name' key of the `config.parameters` dictionary.
    The API key can be provided in the 'api_key' key of the `config.parameters` dictionary, or it can be retrieved from
    the secret fetcher using the 'api_key' key as the secret name.
    Predictions are stored in a new column named 'response' by default. You can customize the column name using the
    'output_column' key in the `config.parameters` dictionary.

    ### Required Input Sources:
    - input: DataFrame containing prompts to generate predictions for.

    ### Required Parameters:
    - model_name: The name of the Google Gemini model to use. Currently supports "gemini-1.5-flash".
    - prompt_column: The name of the column in the input DataFrame containing the prompts.

    ### Optional Parameters:
    - output_column: The name of the column to store the generated predictions. Defaults to 'response'.
    - api_key: The API key for the Google Gemini API. Can be provided directly or retrieved from the secret fetcher.
    - user_id: The user ID for the Google Gemini API.
    - organization_id: The organization ID for the Google Gemini API.

    ### Returns:
        ServiceMessage: A new message containing the DataFrame with the generated predictions in the 'output' key of
        the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    prompt|other_column
    What is the meaning of life?|some_value
    ```
    ### Node Configuration:
    ```yaml
      - name: generate-predictions
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "model_name": "gemini-1.5-flash",
                      "prompt_column": "prompt"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "calculate_llm_predictions"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    prompt|other_column|response
    What is the meaning of life?|some_value|The meaning of life is a question that has been pondered by philosophers...
    ```
    

# transform_pass_through
Pass the data through to the output.

# join_zip_dataframes

    Combine multiple DataFrames into a single DataFrame.

    ## Function Description
    This function iterates through each input source specified in the `config.input_sources` dictionary.
    For each source, it retrieves the corresponding DataFrame from the `msg.data` dictionary.
    The column names of each DataFrame are relabeled to include the source name to avoid conflicts.
    Finally, all DataFrames are concatenated horizontally to form a single DataFrame.

    ### Required Input Sources:
    - Any number of input sources, each containing a DataFrame in the `msg.data` dictionary.
        The key for each DataFrame should be specified in the `config.input_sources` dictionary.

    ### Returns:
        ServiceMessage: A new message containing the combined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### customers.output.csv
    customer_id|customer_name
    1|John Doe
    2|Jane Smith

    #### orders.output.csv
    order_id|customer_id|product
    1|1|Laptop
    2|2|Phone
    ```
    ### Node Configuration:
    ```yaml
      - name: zip-dataframes
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                "input_sources": {"customers": "customers.output.csv", "orders": "orders.output.csv"}
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "join_zip_dataframes"
          - name: dependencies
            value: '["customers", "orders"]'
        dependencies: [customers, orders]
    ```
    ### Results:
    ```markdown
    #### output
    customer.customer_id|customer.customer_name|orders.order_id|orders.customer_id|orders.product
    1|John Doe|1|1|Laptop
    2|Jane Smith|2|2|Phone
    ```
    

# transform_apply_formula

    Apply a formula to a specified column in a DataFrame.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then applies the formula defined in the 'formula' key of the `config.parameters` dictionary to the column
    specified in the 'column_name' key.
    The formula can utilize predefined functions and variables from the following Python libraries:
    - random
    - math
    - datetime
    - uuid
    - re
    - json
    - pystache

    ### Required Input Sources:
    - input: DataFrame to apply the formula to

    ### Required Parameters:
    - column_name: Name of the column to apply the formula to.
    - formula: Formula to apply to the specified column.
        The formula should be a valid Python expression that can be evaluated using the `eval` function. Additionally,
        any static values must be inclosed in escaped double quotes, eg. `"static_value"`.

    ### Returns:
        ServiceMessage: A new message containing the modified DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle|age
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|30
    ```
    ### Node Configuration:
    ```yaml
      - name: apply-age-formula
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "column_name": "age",
                      "formula": "math.ceil(age / 10) * 10"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_apply_formula"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    email|firstname|lastname|jobtitle|age
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|30
    ```
    

# transform_select_columns

    Select specified columns from a DataFrame.

    ## Function Description
    This function extracts a subset of columns from the DataFrame found in the 'input' key of the
    `config.input_sources` dictionary.
    The columns to select are specified in the 'column_names' key of the `config.parameters` dictionary.
    Any column name in the 'column_names' list that is not present in the input DataFrame will be ignored.

    ### Required Input Sources:
    - input: DataFrame to select columns from.

    ### Required Parameters:
    - column_names: List of column names to select.

    ### Returns:
        ServiceMessage: A new message containing the DataFrame with the selected columns in the 'output' key of the
        `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: select-email-and-firstname
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "column_names": ["email", "firstname"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_select_columns"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```markdown
    #### output
    email|firstname
    aiden.kelly@org047.example.com|Aiden
    ```
    

# transform_render_table

    Render a DataFrame as an HTML or markdown table.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then renders the DataFrame as an HTML or markdown table based on the specified output format.
    The function can optionally take a list of column names to display, and a flag indicating whether to include the
    index in the output.

    ### Required Input Sources:
    - input: DataFrame to render as a table.

    ### Optional Parameters:
    - output_format: The format to render the table in. Valid values are "html" and "markdown". Default is "html".
    - column_names: List of column names to display in the table. If not specified, all columns will be displayed.
    - index_flag: Boolean flag indicating whether to include the index in the table. Default is False.

    ### Returns:
        ServiceMessage: A new message containing the rendered table in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: render-table
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "output_format": "html",
                      "column_names": ["firstname", "lastname"],
                      "index_flag": true
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_render_table"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```html
    #### output
    <table>
        <thead>
            <tr>
                <th></th>
                <th>firstname</th>
                <th>lastname</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <th>0</th>
                <td>Aiden</td>
                <td>Kelly</td>
            </tr>
        </tbody>
    </table>
    ```
    

# transform_render_chart

    Render a chart from a dataframe to HTML.

    ## Function Description
    This function renders a chart from a DataFrame in the input source specified in the 'input' key of the
    `config.input_sources` dictionary.
    It supports line, bar, and scatter charts.

    ### Required Input Sources:
    - input: DataFrame to render as a chart

    ### Required Parameters:
    - output_format: String specifying the type of chart to render.
        - line: renders a line chart.
        - bar: renders a bar chart.
        - scatter: renders a scatter chart.
    - x_column_name: String specifying the column name to use for the x-axis.

    ### Optional Parameters:
    - y_column_name: String specifying the column name to use for the y-axis.
        Only required for bar and scatter charts.

    ### Returns:
        ServiceMessage: A new message containing the chart as a base64 encoded HTML image in the 'output' key of the
        `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: render-chart
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "output_format": "line",
                      "x_column_name": "email"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_render_chart"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    <img src="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgA..."/>
    ```
    

# transform_rename_columns

    Rename columns in a DataFrame.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then renames the columns of the DataFrame based on the list of column names provided in the 'column_names' key
    of the `config.parameters` dictionary.

    ### Required Input Sources:
    - input: DataFrame to rename columns.

    ### Required Parameters:
    - column_names: List of new column names. The length of the list must match the number of columns in the input
      DataFrame.

    ### Returns:
        ServiceMessage: A new message containing the DataFrame with renamed columns in the 'output' key of the `data`
        dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: rename-columns
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "column_names": ["Email", "First Name", "Last Name", "Job Title"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_rename_columns"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```markdown
    #### output
    Email|First Name|Last Name|Job Title
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    

# transform_filter_dataframe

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
    - formula: Formula to apply to each row. The formula should be a valid Python expression that can be evaluated
        using the `eval` function.
        The formula can reference columns in the DataFrame by their name, and it can use standard Python operators and
        functions.
        The following Python libraries are supported:
            - `random`: for random number generation
            - `math`: for mathematical functions
            - `datetime`: for date and time operations
            - `uuid`: for generating unique identifiers
            - `re`: for regular expressions
            - `json`: for JSON encoding and decoding

    ### Returns:
        ServiceMessage: A new message containing the filtered DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle|salary
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer|100000
    john.smith@org047.example.com|John|Smith|Data Scientist|120000
    jane.doe@org047.example.com|Jane|Doe|Project Manager|150000
    ```
    ### Node Configuration:
    ```yaml
      - name: filter-high-salaries
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "formula": "salary > 120000"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_filter_dataframe"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    email|firstname|lastname|jobtitle|salary
    jane.doe@org047.example.com|Jane|Doe|Project Manager|150000
    ```
    

# concatenate_rows

    Concatenates rows in a column of a dataframe into a single string.

    ## Function Description
    This function takes a DataFrame from the input source specified in the 'input' key of the `config.input_sources`
    dictionary.
    It then concatenates all the values in the column specified in the 'column_name' key of the `config.parameters`
    dictionary.
    The values are joined together with the separator specified in the 'separator' key of the `config.parameters`
    dictionary.

    ### Required Input Sources:
    - input: DataFrame containing the column to concatenate.

    ### Required Parameters:
    - column_name: Name of the column to concatenate.
    - separator: String to use as a separator between the values.

    ### Returns:
        ServiceMessage: A new message containing a DataFrame with a single row containing the concatenated string.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    john.doe@org047.example.com|John|Doe|Software Developer
    ```
    ### Node Configuration:
    ```yaml
      - name: concatenate-names
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "column_name": "firstname", "separator": ", "
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "concatenate_rows"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    firstname
    Aiden, John
    ```
    

# join_union_dataframes

    Concatenates multiple DataFrames into a single DataFrame.

    ## Function Description
    This function takes one or more DataFrames from the input sources specified in the `config.input_sources`
    dictionary.
    It then concatenates these DataFrames vertically, appending the rows of each subsequent DataFrame to the end of the
    previous one.

    ### Required Input Sources:
    - Any number of input sources containing DataFrames to be concatenated.

    ### Returns:
        ServiceMessage: A new message containing the concatenated DataFrame in the 'output' key of the `data`
        dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### input1.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    emily.williams@org047.example.com|Emily|Williams|Data Scientist
    ```
    ```markdown
    #### input2.output.csv
    email|firstname|lastname|jobtitle
    john.brown@org047.example.com|John|Brown|Project Manager
    ```
    ### Node Configuration:
    ```yaml
      - name: union-contacts
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input1": "input1.output.csv", "input2": "input2.output.csv"}
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "join_union_dataframes"
          - name: dependencies
            value: '["input1", "input2"]'
        dependencies: [input1, input2]
    ```

    ### Results:
    ```yaml
    #### output
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    emily.williams@org047.example.com|Emily|Williams|Data Scientist
    john.brown@org047.example.com|John|Brown|Project Manager
    ```
    

# join_outer_dataframes

    Perform a full outer join on two DataFrames.

    ## Function Description
    This function takes two DataFrames from the input sources specified in the 'left' and 'right' keys of the
    `config.input_sources` dictionary.
    It then joins the DataFrames using a full outer join based on the columns specified in the 'left_on' and 'right_on'
    keys of the `config.parameters` dictionary.
    Optionally, suffixes can be specified in the 'suffixes' key of the `config.parameters` dictionary to differentiate
    columns from the left and right DataFrames.

    ### Required Input Sources:
    - left: DataFrame to join on the left side.
    - right: DataFrame to join on the right side.

    ### Required Parameters:
    - left_on: Column name from the 'left' DataFrame to join on.
    - right_on: Column name from the 'right' DataFrame to join on.

    ### Optional Parameters:
    - suffixes: List of suffixes to append to column names from the left and right DataFrames respectively.
        Defaults to ["_left", "_right"].

    ### Returns:
        ServiceMessage: A new message containing the joined DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### left
    id|name|age
    1|Alice|25
    2|Bob|30
    #### right
    id|city
    1|New York
    3|London
    ```
    ### Node Configuration:
    ```yaml
      - name: full_outer_join
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"left": "left", "right": "right"},
                  "parameters": {
                      "left_on": "id", "right_on": "id", "suffixes": ["_left", "_right"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "join_outer_dataframes"
          - name: dependencies
            value: '["left", "right"]'
        dependencies: [left, right]
    ```
    ### Results:
    ```yaml
    #### output
    id_left|name|age|id_right|city
    1|Alice|25|1|New York
    2|Bob|30|NaN|NaN
    NaN|NaN|NaN|3|London
    ```
    

# transform_aggregate_dataframe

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
    - groupby: List of columns to group by.
    - aggregation: Dictionary of columns to aggregate and the aggregation function.
        The format is {column_name: aggregation_function}.
        Valid aggregation functions are: 'sum', 'mean', 'median', 'min', 'max', 'count', 'nunique'.
        - sum: Calculates the sum of the values in the column.
        - mean: Calculates the mean of the values in the column.
        - median: Calculates the median of the values in the column.
        - min: Calculates the minimum value in the column.
        - max: Calculates the maximum value in the column.
        - count: Counts the number of non-null values in the column.
        - nunique: Counts the number of unique values in the column.

    ### Returns:
        ServiceMessage: A new message containing the aggregated DataFrame in the 'output' key of the `data` dictionary.

    ## Node Usage Example:
    ### Input Data:
    ```markdown
    #### select-contact-info.output.csv
    email|firstname|lastname|jobtitle
    aiden.kelly@org047.example.com|Aiden|Kelly|Software Engineer
    ```
    ### Node Configuration:
    ```yaml
      - name: count-unique-contacts
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {"input": "select-contact-info.output.csv"},
                  "parameters": {
                      "groupby": [], "aggregation": {"email": "count"}
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_aggregate_dataframe"
          - name: dependencies
            value: '["select-contact-info"]'
        dependencies: [select-contact-info]
    ```

    ### Results:
    ```yaml
    #### output
    email
    1
    ```

# Use the following information to start your workflow
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: eai-tools-example-
spec:
  arguments:
    parameters:
    - name: base-image
      value: "example.com/common_core:latest"
    - name: base-url
      value: "https://example.com/sample-data/"
    - name: config
      value: {}
    - name: metadata
      value: |
        {
          "name": "{{workflow.name}}",
          "uuid": "{{workflow.uid}}"
        }
    - name: gemini_key
      value: YOUR_GEMINI_API_KEY

  imagePullSecrets:
    - name: ghcr-secret

  volumeClaimTemplates:
  - metadata:
      name: workdir
    spec:
      accessModes: [ "ReadWriteMany" ]
      resources:
        requests:
          storage: 1Gi

  entrypoint: main
  templates:
  - name: eai-tools
    inputs:
      parameters:
      - name: config
      - name: node_type
        value: "transform_pass_through"
      - name: metadata
        value: '{{workflow.parameters.metadata}}'
      - name: dependencies
        value: '[]'
      - name: export_format
        value: "csv"

    script:
      image: "{{workflow.parameters.base-image}}"
      command: [sh, -c]
      args:
        - |
          export TASK_NAME={{tasks.name}}
          export DATA_PATH=/mnt/vol/$TASK_NAME
          mkdir -p $DATA_PATH
          mkdir -p $DATA_PATH/output
          echo '{{inputs.parameters.dependencies}}' > $DATA_PATH/dependencies.json
          echo '{{inputs.parameters.config}}' > $DATA_PATH/config.json
          echo '{{inputs.parameters.metadata}}' > $DATA_PATH/metadata.json
          export GEMINI_KEY={{workflow.parameters.gemini_key}}
          export NODE_TYPE={{inputs.parameters.node_type}}
          export EXPORT_FORMAT={{inputs.parameters.export_format}}
          /app/entrypoint.sh
      volumeMounts:
      - name: workdir
        mountPath: /mnt/vol
  

  - name: eai-view
    container:
      image: "{{workflow.parameters.base-image}}"
      command: [sh, -c]
      args:
        - |
          echo "Workflow: {{workflow.name}}"
          echo "UUID: {{workflow.uid}}"
          echo "Artifacts:"
          ls -l /mnt/vol
      volumeMounts:
      - name: workdir
        mountPath: /mnt/vol
    outputs:
      artifacts:
      - name: volume-path
        path: /mnt/vol
        archive:
          none: {}

  - name: example-workflow
    dag:
      tasks:
      - name: get-all-contacts
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters":{"uri": "{{workflow.parameters.base-url}}/contacts.csv"}}'
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "retrieve_uris"

      - name: calculate-email-domain
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {
                      "input": "get-all-contacts.output.csv"
                  },
                  "parameters": {
                      "column_name": "email_domain",
                      "formula": "email.split(\"@\")[1]"
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_apply_formula"
          - name: dependencies
            value: '["get-all-contacts"]'
        dependencies: [get-all-contacts]

      - name: get-all-companies
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: '{"parameters":{"uri": "{{workflow.parameters.base-url}}/companies.csv"}}'
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "retrieve_uris"

      - name: select-company-info
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {
                      "input": "get-all-companies.output.csv"
                  },
                  "parameters": {
                      "column_names": ["domain", "name"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_select_columns"
          - name: dependencies
            value: '["get-all-companies"]'
        dependencies: [get-all-companies]

      - name: select-contacts-info
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {
                      "input": "calculate-email-domain.output.csv"
                  },
                  "parameters": {
                      "column_names": ["email", "email_domain"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "transform_select_columns"
          - name: dependencies
            value: '["calculate-email-domain"]'
        dependencies: [calculate-email-domain]      

      - name: check-company-vs-contacts
      # using full outer join, join companies and contacts on company domain and email address domain
        template: eai-tools
        arguments:
          parameters:
          - name: config
            value: |
              {
                  "input_sources": {
                      "left": "select-company-info.output.csv",
                      "right": "select-contacts-info.output.csv"
                  },
                  "parameters": {
                      "left_on": "domain",
                      "right_on": "email_domain",
                      "suffixes": ["_company", "_contact"]
                  }
              }
          - name: metadata
            value: '{{workflow.parameters.metadata}}'
          - name: node_type
            value: "join_outer_dataframes"
          - name: dependencies
            value: '["select-company-info", "select-contacts-info"]'
        dependencies: [select-company-info, select-contacts-info]

      - name: display-company-inconsistencies
        template: eai-view
        dependencies: [check-company-vs-contacts]

# Start your workflow with the following command:
  - name: main
    dag:
      tasks: