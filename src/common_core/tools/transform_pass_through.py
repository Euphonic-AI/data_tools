"""This module contains the transform_pass_through function.

The pass-through transform returns the input ServiceMessage unchanged, making it
useful for workflow testing, debugging, and as a placeholder node in workflows.

TEMPLATE TOOL: This module serves as a reference implementation for creating new
tools in the common_core library. It demonstrates the minimal required structure
and patterns. See the "Template Guide for Creating New Tools" section in the
function docstring for detailed guidance.
"""

# TEMPLATE PATTERN: Import Organization
# Always organize imports in three groups: Standard → Third Party → Local
# This follows PEP 8 and makes dependencies clear at a glance

# Standard Libraries
from logging import Logger

# Third Party Libraries
# (None needed for this minimal tool, but import pandas, etc. here if needed)

# Local Libraries
from common_core.data_classes.base_classes import (
    ServiceMessage,  # Container for workflow data and metadata
    ServiceConfig,  # Tool configuration (input sources, parameters, execution config)
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger


# TEMPLATE PATTERN: The @define_tool Decorator
# This decorator provides automatic validation, metadata handling, and registration.
# Parameters (all optional):
#   - required_input_sources: List of input source names that must be in config.input_sources
#   - optional_input_sources: List of optional input sources (for documentation)
#   - required_parameters: List of parameters that must be in config.parameters
#   - optional_parameters: List of optional parameters (for documentation)
#   - required_execution_config: List of execution config keys that must be present
#   - optional_execution_config: List of optional execution config keys (for documentation)
#   - register: Boolean to control automatic registration (default: True)
#   - name: Custom name for registration (default: function name)
@define_tool(
    category="transform",
    display_name="Pass Through",
)
def transform_pass_through(
    # TEMPLATE PATTERN: Function Signature (REQUIRED - DO NOT MODIFY ORDER)
    # All tools must have exactly this signature with these type hints:
    msg: ServiceMessage,  # First parameter: input data and metadata
    config: ServiceConfig = ServiceConfig(),  # Second parameter: configuration with default
    logger: Logger = get_logger(
        "transform_pass_through"
    ),  # Third parameter: logger with default
) -> ServiceMessage:  # REQUIRED: Must return ServiceMessage
    r"""
    Pass the ServiceMessage through unchanged.

    ## Function Description
    This function returns the input ServiceMessage without any modifications. It is
    primarily useful for:
    - Testing workflows and data flow
    - Debugging workflow execution
    - Placeholder nodes during development
    - Preserving all data and metadata unchanged

    ### Required Input Sources:
    None - accepts any inputs

    ### Required Parameters:
    None

    ### Optional Parameters:
    None

    ### Returns:
    The exact same ServiceMessage object that was passed in, with all data and
    metadata preserved.

    ## Node Usage Example:
    ```yaml
    - node:
        name: pass_through_example
        tool: transform_pass_through
        inputs:
          - my_data_source
        parameters: {}
    ```

    ## Python Usage Example:
    ```python
    from common_core.data_classes.base_classes import ServiceMessage, ServiceData
    from common_core.tools.transform_pass_through import transform_pass_through
    import pandas as pd

    # Create input message with data
    msg = ServiceMessage(
        data={
            "my_data": ServiceData(
                uri="./data/sample",
                dataframe=pd.DataFrame({"col1": [1, 2, 3]})
            )
        },
        metadata={"global": {"user_id": "test_user"}}
    )

    # Pass through unchanged
    result = transform_pass_through(msg)

    # result is identical to msg
    assert result is msg  # Same object reference
    assert result.data == msg.data
    assert result.metadata == msg.metadata
    ```
    """
    # ==========================================================================
    # TEMPLATE GUIDE FOR CREATING NEW TOOLS
    # ==========================================================================
    # This tool serves as a reference template for creating new tools in the
    # common_core library. It demonstrates the minimal required structure while
    # explaining key patterns through inline comments.
    #
    # QUICK START CHECKLIST
    # ---------------------
    # When creating a new tool, replicate these patterns:
    #
    # 1. File Structure:
    #    - Location: src/common_core/tools/<category>_<name>.py
    #    - Naming: Use descriptive names (transform_*, calculate_*, join_*)
    #    - Module docstring explaining purpose
    #
    # 2. Import Organization (see inline comments above):
    #    - Standard Libraries (logging, typing, etc.)
    #    - Third Party Libraries (pandas, numpy, etc.)
    #    - Local Libraries (common_core.data_classes, etc.)
    #
    # 3. Apply @define_tool Decorator:
    #    - Specify required_input_sources for inputs that must exist
    #    - Specify required_parameters for parameters that must be provided
    #    - Optional lists are for documentation only
    #    - Decorator auto-registers the tool (unless register=False)
    #
    # 4. Function Signature (CRITICAL - exact order required):
    #    - First param: msg: ServiceMessage - input data and metadata
    #    - Second param: config: ServiceConfig = ServiceConfig() - configuration
    #    - Third param: logger: Logger = get_logger("tool_name") - logger
    #    - Return type: -> ServiceMessage - always return ServiceMessage
    #
    # 5. Comprehensive Docstring:
    #    - Function description and use cases
    #    - Required/Optional Input Sources, Parameters, Execution Config sections
    #    - Returns section describing output format
    #    - Node Usage Example (YAML workflow snippet)
    #    - Python Usage Example (programmatic usage)
    #
    # 6. Implementation:
    #    - Extract inputs: df = msg.data[config.input_sources["input"]].dataframe
    #    - Get parameters: param = config.parameters["param_name"]
    #    - Process data (extract complex logic into helper functions)
    #    - Return: ServiceMessage(metadata=msg.metadata, data={"output": ServiceData(...)})
    #
    # 7. Testing (see test_transform_pass_through.py for patterns):
    #    - Create: tests/common_core/tools/test_<your_tool>.py
    #    - Test basic functionality, edge cases, errors, metadata preservation
    #    - Use fixtures from ./tests/data/ for test data
    #
    # 8. Registration:
    #    - Add import to src/common_core/tools/__init__.py: from . import your_module
    #    - The decorator handles auto-registration in the tool registry
    #
    # 9. Quality Checks:
    #    - Run: make lint-fix to auto-fix formatting
    #    - Run: make lint to check for remaining issues
    #    - Run: make test or pdm run pytest to verify tests pass
    #
    # 10. Version:
    #     - Update the version in pyproject.toml if you publish a release
    #
    # WHAT THE @define_tool DECORATOR DOES AUTOMATICALLY
    # ---------------------------------------------------
    # Understanding decorator behavior is crucial for effective tool development:
    #
    # 1. Configuration Validation:
    #    - Checks that all required_input_sources exist in config.input_sources
    #    - Checks that all required_parameters exist in config.parameters
    #    - Checks that all required_execution_config exist in config.execution_config
    #    - Raises clear errors if requirements are missing
    #
    # 2. Adaptive Input Mapping:
    #    - If config.input_sources is empty and tool has required inputs:
    #      * Single input source: automatically maps to first data source in msg.data
    #      * Multiple input sources: maps sequentially to data sources
    #    - This enables simpler workflow YAML for common cases
    #
    # 3. Metadata Substitution:
    #    - Replaces {{metadata.global.path}} patterns in parameters with actual values
    #    - Example: {"output_path": "{{metadata.global.base_path}}/output.csv"}
    #    - Enables dynamic configuration based on workflow metadata
    #
    # 4. Metadata Preservation:
    #    - Automatically preserves metadata.global from input to output
    #    - Adds metadata.execution with timing information:
    #      * config_check_time: Time spent validating configuration (seconds)
    #      * execution_time: Time spent executing tool logic (seconds)
    #
    # 5. Auto-Registration:
    #    - Registers tool in global registry when module is imported
    #    - Makes tool discoverable via get_all_tools() and get_tool(name)
    #    - Used by workflow execution engine to resolve tool names
    #
    # COMMON PATTERNS AND PITFALLS
    # -----------------------------
    #
    # Pattern: Extracting Complex Logic into Helper Functions
    # --------------------------------------------------------
    # def _validate_columns(df: pd.DataFrame, columns: list, logger: Logger) -> None:
    #     '''Private helper for validation logic.'''
    #     missing = set(columns) - set(df.columns)
    #     if missing:
    #         logger.error(f"Missing columns: {missing}")
    #         raise ValueError(f"DataFrame is missing columns: {missing}")
    #
    # @define_tool(required_input_sources=["input"], required_parameters=["columns"])
    # def my_tool(msg, config, logger):
    #     df = msg.data[config.input_sources["input"]].dataframe
    #     columns = config.parameters["columns"]
    #     _validate_columns(df, columns, logger)  # Use helper
    #     # ... rest of logic
    #
    # Pattern: Proper Error Handling
    # -------------------------------
    # GOOD: Log before raising, specific error type, clear message
    # if column not in df.columns:
    #     logger.error(f"Column '{column}' not found in DataFrame")
    #     raise ValueError(f"Column '{column}' does not exist")
    #
    # BAD: Silent failure, generic error, no logging
    # if column not in df.columns:
    #     raise Exception("Error")
    #
    # Pitfall: Forgetting to Return ServiceMessage
    # ---------------------------------------------
    # WRONG: Returns DataFrame directly
    # return result_df
    #
    # CORRECT: Wraps in ServiceMessage with ServiceData
    # return ServiceMessage(
    #     metadata=msg.metadata,
    #     data={"output": ServiceData(uri="about:blank", dataframe=result_df)}
    # )
    #
    # Pitfall: Modifying Input Data
    # ------------------------------
    # WRONG: Mutates input (side effects)
    # df = msg.data["input"].dataframe
    # df["new_col"] = 1  # Modifies original!
    #
    # CORRECT: Copy before modifying
    # df = msg.data["input"].dataframe.copy()
    # df["new_col"] = 1  # Safe
    #
    # Pitfall: Hardcoding Input/Output Keys
    # --------------------------------------
    # LESS FLEXIBLE: Hardcoded key
    # df = msg.data["input"].dataframe
    #
    # BETTER: Use config (enables custom input mapping)
    # df = msg.data[config.input_sources.get("input", "input")].dataframe
    #
    # BEST: Specify in decorator, let it validate
    # @define_tool(required_input_sources=["input"])
    # def my_tool(msg, config, logger):
    #     df = msg.data[config.input_sources["input"]].dataframe  # Validated!
    #
    # TESTING PATTERNS
    # ----------------
    # See tests/common_core/tools/test_transform_pass_through.py for comprehensive
    # testing patterns. Key categories to test:
    #
    # - Basic Functionality: Happy path with typical inputs
    # - Object Identity: Verify return behavior (same object vs copy)
    # - Empty/Null Cases: Empty DataFrames, null values, empty messages
    # - Multiple Inputs: Tools that accept multiple data sources
    # - Metadata Preservation: Verify metadata.global and metadata.execution
    # - Custom Config: Test with non-default configurations
    # - Error Conditions: Use pytest.raises() to test validation errors
    # - Edge Cases: Large DataFrames, special characters, type coercion
    #
    # REFERENCE FILES
    # ---------------
    # - Implementation: src/common_core/tools/transform_pass_through.py (this file)
    # - Tests: tests/common_core/tools/test_transform_pass_through.py
    # - Decorator Source: src/common_core/tools/tool_decorator.py
    # - Development Guide: CLAUDE.md (see "Tool System" section)
    # - Docstring Template: docs/docstring_creation_prompt.md
    #
    # Other Good Examples:
    # - transform_rename_columns.py - Shows helper functions, validation patterns
    # - transform_explode_dataframe.py - Shows complex transformations
    # - transform_select_columns.py - Shows column selection patterns
    # - calculate_sql_tools.py - Shows SQL integration patterns
    #
    # ==========================================================================
    # TEMPLATE PATTERN: Implementation
    # This is the simplest possible implementation - just return the input unchanged.
    # Most tools will:
    #   1. Extract input data: df = msg.data[config.input_sources["input"]].dataframe
    #   2. Get parameters: param = config.parameters["param_name"]
    #   3. Validate inputs (raise ValueError if invalid)
    #   4. Process data (use helper functions for complex logic)
    #   5. Return ServiceMessage(metadata=msg.metadata, data={"output": ServiceData(...)})
    #
    # The @define_tool decorator automatically:
    #   - Validates config before this code runs
    #   - Preserves metadata.global from input to output
    #   - Adds metadata.execution with timing information
    #   - Handles metadata substitution in parameters
    return msg
