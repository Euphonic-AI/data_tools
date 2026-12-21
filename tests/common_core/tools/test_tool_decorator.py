"""Tests for the tool_decorator module.

This module contains tests for the @define_tool decorator and its helper functions.
The decorator provides configuration validation, metadata handling, and wrapper creation
for tools in the common_core library.
"""

# standard library
import asyncio
import logging
import pytest
import time

# third-party
import pandas as pd

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.tool_decorator import define_tool
from common_core.utils.logger_utils import get_logger

# =============================================================================
# Core Decorator Behavior Tests (moved from test_tools.py)
# =============================================================================


def test_define_tool():
    """Test basic decorator validation for required input sources and parameters."""

    @define_tool(required_input_sources=["input"], required_parameters=["parameter"])
    def test_func(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_define_tool"),
    ):
        return ServiceMessage()  # Simplified return for this test's focus

    # Test with missing input source
    with pytest.raises(ValueError):
        test_func(ServiceMessage(), ServiceConfig(parameters={"parameter": "test"}))

    # Test with missing parameter
    with pytest.raises(ValueError):
        test_func(ServiceMessage(), ServiceConfig(input_sources={"input": "output"}))

    # Test with both input source and parameter
    input_msg = ServiceMessage()
    config = ServiceConfig(
        input_sources={"input": "output"}, parameters={"parameter": "test"}
    )
    output_msg = test_func(input_msg, config)
    assert output_msg is not None


def test_define_tool_metadata():
    """Test that decorator preserves global metadata and adds execution metadata."""

    @define_tool(required_input_sources=["input"], required_parameters=["parameter"])
    def test_func_metadata(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_define_tool_metadata"),
    ):
        # Simulate some work
        time.sleep(0.01)
        return ServiceMessage()

    input_global_metadata = {"project_id": "test_project", "user_id": "test_user"}
    input_msg = ServiceMessage(
        metadata={"global": input_global_metadata, "other_meta": "value"}
    )
    config = ServiceConfig(
        input_sources={"input": "output"}, parameters={"parameter": "test"}
    )

    output_msg = test_func_metadata(input_msg, config)

    assert output_msg is not None
    assert "global" in output_msg.metadata
    assert output_msg.metadata["global"] == input_global_metadata

    assert "execution" in output_msg.metadata
    execution_meta = output_msg.metadata["execution"]
    assert "config_check_time" in execution_meta
    assert isinstance(execution_meta["config_check_time"], float)
    assert execution_meta["config_check_time"] >= 0

    assert "execution_time" in execution_meta
    assert isinstance(execution_meta["execution_time"], float)
    assert execution_meta["execution_time"] >= 0

    # Ensure 'other_meta' from input is not in the root of output_msg.metadata
    # (unless the wrapped function explicitly copied it there, which test_func_metadata doesn't)
    assert "other_meta" not in output_msg.metadata


def test_define_tool_metadata_mutation():
    """Test that decorator allows functions to mutate global metadata."""

    @define_tool(required_input_sources=["input"])
    def test_func_mutates_metadata(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_metadata_mutation"),
    ):
        # Create a new ServiceMessage with modified global metadata
        output = ServiceMessage()
        output.metadata = msg.metadata.copy()

        # Modify global metadata
        if "global" not in output.metadata:
            output.metadata["global"] = {}
        else:
            output.metadata["global"] = output.metadata["global"].copy()

        output.metadata["global"]["new_key"] = "new_value"
        output.metadata["global"]["modified"] = True

        return output

    # Test with existing global metadata
    input_msg = ServiceMessage(metadata={"global": {"existing_key": "existing_value"}})
    config = ServiceConfig(input_sources={"input": "data"})

    output_msg = test_func_mutates_metadata(input_msg, config)

    # Verify that function's modifications are preserved
    assert output_msg.metadata["global"]["existing_key"] == "existing_value"
    assert output_msg.metadata["global"]["new_key"] == "new_value"
    assert output_msg.metadata["global"]["modified"] is True

    # Test without existing global metadata
    input_msg2 = ServiceMessage(metadata={})
    output_msg2 = test_func_mutates_metadata(input_msg2, config)

    # Verify that new global metadata is created
    assert output_msg2.metadata["global"]["new_key"] == "new_value"
    assert output_msg2.metadata["global"]["modified"] is True


def test_define_tool_metadata_preservation():
    """Test that decorator preserves input metadata when function doesn't modify it."""

    @define_tool(required_input_sources=["input"])
    def test_func_no_mutation(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_metadata_preservation"),
    ):
        # Return a new message without modifying global metadata
        return ServiceMessage(metadata={})

    input_global = {"key1": "value1", "key2": "value2"}
    input_msg = ServiceMessage(metadata={"global": input_global})
    config = ServiceConfig(input_sources={"input": "data"})

    output_msg = test_func_no_mutation(input_msg, config)

    # Verify that input global metadata is preserved when function doesn't modify it
    assert output_msg.metadata["global"] == input_global


def test_adaptive_input_sources():
    """Test single input auto-mapping to 'input' key when config.input_sources is empty."""

    @define_tool(required_input_sources=["input"], required_parameters=["param"])
    def test_func_single_input(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_adaptive_single"),
    ):
        # Access the adapted input
        assert "input" in config.input_sources
        return ServiceMessage()

    # Create message with single data source
    msg = ServiceMessage(
        data={"my_data": ServiceData.from_uri("./tests/data/simple.parquet")}
    )

    # Config with empty input_sources should trigger adaptive mapping
    config = ServiceConfig(input_sources={}, parameters={"param": "value"})

    result = test_func_single_input(msg, config)
    assert result is not None


def test_adaptive_input_sources_multiple_inputs():
    """Test multiple inputs auto-mapping to themselves when config.input_sources is empty."""

    @define_tool()
    def test_func_multi_input(
        msg: ServiceMessage,
        config: ServiceConfig = ServiceConfig(),
        logger: logging.Logger = get_logger(f"{__name__}.test_adaptive_multi"),
    ):
        # Verify auto-mapped inputs
        assert "input1" in config.input_sources
        assert "input2" in config.input_sources
        return ServiceMessage()

    msg = ServiceMessage(
        data={
            "input1": ServiceData.from_uri("./tests/data/simple.parquet"),
            "input2": ServiceData.from_uri("./tests/data/simple-bar.csv"),
        }
    )
    config = ServiceConfig(input_sources={})

    result = test_func_multi_input(msg, config)
    assert result is not None


# =============================================================================
# Signature Validation Tests (new coverage)
# =============================================================================


def test_signature_validation_invalid_first_param():
    """Test that decorator rejects functions with invalid first parameter type."""

    with pytest.raises(
        TypeError, match="first parameter must be annotated ServiceMessage"
    ):

        @define_tool()
        def bad_func(
            msg: str,  # Wrong type
            config: ServiceConfig,
            logger: logging.Logger,
        ):
            pass


def test_signature_validation_invalid_second_param():
    """Test that decorator rejects functions with invalid second parameter type."""

    with pytest.raises(
        TypeError, match="second parameter must be annotated ServiceConfig"
    ):

        @define_tool()
        def bad_func(
            msg: ServiceMessage,
            config: dict,  # Wrong type
            logger: logging.Logger,
        ):
            pass


def test_signature_validation_invalid_third_param():
    """Test that decorator rejects functions with invalid third parameter type."""

    with pytest.raises(
        TypeError, match="third parameter must be annotated logging.Logger"
    ):

        @define_tool()
        def bad_func(
            msg: ServiceMessage,
            config: ServiceConfig,
            logger: str,  # Wrong type
        ):
            pass


# =============================================================================
# Metadata Substitution Tests (new coverage)
# =============================================================================


def test_metadata_substitution_simple_path():
    """Test metadata substitution with simple path."""

    @define_tool(required_parameters=["dynamic_value"])
    def test_func_substitution(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_substitution"),
    ):
        # Verify substitution occurred
        assert config.parameters["dynamic_value"] == "substituted_value"
        return ServiceMessage()

    msg = ServiceMessage(metadata={"global": {"my_key": "substituted_value"}})
    config = ServiceConfig(parameters={"dynamic_value": "{{metadata.global.my_key}}"})

    result = test_func_substitution(msg, config)
    assert result is not None


def test_metadata_substitution_nested_path():
    """Test metadata substitution with nested path."""

    @define_tool(required_parameters=["nested_value"])
    def test_func_nested(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_nested"),
    ):
        assert config.parameters["nested_value"] == "deeply_nested"
        return ServiceMessage()

    msg = ServiceMessage(
        metadata={"global": {"level1": {"level2": {"level3": "deeply_nested"}}}}
    )
    config = ServiceConfig(
        parameters={"nested_value": "{{metadata.global.level1.level2.level3}}"}
    )

    result = test_func_nested(msg, config)
    assert result is not None


def test_metadata_substitution_invalid_path():
    """Test that invalid metadata path substitutes None and logs warning."""

    @define_tool(optional_parameters=["bad_value"])
    def test_func_bad_path(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_bad_path"),
    ):
        return ServiceMessage(metadata={"resolved": config.parameters.get("bad_value")})

    msg = ServiceMessage(metadata={"global": {"existing_key": "value"}})
    config = ServiceConfig(
        parameters={"bad_value": "{{metadata.global.nonexistent_key}}"}
    )

    result = test_func_bad_path(msg, config)
    assert result.metadata["resolved"] is None


def test_metadata_substitution_missing_metadata():
    """Test that substitution fails when ServiceMessage has no metadata."""

    @define_tool(required_parameters=["value"])
    def test_func_no_metadata(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger,
    ):
        return ServiceMessage()

    msg = ServiceMessage()  # No metadata
    config = ServiceConfig(parameters={"value": "{{metadata.global.key}}"})

    with pytest.raises(ValueError, match="requires metadata substitution"):
        test_func_no_metadata(msg, config)


def test_metadata_substitution_non_string_values():
    """Test that non-string parameter values are not processed for substitution."""

    @define_tool(required_parameters=["int_value", "list_value"])
    def test_func_non_string(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_non_string"),
    ):
        # Non-string values should remain unchanged
        assert config.parameters["int_value"] == 42
        assert config.parameters["list_value"] == [1, 2, 3]
        return ServiceMessage()

    msg = ServiceMessage(metadata={"global": {"key": "value"}})
    config = ServiceConfig(parameters={"int_value": 42, "list_value": [1, 2, 3]})

    result = test_func_non_string(msg, config)
    assert result is not None


# =============================================================================
# Async Wrapper Tests (new coverage)
# =============================================================================


@pytest.mark.asyncio
async def test_async_tool_execution():
    """Test that async tools execute correctly."""

    @define_tool(required_parameters=["value"])
    async def test_async_func(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_async"),
    ):
        await asyncio.sleep(0.01)  # Simulate async work
        return ServiceMessage(
            data={
                "result": ServiceData(
                    uri="test://async", dataframe=pd.DataFrame({"col": [1, 2, 3]})
                )
            }
        )

    msg = ServiceMessage()
    config = ServiceConfig(parameters={"value": "test"})

    result = await test_async_func(msg, config)
    assert result is not None
    assert "result" in result.data


@pytest.mark.asyncio
async def test_async_tool_with_metadata():
    """Test that async tools preserve metadata correctly."""

    @define_tool()
    async def test_async_metadata(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_async_metadata"),
    ):
        await asyncio.sleep(0.01)
        return ServiceMessage()

    input_global = {"key": "value"}
    msg = ServiceMessage(metadata={"global": input_global})
    config = ServiceConfig()

    result = await test_async_metadata(msg, config)
    assert result.metadata["global"] == input_global
    assert "execution" in result.metadata


@pytest.mark.asyncio
async def test_async_tool_with_validation_errors():
    """Test that async tools raise validation errors correctly."""

    @define_tool(required_parameters=["required_param"])
    async def test_async_error(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_async_error"),
    ):
        return ServiceMessage()

    msg = ServiceMessage()
    config = ServiceConfig(parameters={})  # Missing required_param

    with pytest.raises(ValueError, match="Missing required parameter"):
        await test_async_error(msg, config)


# =============================================================================
# Registration Tests (new coverage)
# =============================================================================


def test_auto_registration_enabled():
    """Test that tools are auto-registered by default."""
    from common_core.utils.tool_registry import get_tool, unregister_tool

    @define_tool(register=True, name="test_registered_tool")
    def test_registered(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger,
    ):
        return ServiceMessage()

    # Tool should be registered
    tool = get_tool("test_registered_tool")
    assert tool is not None

    # Cleanup
    unregister_tool("test_registered_tool")


def test_auto_registration_disabled():
    """Test that registration can be disabled."""
    from common_core.utils.tool_registry import get_tool

    @define_tool(register=False, name="test_unregistered_tool")
    def test_unregistered(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_unregistered"),
    ):
        return ServiceMessage()

    # Tool should NOT be registered
    with pytest.raises(KeyError):
        get_tool("test_unregistered_tool")


def test_auto_registration_custom_name():
    """Test that custom tool names are used for registration."""
    from common_core.utils.tool_registry import get_tool, unregister_tool

    @define_tool(register=True, name="my_custom_tool_name")
    def some_function_name(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.some_function_name"),
    ):
        return ServiceMessage()

    # Tool should be registered with custom name, not function name
    tool = get_tool("my_custom_tool_name")
    assert tool is not None

    # Function name should not be registered
    with pytest.raises(KeyError):
        get_tool("some_function_name")

    # Cleanup
    unregister_tool("my_custom_tool_name")


# =============================================================================
# Edge Cases and Additional Coverage (new coverage)
# =============================================================================


def test_empty_service_message():
    """Test decorator handles empty ServiceMessage correctly."""

    @define_tool()
    def test_empty_msg(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_empty_msg"),
    ):
        return ServiceMessage()

    msg = ServiceMessage()  # Empty message
    config = ServiceConfig()

    result = test_empty_msg(msg, config)
    assert result is not None


def test_none_config():
    """Test that None config raises error when required fields are specified."""

    @define_tool(required_parameters=["param"])
    def test_none_cfg(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_none_cfg"),
    ):
        return ServiceMessage()

    msg = ServiceMessage()

    with pytest.raises(ValueError, match="Missing required config object"):
        test_none_cfg(msg, None)


def test_execution_timing_metadata_accuracy():
    """Test that execution timing metadata is reasonably accurate."""

    @define_tool()
    def test_timing(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_timing"),
    ):
        time.sleep(0.05)  # Sleep for 50ms
        return ServiceMessage()

    msg = ServiceMessage()
    config = ServiceConfig()

    result = test_timing(msg, config)

    # Execution time should be at least 50ms (accounting for some overhead)
    assert result.metadata["execution"]["execution_time"] >= 0.045
    # But not absurdly high (< 1 second)
    assert result.metadata["execution"]["execution_time"] < 1.0

    # Config check time should be small
    assert result.metadata["execution"]["config_check_time"] < 0.1


def test_required_execution_config():
    """Test that required_execution_config is validated."""

    @define_tool(required_execution_config=["timeout"])
    def test_exec_config(
        msg: ServiceMessage,
        config: ServiceConfig,
        logger: logging.Logger = get_logger(f"{__name__}.test_exec_config"),
    ):
        return ServiceMessage()

    msg = ServiceMessage()

    # Missing required execution config
    with pytest.raises(ValueError, match="Missing required execution_config parameter"):
        test_exec_config(msg, ServiceConfig(execution_config={}))

    # With required execution config
    config = ServiceConfig(execution_config={"timeout": 30})
    result = test_exec_config(msg, config)
    assert result is not None
