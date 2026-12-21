"""Common Core Tool Decorator Module."""

# Standard Library
from functools import wraps
import inspect
from typing import Optional, Any, Callable
from logging import Logger
import time
import re
import asyncio

# Local Source
from common_core.data_classes.base_classes import ServiceConfig, ServiceMessage
from common_core.utils.logger_utils import get_logger

# Module Constants
METADATA_SUBSTITUTION_PATTERN = r"^{{metadata\.([^}]+)}}$"


def _validate_function_signature(func: Callable) -> list:
    """Validate that function has correct signature for a tool.

    Args:
        func: Function to validate

    Returns:
        List of function parameters

    Raises:
        TypeError: If signature doesn't match requirements
    """
    sig = inspect.signature(func)
    params = list(sig.parameters.values())

    # First parameter must be annotated ServiceMessage
    if len(params) < 1 or params[0].annotation is not ServiceMessage:
        raise TypeError(
            f"{func.__name__}: first parameter must be annotated ServiceMessage"
        )

    # Second parameter must be annotated ServiceConfig
    if len(params) < 2 or params[1].annotation is not ServiceConfig:
        raise TypeError(
            f"{func.__name__}: second parameter must be annotated ServiceConfig"
        )

    # Third parameter must be annotated logging.Logger
    if len(params) < 3 or params[2].annotation is not Logger:
        raise TypeError(
            f"{func.__name__}: third parameter must be annotated logging.Logger"
        )

    return params


def _extract_tool_parameters(
    params: list, args: tuple, kwargs: dict, func_name: str, logger: Logger
) -> tuple[ServiceMessage, ServiceConfig]:
    """Extract ServiceMessage and ServiceConfig from function arguments.

    Args:
        params: List of function parameters from signature
        args: Positional arguments
        kwargs: Keyword arguments
        func_name: Name of function (for error messages)
        logger: Logger instance

    Returns:
        Tuple of (ServiceMessage, ServiceConfig)

    Raises:
        ValueError: If ServiceMessage cannot be extracted
    """
    logger.debug(f"Checking configuration on {func_name}")

    # Extract ServiceMessage
    msg_param = params[0].name
    if msg_param in kwargs:
        service_message = kwargs[msg_param]
    elif len(args) >= 1:
        service_message = args[0]
    else:
        raise ValueError(f"{func_name}: missing ServiceMessage argument")

    # Extract ServiceConfig
    cfg_param = params[1].name
    if cfg_param in kwargs:
        config = kwargs[cfg_param]
    elif len(args) >= 2:
        config = args[1]
    else:
        # Get default value from function signature
        config = params[1].default
        if config is inspect.Parameter.empty:
            config = ServiceConfig()

    return service_message, config


def _log_dataframe_info(
    logger: Logger, source_type: str, source_name: str, dataframe: Any
) -> None:
    """Log information about a DataFrame.

    Args:
        logger: Logger instance
        source_type: Type of source ("Input" or "Output")
        source_name: Name of the data source
        dataframe: DataFrame to log information about
    """
    logger.debug(
        f"{source_type} Source: {source_name} columns: {dataframe.columns.to_list()}"
    )
    logger.debug(
        f"{source_type} Source: {source_name} dtypes: {dataframe.dtypes.to_dict()}"
    )
    logger.debug(f"{source_type} Source: {source_name} length: {len(dataframe)}")


def _apply_adaptive_input_mapping(
    config: ServiceConfig,
    service_message: ServiceMessage,
    required_input_sources: list[str],
    optional_input_sources: list[str],
    func_name: str,
    logger: Logger,
) -> None:
    """Apply adaptive input source mapping when config.input_sources is empty.

    If config.input_sources is empty and service_message has data:
    - If tool expects single input and message has single input: map to "input"
    - Otherwise: auto-map each input to itself

    Args:
        config: ServiceConfig to modify
        service_message: ServiceMessage with data
        required_input_sources: List of required input names
        optional_input_sources: List of optional input names
        func_name: Function name (for logging)
        logger: Logger instance
    """
    # Initialize input_sources if None
    if config.input_sources is None:
        config.input_sources = {}

    # Only apply adaptive mapping if input_sources is empty and message has data
    if not config.input_sources and service_message.data:
        inputs = list(service_message.data.keys())
        tool_required_inputs = required_input_sources if required_input_sources else []
        tool_optional_inputs = optional_input_sources if optional_input_sources else []

        # If tool expects single input and message has single input, map to "input"
        if len(tool_required_inputs + tool_optional_inputs) == 1 and len(inputs) == 1:
            config.input_sources = {"input": inputs[0]}
            logger.info(
                f"Tool {func_name}: Adapted input source: 'input' mapped to '{inputs[0]}' "
                f"from ServiceMessage due to empty config.input_sources."
            )
        else:
            # Auto-map each input to itself
            config.input_sources = {inputs[i]: inputs[i] for i in range(len(inputs))}
            logger.info(
                f"Tool {func_name}: Auto-mapped input sources: {config.input_sources}"
            )


def _validate_required_fields(
    config: ServiceConfig,
    required_input_sources: list[str],
    required_parameters: list[str],
    required_execution_config: list[str],
    logger: Logger,
) -> None:
    """Validate that all required fields are present in config.

    Args:
        config: ServiceConfig to validate
        required_input_sources: List of required input source names
        required_parameters: List of required parameter names
        required_execution_config: List of required execution config names
        logger: Logger instance

    Raises:
        ValueError: If any required field is missing
    """
    # Check for required input sources
    for input_source in required_input_sources:
        if input_source not in config.input_sources:
            logger.critical(f"Missing required input source: {input_source}")
            raise ValueError(f"Missing required input source: {input_source}")

    # Check for required parameters
    for parameter in required_parameters:
        if parameter not in config.parameters:
            logger.critical(f"Missing required parameter: {parameter}")
            raise ValueError(f"Missing required parameter: {parameter}")

    # Check for required execution config
    for parameter in required_execution_config:
        if parameter not in config.execution_config:
            logger.critical(f"Missing required execution_config parameter: {parameter}")
            raise ValueError(
                f"Missing required execution_config parameter: {parameter}"
            )


def _substitute_metadata_in_parameters(
    config: ServiceConfig,
    service_message: ServiceMessage,
    func_name: str,
    logger: Logger,
) -> None:
    """Perform metadata substitution in parameters.

    Replaces parameters matching {{metadata.path}} pattern with values
    from service_message.metadata.

    Args:
        config: ServiceConfig to modify
        service_message: ServiceMessage with metadata
        func_name: Function name (for logging)
        logger: Logger instance

    Raises:
        ValueError: If metadata path cannot be resolved
    """
    modified_parameters = config.parameters.copy()
    logger.debug(f"Checking for metadata substitutions in parameters for {func_name}")
    any_substitutions = False

    for key, value in modified_parameters.items():
        # Only process string values
        if not isinstance(value, str):
            logger.debug(f"Skipping parameter '{key}' with non-string value: {value}")
            continue

        # Check if value matches substitution pattern
        match = re.fullmatch(METADATA_SUBSTITUTION_PATTERN, value)
        if not match:
            continue

        path_str = match.group(1)
        logger.debug(
            f"Found substitution pattern for parameter '{key}': {value}, path: 'metadata.{path_str}'"
        )

        # Validate that metadata exists
        if not service_message or not service_message.metadata:
            logger.critical(
                f"Parameter '{key}' ('{value}') requires metadata substitution, "
                f"but ServiceMessage or ServiceMessage.metadata is missing."
            )
            raise ValueError(
                f"Parameter '{key}' requires metadata substitution from '{value}', "
                f"but ServiceMessage or its metadata is not available."
            )

        # Navigate through metadata path
        current_resolved_value: Any = service_message.metadata
        parts = path_str.split(".")
        try:
            for part in parts:
                if isinstance(current_resolved_value, dict):
                    current_resolved_value = current_resolved_value[part]
                else:
                    # Path segment expects a dict but found non-dict value
                    raise KeyError(
                        f"Path segment '{part}' attempted on non-dictionary value."
                    )
        except KeyError:
            logger.warning(
                f"Failed to resolve metadata path 'metadata.{path_str}' for parameter '{key}'. "
                f"Segment '{part}' not found. Substituting None."
            )
            current_resolved_value = None

        modified_parameters[key] = current_resolved_value
        logger.info(
            f"Successfully substituted parameter '{key}': original value '{value}', "
            f"new value from 'metadata.{path_str}': {current_resolved_value}"
        )
        any_substitutions = True

    if any_substitutions:
        config.parameters = modified_parameters
        logger.info(
            f"Updated config.parameters with metadata substitutions for {func_name}"
        )


def _log_inputs_and_parameters(
    service_message: ServiceMessage,
    config: ServiceConfig,
    logger: Logger,
) -> None:
    """Log information about inputs and parameters.

    Args:
        service_message: ServiceMessage with data
        config: ServiceConfig with parameters
        logger: Logger instance
    """
    # Log input information
    if service_message and service_message.data:
        for input_source in service_message.data:
            temp_data = service_message.data[input_source].dataframe
            _log_dataframe_info(logger, "Input", input_source, temp_data)
    else:
        logger.warning("No input sources found in the service message")

    # Log parameters
    if config and config.parameters:
        for parameter in config.parameters:
            param_value_str = str(config.parameters[parameter])
            if len(param_value_str) > 5000:
                param_value_str = param_value_str[:5000] + "... (truncated)"
            logger.debug(f"Parameters: {parameter} value: {param_value_str}")
    else:
        logger.warning("No parameters found in the configuration")


def _process_output_metadata(
    output: ServiceMessage,
    service_message: ServiceMessage,
    config_start_time: float,
    config_end_time: float,
    execution_start_time: float,
    execution_end_time: float,
    func_name: str,
    logger: Logger,
) -> ServiceMessage:
    """Process output metadata by preserving global metadata and adding execution metadata.

    Args:
        output: Output ServiceMessage from tool execution
        service_message: Input ServiceMessage
        config_start_time: Start time of config check
        config_end_time: End time of config check
        execution_start_time: Start time of execution
        execution_end_time: End time of execution
        func_name: Function name (for logging)
        logger: Logger instance

    Returns:
        ServiceMessage with processed metadata
    """
    logger.debug(f"Setting global and execution metadata for {func_name}")

    # Log output information
    if output and output.data:
        for output_source in output.data:
            temp_data = output.data[output_source].dataframe
            _log_dataframe_info(logger, "Output", output_source, temp_data)

    # If output doesn't have global metadata, preserve input's global metadata
    # This maintains backward compatibility for functions that don't handle metadata
    if "global" not in output.metadata:
        input_metadata = service_message.metadata if service_message else {}
        input_global_metadata = (
            service_message.metadata.get("global") if input_metadata else {}
        )
        logger.debug(
            f"Adding 'global' metadata to output: {input_global_metadata} for {func_name}"
        )
        output.metadata["global"] = input_global_metadata
    else:
        logger.debug(
            f"Function '{func_name}' set global metadata, preserving its changes"
        )

    # Add execution timing metadata
    output.metadata["execution"] = {
        "config_check_time": config_end_time - config_start_time,
        "execution_time": execution_end_time - execution_start_time,
    }

    return output


def _validate_and_prepare_execution(
    params: list,
    args: tuple,
    kwargs: dict,
    func_name: str,
    required_input_sources: list[str],
    required_parameters: list[str],
    required_execution_config: list[str],
    optional_input_sources: list[str],
    logger: Logger,
) -> tuple[ServiceMessage, ServiceConfig, float, float]:
    """Perform validation and preparation steps common to sync and async wrappers.

    Args:
        params: List of function parameters
        args: Positional arguments
        kwargs: Keyword arguments
        func_name: Name of function being wrapped
        required_input_sources: Required input source names
        required_parameters: Required parameter names
        required_execution_config: Required execution config names
        optional_input_sources: Optional input source names
        logger: Logger instance

    Returns:
        Tuple of (service_message, config, config_start_time, config_end_time)
    """
    config_start_time = time.perf_counter()

    service_message, config = _extract_tool_parameters(
        params, args, kwargs, func_name, logger
    )

    # Check for missing config when required fields are specified
    if config is None and (
        required_input_sources or required_parameters or required_execution_config
    ):
        logger.critical("Missing required config object")
        raise ValueError("Missing required config object")

    # Apply adaptive input mapping
    if config is not None:
        _apply_adaptive_input_mapping(
            config,
            service_message,
            required_input_sources,
            optional_input_sources,
            func_name,
            logger,
        )

        # Validate required fields
        _validate_required_fields(
            config,
            required_input_sources,
            required_parameters,
            required_execution_config,
            logger,
        )

    # Log inputs and parameters
    _log_inputs_and_parameters(service_message, config, logger)

    # Perform metadata substitution
    if config and config.parameters:
        _substitute_metadata_in_parameters(config, service_message, func_name, logger)

    config_end_time = time.perf_counter()
    logger.info(
        f"Configuration check took {config_end_time - config_start_time} seconds on {func_name}"
    )

    return service_message, config, config_start_time, config_end_time


def _create_sync_wrapper(
    func: Callable,
    params: list,
    required_input_sources: list[str],
    required_parameters: list[str],
    required_execution_config: list[str],
    optional_input_sources: list[str],
    logger: Logger,
) -> Callable:
    """Create synchronous wrapper for tool function.

    Args:
        func: Function to wrap
        params: List of function parameters
        required_input_sources: Required input source names
        required_parameters: Required parameter names
        required_execution_config: Required execution config names
        optional_input_sources: Optional input source names
        logger: Logger instance

    Returns:
        Wrapped synchronous function
    """

    @wraps(func)
    def sync_wrapper(*args: Any, **kwargs: Any) -> ServiceMessage:
        """Sync wrapper for tool execution."""
        # Validate and prepare configuration
        service_message, config, config_start_time, config_end_time = (
            _validate_and_prepare_execution(
                params,
                args,
                kwargs,
                func.__name__,
                required_input_sources,
                required_parameters,
                required_execution_config,
                optional_input_sources,
                logger,
            )
        )

        # Execute function
        execution_start_time = time.perf_counter()
        output = func(*args, **kwargs)
        execution_end_time = time.perf_counter()

        # Process output metadata
        return _process_output_metadata(
            output,
            service_message,
            config_start_time,
            config_end_time,
            execution_start_time,
            execution_end_time,
            func.__name__,
            logger,
        )

    return sync_wrapper


def _create_async_wrapper(
    func: Callable,
    params: list,
    required_input_sources: list[str],
    required_parameters: list[str],
    required_execution_config: list[str],
    optional_input_sources: list[str],
    logger: Logger,
) -> Callable:
    """Create asynchronous wrapper for tool function.

    Args:
        func: Function to wrap
        params: List of function parameters
        required_input_sources: Required input source names
        required_parameters: Required parameter names
        required_execution_config: Required execution config names
        optional_input_sources: Optional input source names
        logger: Logger instance

    Returns:
        Wrapped asynchronous function
    """

    @wraps(func)
    async def async_wrapper(*args: Any, **kwargs: Any) -> ServiceMessage:
        """Async wrapper for tool execution."""
        # Validate and prepare configuration
        service_message, config, config_start_time, config_end_time = (
            _validate_and_prepare_execution(
                params,
                args,
                kwargs,
                func.__name__,
                required_input_sources,
                required_parameters,
                required_execution_config,
                optional_input_sources,
                logger,
            )
        )

        # Execute function
        execution_start_time = time.perf_counter()
        output = await func(*args, **kwargs)
        execution_end_time = time.perf_counter()

        # Process output metadata
        return _process_output_metadata(
            output,
            service_message,
            config_start_time,
            config_end_time,
            execution_start_time,
            execution_end_time,
            func.__name__,
            logger,
        )

    return async_wrapper


def define_tool(
    required_input_sources: Optional[list[str]] = None,
    required_parameters: Optional[list[str]] = None,
    required_execution_config: Optional[list[str]] = None,
    optional_input_sources: Optional[list[str]] = None,
    optional_parameters: Optional[list[str]] = None,
    optional_execution_config: Optional[list[str]] = None,
    register: bool = True,
    name: Optional[str] = None,
    logger: Logger = get_logger("define_tool"),
    # Tool palette metadata parameters
    category: Optional[str] = None,
    display_name: Optional[str] = None,
    parameter_types: Optional[dict[str, str]] = None,
    parameter_enums: Optional[dict[str, list[str]]] = None,
    internal: bool = False,
):
    """Decorate for checking the configuration of the tool.

    Args:
        required_input_sources: List of required input source names
        required_parameters: List of required parameter names
        required_execution_config: List of required execution config names
        optional_input_sources: List of optional input source names (for documentation)
        optional_parameters: List of optional parameter names (for documentation)
        optional_execution_config: List of optional execution config names (for documentation)
        register: Whether to auto-register this function as a tool (default: True)
        name: Custom name for the tool registration (default: function name)
        logger: Logger instance to use
        category: Tool category for UI (e.g., "transform", "calculate", "join")
        display_name: Human-readable name for UI (e.g., "Filter Dataframe")
        parameter_types: Dict mapping parameter names to types (e.g., {"limit": "int"})
        parameter_enums: Dict mapping parameter names to valid values
            (e.g., {"api_method": ["GET", "POST"]})
        internal: If True, exclude this tool from tool palette definitions
    """
    # Normalize parameters
    if required_input_sources is None:
        required_input_sources = []
    if required_parameters is None:
        required_parameters = []
    if required_execution_config is None:
        required_execution_config = []
    if optional_input_sources is None:
        optional_input_sources = []

    def decorator(func: Callable) -> Callable:
        """Code here runs during tool definition, not during tool execution."""
        # Validate function signature
        params = _validate_function_signature(func)

        # Create appropriate wrapper based on function type
        if asyncio.iscoroutinefunction(func):
            wrapper = _create_async_wrapper(
                func,
                params,
                required_input_sources,
                required_parameters,
                required_execution_config,
                optional_input_sources,
                logger,
            )
        else:
            wrapper = _create_sync_wrapper(
                func,
                params,
                required_input_sources,
                required_parameters,
                required_execution_config,
                optional_input_sources,
                logger,
            )

        # Store palette metadata on wrapper for extraction
        setattr(
            wrapper,
            "_tool_metadata",
            {
                "category": category,
                "display_name": display_name,
                "parameter_types": parameter_types or {},
                "parameter_enums": parameter_enums or {},
                "internal": internal,
                # Include optional parameters for documentation/tool palettes
                "optional_parameters": optional_parameters or [],
                "optional_execution_config": optional_execution_config or [],
            },
        )

        # Auto-register the tool if enabled
        if register:
            try:
                from common_core.utils.tool_registry import register_tool

                tool_name = name or func.__name__
                is_async = asyncio.iscoroutinefunction(func)
                register_tool(tool_name, wrapper)
                logger.debug(f"Auto-registered tool: {tool_name} (async={is_async})")
            except ImportError:
                logger.warning("Could not import registry for auto-registration")

        return wrapper

    return decorator


# backwards compatibility - can remove once all upstream code uses "define_tool"
def config_check(
    required_input_sources: Optional[list[str]] = None,
    required_parameters: Optional[list[str]] = None,
    required_execution_config: Optional[list[str]] = None,
    optional_input_sources: Optional[list[str]] = None,
    optional_parameters: Optional[list[str]] = None,
    optional_execution_config: Optional[list[str]] = None,
):
    """Alias for define_tool decorator."""
    return define_tool(
        required_input_sources=required_input_sources,
        required_parameters=required_parameters,
        required_execution_config=required_execution_config,
        optional_input_sources=optional_input_sources,
        optional_parameters=optional_parameters,
        optional_execution_config=optional_execution_config,
        register=True,  # Do not auto-register
    )
