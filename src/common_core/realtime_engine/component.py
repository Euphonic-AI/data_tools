"""Realtime Engine component for running workflows."""

import asyncio
import contextvars
import copy
import io
import json
import concurrent.futures
import gc
import logging
import os
import psutil
from pathlib import Path
import traceback
import pandas as pd
import yaml
from collections import defaultdict, deque
import uuid
from enum import Enum
from typing import Any, Dict, Optional, Tuple, Union, TextIO

from common_core.global_config.settings import get_settings_value
from common_core.utils.datetime_utils import get_now_iso
from common_core.data_classes.base_classes import (
    ServiceMessage,
    ServiceConfig,
    ServiceData,
)
from common_core.interfaces.object_store.object_store_interface import (
    ObjectStoreInterface,
)
from common_core.utils.tool_registry import get_tool
from common_core.utils.parquet_serialization import (
    save_dataframe_to_parquet,
    load_dataframe_from_parquet,
)
from common_core.utils.workflow_utils import (
    DAG,
    Parameter,
    TaskArgument,
    WorkflowTask,
    Workflow,
    load_workflow_file,
    load_workflow_string,
)

from common_core.utils.logger_utils import get_logger

logger: logging.Logger = get_logger("realtime_engine.component")

# ContextVar for tracking which node is currently executing (used by log capture)
_current_node_name: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_current_node_name", default=None
)


def _log_memory_usage(context: str) -> None:
    """Log current memory usage for monitoring."""
    process = psutil.Process()
    mem_info = process.memory_info()
    mem_mb = mem_info.rss / 1024 / 1024
    logger.info(f"Memory usage at {context}: {mem_mb:.2f} MB")


class _NodeLogFilter(logging.Filter):
    """Filter that tags log records with the current node name from ContextVar."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach node_name attribute to the log record."""
        record.node_name = _current_node_name.get(None)  # type: ignore[attr-defined]
        return True


class _NodeLogHandler(logging.Handler):
    """Handler that captures log messages for a specific node into a buffer."""

    def __init__(self, node_name: str, log_buffer: list[str]) -> None:
        super().__init__()
        self.node_name = node_name
        self.log_buffer = log_buffer
        self.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )

    def emit(self, record: logging.LogRecord) -> None:
        """Append formatted log line if the record belongs to this node."""
        if getattr(record, "node_name", None) == self.node_name:
            self.log_buffer.append(self.format(record))


def _setup_node_log_capture(
    node_name: str,
) -> tuple[logging.Handler, list[str], contextvars.Token]:
    """Set up log capture for a specific node.

    Returns the handler, the log buffer, and the ContextVar token for teardown.
    """
    token = _current_node_name.set(node_name)
    log_buffer: list[str] = []
    handler = _NodeLogHandler(node_name, log_buffer)
    node_filter = _NodeLogFilter()
    handler.addFilter(node_filter)
    logging.getLogger().addHandler(handler)
    return handler, log_buffer, token


def _teardown_node_log_capture(
    handler: logging.Handler, token: contextvars.Token
) -> None:
    """Remove log capture handler and reset ContextVar."""
    try:
        logging.getLogger().removeHandler(handler)
    except Exception:
        pass
    try:
        _current_node_name.reset(token)
    except Exception:
        pass


async def run_tool_node(
    node_type: str, config: ServiceConfig, service_msg: ServiceMessage
) -> ServiceMessage:
    """Run a node with the given configuration and data path.

    Handles both synchronous and asynchronous tool functions.
    """
    tool_func = get_tool(node_type)

    # Check if the tool function is async
    if asyncio.iscoroutinefunction(tool_func):
        # If it's async, await it
        results = await tool_func(
            service_msg,
            config,
        )
    else:
        # If it's sync, call it normally
        results = tool_func(
            service_msg,
            config,
        )

    if len(results.data) == 0 or any(
        [data.dataframe is None for data in results.data.values()]
    ):
        # TODO discuss: is this exception necessary? or is it overzealous?
        raise Exception(
            f"Output for {node_type}: at least one output dataframe is None."
        )
    return results


def get_parameter_value(parameters: dict, key_name: str) -> Any:
    """
    Get parameter value from Argo workflow JSON by key name.

    Args:
        json_file_path (str): Path to JSON file
        key_name (str): Name of parameter to find
    Returns:
        any: Value of parameter if found, None otherwise
    """
    for param in parameters:
        if param["name"] == key_name:
            return param["value"]
    return None


class NODE_STATUS(Enum):
    """States for a node in the workflow."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"


async def _get_dag(workflow: Workflow) -> Tuple[DAG, dict[str, WorkflowTask]]:
    # FIXME: this name should be defined as a var in the agent prompts and set in the workflow header
    _MAIN_DAG_NAME = "main"
    dags = {}
    for template in workflow.spec.templates:
        if template.dag is not None:
            name = template.name
            dags[name] = template.dag
    # TODO: add real support for workflows which include more than one DAG definition
    dag = dags.get(_MAIN_DAG_NAME)
    if dag is None:
        raise ValueError("No main DAG definition found in workflow.")
    if len(dags) > 1:
        logger.warning(
            "Execution will continue, ignoring DAGs with name other than 'main'. "
            f"Found other DAG names: {[name for name in dags.keys() if name != _MAIN_DAG_NAME]}"
        )
    task_names = [task.name for task in dag.tasks]
    task_dict = {task.name: task for task in dag.tasks}
    # duplicate task names would break our indexing scheme
    if len(task_names) != len(task_dict):
        duplicate_task_names = await _find_all_duplicates(task_names)  # noqa: F841
        raise ValueError(
            "Duplicate task names are not allowed. Duplicates: {duplicate_task_names}"
        )
    for task in dag.tasks:
        dependencies = task.dependencies or []
        for dependency in dependencies:
            if dependency not in task_names:
                raise ValueError(
                    f"Task {task.name} has a dependency {dependency} which is not defined in the DAG."
                )
    return dag, task_dict


async def _init_state(dag: DAG) -> pd.DataFrame:
    state = pd.DataFrame(
        {
            "name": pd.Series(dtype=str),
            "node_type": pd.Series(dtype=str),
            "status": pd.Series(dtype=str),
            "remaining": pd.Series(dtype=object),
            "dependencies": pd.Series(dtype=object),
            "artifacts": pd.Series(dtype=object),
            "started_at": pd.Series(dtype=object),
            "finished_at": pd.Series(dtype=object),
            "execution_log": pd.Series(dtype=object),
        }
    )
    for i, task in enumerate(dag.tasks):
        dependencies = task.dependencies or []
        task_arguments = task.arguments or TaskArgument(parameters=[])
        node_type_params = [
            param.value
            for param in task_arguments.parameters
            if param.name == "node_type"
        ]
        if len(node_type_params) != 1:
            raise ValueError(
                f"Task {task.name} must have exactly one 'node_type' parameter."
            )
        node_type = node_type_params[0]
        status = NODE_STATUS.PENDING.value
        state.loc[i] = {
            "name": task.name,
            "node_type": node_type,
            "status": status,
            "remaining": dependencies,
            "dependencies": dependencies,
            "artifacts": [],
            "started_at": None,
            "finished_at": None,
            "execution_log": None,
        }
    return state


async def _apply_topological_sort(state_in: pd.DataFrame) -> None:
    """
    Perform topological sort on the workflow nodes and updates state DataFrame in place.

    Args:
        workflow: Workflow object containing the DAG
        state: DataFrame containing node states and dependencies
    """
    logger.debug("Starting topological sort")
    state = copy.deepcopy(state_in)

    # Create a copy of dependencies to work with
    in_degree = state["remaining"].apply(lambda x: len(x) if x is not None else 0)

    processed = []
    ready_nodes = state[in_degree == 0].index.tolist()
    while ready_nodes:
        current_node = ready_nodes.pop(0)
        current_node_name = state.at[current_node, "name"]
        processed.append(current_node)

        # Find all downstream nodes which depend on the current node
        downstream_nodes = state[
            state["dependencies"].apply(
                lambda x: current_node_name in x if x is not None else False
            )
        ]

        # For each downstream node, update incoming edges and mark ready if none left
        state["remaining"] = state["remaining"].apply(
            lambda x: [y for y in x if y != current_node_name]
        )
        for idx in downstream_nodes.index:
            if len(state.at[idx, "remaining"]) == 0:
                ready_nodes.append(idx)

    if any(state["remaining"].apply(lambda x: len(x) > 0)):
        raise ValueError("Cycle detected in workflow graph: not all edges consumed")
    if len(processed) != len(state):
        raise ValueError("Cycle detected in workflow graph: not all nodes processed")

    # finally, reorder state_in using the ordering we developed
    state_in[:] = state_in.loc[processed].reset_index(drop=True)

    logger.debug("Topological sort completed")


async def _find_all_duplicates(strings: list[str]) -> set[str]:
    seen = set()
    return {x for x in strings if x in seen or seen.add(x)}  # type: ignore[func-returns-value]


# *****************************************************************************
# Begin state manipulation functions
async def _get_nodes_ready_to_run_locked(state: pd.DataFrame) -> list[str]:
    ready_rows = state[
        (state["status"] == NODE_STATUS.PENDING.value)
        & (state["remaining"].apply(len) == 0)
    ]
    return ready_rows["name"].tolist()


async def _get_nodes_not_completed_locked(state: pd.DataFrame) -> list[str]:
    not_completed_rows = state[
        (state["status"] != NODE_STATUS.DONE.value)
        & (state["status"] != NODE_STATUS.ERROR.value)
    ]
    return not_completed_rows["name"].tolist()


async def _get_node_state_locked(node_name: str, state: pd.DataFrame) -> dict:
    # in init we validated that there's exactly one entry in the state per node name
    # so iloc[0] is always correct to do here
    return state[state["name"] == node_name].iloc[0].to_dict()


async def _set_node_status_locked(
    node_name: str, state: pd.DataFrame, status: NODE_STATUS
) -> None:
    state.loc[state["name"] == node_name, "status"] = status.value


async def _remove_as_remaining_locked(node_name: str, state: pd.DataFrame) -> None:
    state["remaining"] = state["remaining"].apply(
        lambda x: [y for y in x if y != node_name]
    )


async def _mark_as_errored_locked(node_name: str, state: pd.DataFrame) -> None:
    await _set_node_status_locked(node_name, state, NODE_STATUS.ERROR)
    await _remove_as_remaining_locked(node_name, state)


async def _add_node_artifact_locked(
    node_name: str, state: pd.DataFrame, artifact: str
) -> None:
    state.loc[state["name"] == node_name, "artifacts"].iloc[0].append(artifact)


async def _set_node_execution_info_locked(
    node_name: str,
    state: pd.DataFrame,
    started_at: str | None = None,
    finished_at: str | None = None,
    execution_log: str | None = None,
) -> None:
    """Set timing and log fields on a node in the state DataFrame."""
    if started_at is not None:
        state.loc[state["name"] == node_name, "started_at"] = started_at
    if finished_at is not None:
        state.loc[state["name"] == node_name, "finished_at"] = finished_at
    if execution_log is not None:
        state.loc[state["name"] == node_name, "execution_log"] = execution_log


# End state manipulation functions
# *****************************************************************************


# this is the method which executes a single node in the workflow
async def _run_node(
    node_name: str,
    node_type: str,
    run_id: str,
    node_task: WorkflowTask,
    svc_msg_orig: ServiceMessage,
    state: pd.DataFrame,
    lock: asyncio.Lock,
    object_store: ObjectStoreInterface,
) -> None:
    started_at = get_now_iso()
    handler, log_buffer, ctx_token = _setup_node_log_capture(node_name)
    try:
        async with lock:
            await _set_node_execution_info_locked(
                node_name, state, started_at=started_at
            )

        arguments = node_task.arguments
        parameters: list[Parameter] = [] if arguments is None else arguments.parameters
        config = None
        for p in parameters:
            if p.name == "config":
                config = json.loads(p.value)
                break
        if config is None:
            logger.warning(f"No configuration parameters found for node {node_name}")
            config = {}
        input_sources = config.get("input_sources", {})
        node_parameters = config.get("parameters", {})

        # FIXME: this may not match the paths upstream, which could be custom
        # we should thread this through via some kind of input
        local_object_store_dir: str = config.get("execution_config", {}).get(
            "local_object_store_dir", get_settings_value("local_object_store_dir")
        )
        svc_config = ServiceConfig(
            input_sources=input_sources,
            parameters=node_parameters,
            execution_config={
                "local_object_store_dir": str(local_object_store_dir),
                "bucket_id": run_id,
            },
        )

        # get each of the input sources
        svc_msg: ServiceMessage = ServiceMessage(
            metadata=copy.deepcopy(svc_msg_orig.metadata)
        )
        # Collect global metadata from all input sources (union strategy)
        accumulated_global_metadata = (
            svc_msg.metadata.get("global", {}).copy() if svc_msg.metadata else {}
        )

        for input_name, input_uri in input_sources.items():
            if input_uri in svc_msg_orig.data.keys():
                # this data was inputted to the main workflow, not a node output
                # use reference instead of deepcopy to reduce memory usage
                svc_data = svc_msg_orig.data[input_uri]
                logger.debug(
                    f"Using original input '{input_uri}' with dtypes: {svc_data.dataframe.dtypes.to_dict()}"
                )
            else:
                svc_data, global_metadata = await _load_node_output(
                    run_id, input_uri, object_store
                )
                # Merge global metadata from this input source (later sources override earlier ones)
                if global_metadata:
                    accumulated_global_metadata.update(global_metadata)
            svc_msg.data[input_uri] = svc_data

        # Update the service message with merged global metadata
        if accumulated_global_metadata:
            if svc_msg.metadata is None:
                svc_msg.metadata = {}
            svc_msg.metadata["global"] = accumulated_global_metadata

        # run the node
        logger.debug(f"Running node {node_name} of type {node_type}")
        results: ServiceMessage = await run_tool_node(node_type, svc_config, svc_msg)
        logger.debug(f"Node {node_name} returned {len(results.data)} outputs")

        # save the results to the object store
        for output_name in results.data.keys():
            if output_name.endswith(".parquet"):
                output_uri = f"{node_name}.{output_name}"
            else:
                output_uri = f"{node_name}.{output_name}.parquet"
            svc_data = results.data[output_name]
            logger.debug(f"Saving node output: {output_uri} to run_id: {run_id}")
            # Extract global metadata from results to persist alongside the data
            global_metadata = (
                results.metadata.get("global", {}) if results.metadata else {}
            )
            save_workflow_artifact(
                run_id, output_uri, svc_data, object_store, global_metadata
            )
            async with lock:
                await _add_node_artifact_locked(node_name, state, output_uri)

        # explicitly clean up to reduce memory usage
        del svc_msg
        del results
        gc.collect()
        _log_memory_usage(f"after node {node_name}")

        # mark the node as finished
        # and remove from downstream "remaining" lists
        finished_at = get_now_iso()
        execution_log = "\n".join(log_buffer)
        async with lock:
            await _set_node_status_locked(node_name, state, NODE_STATUS.DONE)
            await _remove_as_remaining_locked(node_name, state)
            await _set_node_execution_info_locked(
                node_name,
                state,
                finished_at=finished_at,
                execution_log=execution_log,
            )
    except Exception as e:
        tb_str = traceback.format_exc()
        logger.error(f"Error running node {node_name}: {e}")
        logger.error(f"Stack trace:\n{tb_str}")
        finished_at = get_now_iso()
        execution_log = "\n".join(log_buffer)
        # Append traceback to log
        if execution_log:
            execution_log += "\n" + tb_str
        else:
            execution_log = tb_str
        async with lock:
            await _mark_as_errored_locked(node_name, state)
            await _set_node_execution_info_locked(
                node_name,
                state,
                finished_at=finished_at,
                execution_log=execution_log,
            )
        raise
    finally:
        _teardown_node_log_capture(handler, ctx_token)


async def _load_node_output(
    run_id: str, output_uri: str, object_store: ObjectStoreInterface
) -> Tuple[ServiceData, Dict[str, Any]]:
    # Try to load with the given URI first
    try:
        contents = object_store.load(run_id, output_uri)
    except FileNotFoundError:
        # If not found and URI doesn't end with .parquet, try adding .parquet
        if not output_uri.endswith(".parquet"):
            output_uri = f"{output_uri}.parquet"
            contents = object_store.load(run_id, output_uri)
        else:
            raise

    buffer = io.BytesIO()
    # Ensure contents is bytes for BytesIO
    if isinstance(contents, str):
        buffer.write(contents.encode())
    else:
        buffer.write(contents)
    buffer.seek(0)

    # Load DataFrame with type preservation and global metadata
    dataframe, global_metadata = load_dataframe_from_parquet(buffer)

    # Ensure URI has .parquet extension
    if not output_uri.endswith(".parquet"):
        output_uri = f"{output_uri}.parquet"

    result = ServiceData(uri=output_uri, dataframe=dataframe)
    logger.debug(
        f"Loaded DataFrame from {output_uri} with dtypes: {dataframe.dtypes.to_dict()}"
    )
    return result, global_metadata


def save_workflow_artifact(
    run_id: str,
    output_uri: str,
    svc_data: ServiceData,
    object_store: ObjectStoreInterface,
    global_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save workflow artifact (input or output) with type and metadata preservation.

    Uses save_dataframe_to_parquet() to ensure complex types (lists, dicts, UUIDs, sets)
    and global metadata are preserved in the parquet file schema.

    Args:
        run_id: Workflow run identifier for storage bucket
        output_uri: URI for the artifact (e.g., 'node.output.parquet')
        svc_data: ServiceData containing the DataFrame to save
        object_store: Object store instance for persistence
        global_metadata: Optional global metadata to embed in parquet schema
    """
    buffer = io.BytesIO()
    logger.debug(f"Saving DataFrame with dtypes: {svc_data.dataframe.dtypes.to_dict()}")
    save_dataframe_to_parquet(svc_data.dataframe, buffer, global_metadata)
    object_store.save(run_id, output_uri, buffer.getvalue())


def _auto_apply_input_sources(task_dict: dict) -> dict:
    """Allow tasks to access their inputs."""
    for task_name, task in task_dict.items():
        if (
            task.arguments is not None
            and task.arguments.parameters is not None
            and len(task.dependencies) == 1
        ):
            for param in task.arguments.parameters:
                if param.name == "config":
                    try:
                        temp_param = json.loads(param.value)
                    except json.JSONDecodeError:
                        logger.warning(
                            f"Task {task_name} has a malformed config parameter: {param.value}"
                        )
                        break
                    if isinstance(temp_param, dict) and "input_sources" in temp_param:
                        # check the length of the input source is greater than 0
                        if len(temp_param["input_sources"]) == 0:
                            # if we get here, we need to add the input sources
                            temp_param["input_sources"] = {
                                "input": f"{task.dependencies[0]}.output"
                            }
                            # update the config parameter with the input sources
                            param.value = json.dumps(temp_param)
    return task_dict


# this is the main method for executing workflows
async def run_workflow(
    workflow: Workflow,
    svc_msg: ServiceMessage,
    object_store: ObjectStoreInterface,
    run_id: str | None = None,
) -> Tuple[str, pd.DataFrame]:
    """Run a workflow locally and return the run ID and final state.

    Args:
        workflow: The workflow to execute.
        svc_msg: The service message containing input data.
        object_store: The object store interface for data persistence.
        run_id: Optional pre-generated run ID. If not provided, a new UUID will be generated.

    Returns:
        A tuple containing the workflow run ID and the workflow state DataFrame.
    """
    logger.info("Starting run of workflow.")
    _log_memory_usage("workflow start")

    # generate a table to represent this graph
    # Create a pandas dataframe with the specified columns
    logger.debug("Initializing state")
    run_id_was_none = run_id is None
    if run_id is None:
        run_id = str(uuid.uuid4())
    logger.info(f"Run ID: {run_id}")

    # If run_id was not provided (i.e., called directly, not through execute_local_workflows),
    # pre-save input data to object store so nodes can access it after svc_msg.data is cleared
    if run_id_was_none and svc_msg.data:
        logger.debug("Pre-saving input data to object store")
        # Extract global metadata to preserve in input artifacts
        global_metadata = svc_msg.metadata.get("global", {}) if svc_msg.metadata else {}
        for input_name, svc_data in svc_msg.data.items():
            # Determine output URI with .parquet extension
            output_uri = (
                input_name
                if input_name.endswith(".parquet")
                else f"{input_name}.parquet"
            )
            # Use centralized save function for type and metadata preservation
            save_workflow_artifact(
                run_id, output_uri, svc_data, object_store, global_metadata
            )

    dag, dag_task_dict = await _get_dag(workflow)
    dag_task_dict = _auto_apply_input_sources(dag_task_dict)
    state = await _init_state(dag)

    # do a topological sort so we don't need to worry about node dependencies
    logger.debug("Sorting nodes")
    await _apply_topological_sort(state)

    logger.debug("Running nodes")
    tasks: set[asyncio.Task] = set()
    lock = asyncio.Lock()
    original_data_cleared = False
    try:
        async with lock:
            nodes_ready_to_run: list[str] = await _get_nodes_ready_to_run_locked(state)
            nodes_not_completed: list[str] = await _get_nodes_not_completed_locked(
                state
            )
        while len(nodes_not_completed) > 0:
            if tasks:
                done, tasks = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
            async with lock:
                nodes_ready_to_run = await _get_nodes_ready_to_run_locked(state)
                for node_name in nodes_ready_to_run:
                    node_state = await _get_node_state_locked(node_name, state)
                    if len(node_state["remaining"]) > 0:
                        raise Exception(
                            "Node is ready to run but still has dependencies. This should not happen."
                        )
                    # if any dependencies have errored, error this node and move on
                    errored = False
                    for dependency in node_state["dependencies"]:
                        dep_state = await _get_node_state_locked(dependency, state)
                        if dep_state["status"] == NODE_STATUS.ERROR.value:
                            await _mark_as_errored_locked(node_name, state)
                            errored = True
                            break
                    if errored:
                        continue

                    # run. when complete, prune dependencies
                    node_type = node_state["node_type"]
                    node_task_defn = dag_task_dict[node_name]
                    await _set_node_status_locked(node_name, state, NODE_STATUS.RUNNING)
                    tasks.add(
                        asyncio.create_task(
                            _run_node(
                                node_name,
                                node_type,
                                run_id,
                                node_task_defn,
                                svc_msg,
                                state,
                                lock,
                                object_store,
                            )
                        )
                    )
                nodes_not_completed = await _get_nodes_not_completed_locked(state)

            # Clear original message data once all root nodes have started
            # Root nodes are those with no dependencies
            if not original_data_cleared:
                async with lock:
                    root_nodes_started = all(
                        state[
                            (state["dependencies"].apply(len) == 0)
                            & (state["status"] != NODE_STATUS.PENDING.value)
                        ]["name"].tolist()
                    )
                    if (
                        root_nodes_started
                        and len(state[state["dependencies"].apply(len) == 0]) > 0
                    ):
                        logger.debug(
                            "Clearing original message data to reduce memory usage"
                        )
                        svc_msg.data.clear()
                        original_data_cleared = True
                        gc.collect()
                        _log_memory_usage("after clearing original data")
    except Exception as e:
        logger.error(f"Exception received: {e}")
        logger.error("Cancelling all tasks")
        for task in tasks:
            task.cancel()
        raise e
    # do a final gather for safety. all tasks should be nearly complete by this point
    asyncio.gather(*tasks)
    # done!
    _log_memory_usage("workflow completion")
    logger.info("Run completed.")
    return run_id, state


def async_run_workflow(
    workflow: Workflow,
    svc_msg: ServiceMessage,
    object_store: ObjectStoreInterface,
    run_id: str | None = None,
) -> Tuple[str, pd.DataFrame]:
    """Execute a workflow asynchronously.

    Args:
        workflow: The workflow to execute.
        svc_msg: The service message containing input data.
        object_store: The object store interface for data persistence.
        run_id: Optional pre-generated run ID. If not provided, a new UUID will be generated.

    Returns:
        A tuple containing the workflow run ID and the workflow state DataFrame.
    """
    # Check if we're already in an event loop
    try:
        logger.debug("Checking for existing event loop...")
        _ = asyncio.get_running_loop()  # noqa: F841
        # If the above line succeeded, we're already in an event loop, so we can't
        # use asyncio.run(). Instead, we need to create a new event loop in a thread.

        def run_in_new_loop():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(
                    run_workflow(workflow, svc_msg, object_store, run_id)
                )
            finally:
                new_loop.close()

        logger.debug(
            "Existing event loop found. Creating a new thread to run the workflow..."
        )
        with concurrent.futures.ThreadPoolExecutor() as executor:
            logger.debug("Submitting run_in_new_loop to executor...")
            future = executor.submit(run_in_new_loop)
            logger.debug("Waiting for the workflow to complete...")
            workflow_run_id, workflow_run_state_df = future.result()
            logger.debug("Workflow completed successfully in new thread.")

    except RuntimeError:
        # No event loop is running, safe to use asyncio.run()
        logger.debug(
            "No existing event loop found. Using asyncio.run() to execute the workflow..."
        )
        workflow_run_id, workflow_run_state_df = asyncio.run(
            run_workflow(workflow, svc_msg, object_store, run_id)
        )
    return workflow_run_id, workflow_run_state_df


# convenience method for loading a workflow from file and then calling run.
async def load_and_run_workflow(
    workflow_source: str,
    svc_msg: ServiceMessage,
    object_store: ObjectStoreInterface,
) -> Tuple[str, pd.DataFrame]:
    """Load a workflow from a file, run it and return the run ID and final state."""
    logger.debug("Load workflow")
    if isinstance(workflow_source, str):
        # Load from file
        workflow = load_workflow_file(workflow_source)
    else:
        # Load from string buffer
        workflow = load_workflow_string(workflow_source)
    return await run_workflow(workflow, svc_msg, object_store)
