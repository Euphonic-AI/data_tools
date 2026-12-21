"""Utility functions for the common core service."""

# Standard library
import os
import json
from logging import Logger
from pathlib import Path

# Third-party libraries
from dotenv import load_dotenv

# Local source
from common_core.data_classes.base_classes import ServiceData, ServiceMessage
from common_core.utils.logger_utils import get_logger

# Global variables
# Note: I really hate globals and they should be avoided, but python...
# quote: "Global variables are evil" - Linus Torvalds


def load_object(
    object_path: str,
    logger: Logger = get_logger("load_object"),
) -> dict:
    """Load the configuration data from the config.json file."""
    try:
        with open(object_path) as file:
            contents = file.read()
            return json.loads(contents)
    except FileNotFoundError:
        logger.error(f"File not found: {object_path}")
        return {}
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON file: {object_path}")
        logger.error(f"File contents: {contents}")
        return {}


def get_parquet_files(
    data_path: str, logger: Logger = get_logger("get_parquet_files")
) -> dict[str, str]:
    """Get all parquet files in the data_path."""
    parquet_files = {}
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".parquet"):
                parquet_files[file.split(".")[0]] = os.path.join(root, file)
    return parquet_files


def get_csv_files(
    data_path: str, logger: Logger = get_logger("get_csv_files")
) -> dict[str, str]:
    """Get all csv files in the data_path."""
    csv_files = {}
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith(".csv"):
                csv_files[file.split(".")[0]] = os.path.join(root, file)
    return csv_files


def export_results(
    current_node_output_path: str,
    results: ServiceMessage,
    format: str = "csv",
    logger: Logger = get_logger("export_results"),
) -> None:
    """Export the results of the service to the output directory."""
    if format not in ["csv", "parquet", "html"]:
        raise ValueError(f"Unsupported export format: {format}")

    output_path = Path(current_node_output_path, "output")
    output_path.mkdir(parents=True, exist_ok=True)

    metadata_path = Path(output_path, "metadata.json")
    with open(metadata_path, "w") as f:
        logger.info(f"Exporting metadata to {metadata_path}")
        json.dump(results.metadata, f, indent=4)

    for output_name, svc_data in results.data.items():
        output_data_filename = f"{output_name}.{format}"
        output_data_file_path = output_path / output_data_filename
        logger.info(
            f'Exporting output named "{output_name}" to {output_data_file_path} with format {format}'
        )
        if format == "parquet":
            svc_data.dataframe.to_parquet(output_data_file_path, index=False)
        if format == "csv":
            svc_data.dataframe.to_csv(output_data_file_path, index=False)
        if format == "html":
            svc_data.dataframe.to_html(output_data_file_path, index=False, escape=False)


def get_service_message(
    data_path: str, logger: Logger = get_logger("get_service_message")
) -> ServiceMessage:
    """Load the configuration data from the config.json file."""
    dependencies = load_object(str(Path(data_path, "dependencies.json")))
    metadata = load_object(str(Path(data_path, "metadata.json")))
    source: dict[str, str] = {}

    data = {}
    logger.info(f"Found dependencies: {dependencies}")
    for dependency in dependencies:
        # Get the task dependencies one level up

        source.update(get_parquet_files(os.path.join(data_path, "..", dependency)))
        # source.update(get_csv_files(os.path.join(data_path, "..", dependency)))

        for file, path_str in source.items():
            path = Path(path_str)
            # Construct the dependency name by removing the file extension
            dep_name = f"{dependency}.{path.stem}"
            # Construct the URI
            dep_uri = f"{path.resolve()}"

            logger.info(f"Loading data input named {dep_name} from path {path}")
            data[dep_name] = ServiceData.from_uri(uri=dep_uri)

    return ServiceMessage(data=data, metadata=metadata)
