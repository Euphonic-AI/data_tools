"""Base Dataclasses for Euphonic AI."""

# Native Library Imports
from io import StringIO
import io
from typing import Any, Union, Optional
import json
import uuid
import requests

# Third Party Library Imports
from pydantic import BaseModel, Field
from pydantic.config import ConfigDict
import pandas as pd
import numpy as np

import logging
from common_core.utils.logger_utils import get_logger
from common_core.utils.parquet_serialization import load_dataframe_from_parquet

logger: logging.Logger = get_logger(__name__)


class ServiceConfig(BaseModel):
    """Configuration for a service node."""

    input_sources: dict[str, str] = Field(default_factory=dict)
    parameters: dict[str, Any] = {}
    execution_config: dict[str, Any] = {}

    def to_json(self):
        """Convert the configuration to a JSON string."""
        return json.dumps(self.model_dump(mode="json"))


class ServiceData(BaseModel):  # Sentence
    """Data Element for communication between service nodes."""

    # This is a Pydantic Config object that allows for arbitrary types
    # to be used in the model. This is useful for the dataframe attribute
    model_config = ConfigDict(arbitrary_types_allowed=True)

    uri: str
    dataframe: pd.DataFrame = None
    dtypes: dict[str, str] = {}

    def __init__(self, **kwargs):
        """Initialize the ServiceData object."""
        # Check if dataframe is passed as a dictionary, then convert to DataFrame
        if "dataframe" in kwargs and isinstance(kwargs["dataframe"], dict):
            df = pd.DataFrame(kwargs["dataframe"])

            # Apply dtypes if provided
            if "dtypes" in kwargs and kwargs["dtypes"]:
                from common_core.utils.dtype_utils import convert_column_dtype

                for col, dtype_str in kwargs["dtypes"].items():
                    if col in df.columns:
                        try:
                            # Convert column values to list, handling any index
                            # Use .values.tolist() to get just the values, ignoring index
                            column_values = df[col].values.tolist()

                            # Use convert_column_dtype which handles null strings properly
                            converted_series = convert_column_dtype(
                                column_values=column_values,
                                dtype_spec=dtype_str,
                                column_name=col,
                                ignore_errors=False,
                                logger=logger,
                            )
                            df[col] = converted_series.values
                        except Exception as e:
                            logger.warning(
                                f"Could not apply dtype {dtype_str} to column {col}: {e}"
                            )

            kwargs["dataframe"] = df

        super().__init__(**kwargs)

        # If dtypes not provided but dataframe exists, infer from dataframe
        if self.dataframe is not None and not self.dtypes:
            self.dtypes = {
                col: str(dtype) for col, dtype in self.dataframe.dtypes.items()
            }

    @classmethod
    def from_parameter(cls, json_string: str):
        """Create a ServiceData object from a JSON string."""
        return cls(
            uri="about:blank",
            dataframe=pd.read_json(StringIO(json_string)),
        )

    # Default constructor that uses best guess to load the data from the uri
    @classmethod
    def from_uri(cls, uri: str, buffer: Union[io.StringIO, None] = None):
        """Create a ServiceData object from a URI.

        Can optionally include a buffer to load the data from, instead of loading from local filesystem.
        """
        temp_dataframe = pd.DataFrame()
        uri_for_loading = uri
        load_arg = buffer if buffer else uri_for_loading
        try:
            if uri.endswith(".parquet"):
                if isinstance(load_arg, io.BytesIO):
                    # Buffer provided - use directly
                    temp_dataframe, _ = load_dataframe_from_parquet(load_arg)
                elif isinstance(load_arg, str):
                    # File path - read into buffer first
                    with open(load_arg, "rb") as f:
                        parquet_buffer = io.BytesIO(f.read())
                    temp_dataframe, _ = load_dataframe_from_parquet(parquet_buffer)
                else:
                    # load_arg is likely StringIO, which isn't supported for parquet
                    raise TypeError(
                        f"Parquet loading requires file path or BytesIO, got {type(load_arg)}"
                    )
            elif uri.endswith(".csv"):
                temp_dataframe = pd.read_csv(load_arg)
            elif uri.endswith(".json"):
                temp_dataframe = pd.read_json(load_arg)
            elif uri.endswith(".xlsx"):
                temp_dataframe = pd.read_excel(load_arg)
            else:
                # use requests to get content type header
                # this is a workaround for the fact that we don't have a file suffix
                data = requests.get(uri)
                content_type = data.headers.get("Content-Type")
                if content_type == "application/json":
                    temp_dataframe = pd.read_json(io.StringIO(data.text))
                elif content_type == "text/csv":
                    temp_dataframe = pd.read_csv(io.StringIO(data.text))
                elif (
                    content_type
                    == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                ):
                    temp_dataframe = pd.read_excel(io.BytesIO(data.content))
                elif content_type == "application/x-parquet":
                    temp_dataframe, _ = load_dataframe_from_parquet(
                        io.BytesIO(data.content)
                    )
                elif content_type == "application/octet-stream":
                    # Handle binary data (e.g., Excel files)
                    temp_dataframe = pd.read_excel(io.BytesIO(data.content))
                else:
                    raise ValueError("Unknown file type for uri: " + uri)
        except pd.errors.EmptyDataError as e:
            print(f"Empty Data Error: {e}")
        except Exception as e:
            logger.error(f"Error loading dataframe from uri {uri}: {e}")
            raise e

        return cls(uri=uri, dataframe=temp_dataframe)


class ServiceMessage(BaseModel):  # Narrative
    """Base Message for communication between service nodes."""

    metadata: dict = {}

    # List of Data Elements
    data: dict[str, ServiceData] = {}

    def to_json(self):
        """Convert the message to a dictionary."""
        response = {}
        response["metadata"] = self.metadata
        response["data"] = {}
        conversion_warnings = {}

        for data_key, data_value in self.data.items():
            dataframe_dict = data_value.dataframe.to_dict()
            for col, values in dataframe_dict.items():
                for idx, value in values.items():
                    # Check data types for each element in the dataframe
                    # TODO: Add support for nested lists and dictionaries (recusively)
                    # TODO: Do we need to add support for more data types?
                    # TODO: Should we fail over to str if not supported?
                    if not isinstance(
                        value,
                        (
                            int,
                            float,
                            bool,
                            str,
                            list,
                            tuple,
                            set,
                            dict,
                            np.ndarray,
                            uuid.UUID,
                            pd.Timestamp,
                            type(pd.NaT),
                            type(None),
                        ),
                    ):
                        type_name = type(value).__name__
                        if f"e_{type_name}" not in conversion_warnings:
                            conversion_warnings[f"e_{type_name}"] = 0

                        conversion_warnings[f"e_{type_name}"] += (
                            1 if f"e_{type_name}" in conversion_warnings else 1
                        )

                        # Convert to string
                        temp_value = str(value)
                        if " object at " in temp_value:
                            # cannot automatically convert to string
                            logger.error(
                                f"Unable to convert value {value} to string. Setting to None."
                            )
                            raise ValueError(
                                f"Unable to autoconvert value {value} to string. Setting to None."
                            )
                        else:
                            # Convert to string
                            value = temp_value
                            dataframe_dict[col][idx] = temp_value

                    # Convert any ndarray elements to lists
                    # This is needed to handle the vectors in the dataframe
                    if isinstance(value, np.ndarray):
                        dataframe_dict[col][idx] = value.tolist()
                        value = value.tolist()

                    # Convert any sets to lists
                    if isinstance(value, set):
                        dataframe_dict[col][idx] = list(value)
                        value = list(value)

                    # Remove NaN from all base classes and set to None
                    if isinstance(
                        value, (str, int, float, bool, type(None))
                    ) and pd.isna(value):
                        dataframe_dict[col][idx] = None

                    # Remove NaN from all lists and set to None
                    if isinstance(value, list):
                        for i, v in enumerate(value):
                            if pd.api.types.is_scalar(v) and pd.isna(v):
                                dataframe_dict[col][idx][i] = None

                    # Remove NaN from all dictionaries and set to None
                    if isinstance(value, dict):
                        for k, v in value.items():
                            if pd.api.types.is_scalar(v) and pd.isna(v):
                                dataframe_dict[col][idx][k] = None

                    if isinstance(value, uuid.UUID):
                        # Convert UUID to string
                        dataframe_dict[col][idx] = str(value)

                    if isinstance(value, pd.Timestamp):
                        # Convert Timestamp to string
                        dataframe_dict[col][idx] = value.isoformat()

                    # Handle pd.NaT (Not a Time) - convert to None
                    if isinstance(value, type(pd.NaT)) and pd.isna(value):
                        dataframe_dict[col][idx] = None

            # Capture dtype information for REST API serialization
            dtypes_dict = {
                col: str(dtype) for col, dtype in data_value.dataframe.dtypes.items()
            }

            response["data"][data_key] = {
                "uri": data_value.uri,
                "dataframe": dataframe_dict,
                "dtypes": dtypes_dict,
            }
        # If any conversion_warnings exist, log them
        if conversion_warnings:
            for key, count in conversion_warnings.items():
                logger.warning(
                    f"Conversion to string for type {key}: {count} occurrences."
                )

        return json.dumps(response)


class NodePayload(BaseModel):
    """Payload for a node."""

    message: ServiceMessage
    config: ServiceConfig

    def to_json(self):
        """Convert the payload to a JSON string."""
        json_str = json.dumps(
            {
                "message": json.loads(self.message.to_json()),
                "config": json.loads(self.config.to_json()),
            }
        )
        return json_str
