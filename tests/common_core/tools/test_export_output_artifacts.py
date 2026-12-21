# standard library
from pathlib import Path

# local library
from common_core.data_classes.base_classes import (
    ServiceData,
    ServiceMessage,
    ServiceConfig,
)
from common_core.tools.export_output_artifacts import export_output_artifacts


def test_export_output_artifacts(tmp_path):
    bucket_id = "my-bucket-id"
    local_dir = Path(tmp_path, ".local_object_store")
    data_in = ServiceData.from_uri("./tests/data/simple.csv")
    msg = export_output_artifacts(
        ServiceMessage(data={"input": data_in}),
        ServiceConfig(
            input_sources={"input": "input"},
            execution_config={
                "local_object_store_dir": str(local_dir),
                "bucket_id": bucket_id,
            },
        ),
    )
    assert msg.data.keys() == {"output"}
    assert msg.data["output"].dataframe.equals(data_in.dataframe)
    assert msg.data["output"].uri == "about:blank"
