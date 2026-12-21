from pathlib import Path
import pytest
import json
import yaml

from deepdiff import DeepDiff

from common_core.utils.workflow_utils import (
    Workflow,
    load_workflow_file,
    load_workflow_string,
)


def test_validate_workflow():
    workflow_str = """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: simple-test-
spec:
  arguments:
    parameters:
      - name: param1
        value: value1
  entrypoint: main
  onExit: eai-debug
  imagePullSecrets:
    - name: github-argo
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  templates:
    - name: main
      steps:
        - - name: do-nothing
            template: do-nothing
    - name: do-nothing
      script:
        image: python:3.9
        command: [python]
        source: |
          import pandas as pd
          df = pd.read_csv("tests/data/simple.csv")
          df.to_csv("/tmp/output.csv", index=False)
"""
    data = yaml.safe_load(workflow_str)
    Workflow(**data)


def test_validate_workflow_mixed():
    workflow_str = """
apiVersion: v1
kind: WorkflowTemplate
metadata:
  generateName: agent-thinking-
spec:
  onExit: display-debug
  imagePullSecrets:
    - name: github-argo
  arguments:
    parameters:
      - name: base-image
        value: example.com/common_core:latest
      - name: config
        value: '{}'
      - name: metadata
        value: '{}'
  volumeClaimTemplates:
    - metadata:
        name: workdir
      spec:
        accessModes:
          - ReadWriteMany
        resources:
          requests:
            storage: 1Gi
  entrypoint: main
  templates:
    - name: main
      dag:
        tasks:
          - name: get-all-contacts
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: |
                    {
                        "input_sources": {},
                        "parameters": {
                            "api_key": "HUBSPOT_KEY",
                            "object": "contacts",
                            "properties": ["email", "firstname", "lastname", "hubspot_owner_id", "ownercompany", "ownername"]
                        }
                    }
                - name: metadata
                  value: ''
                - name: node_type
                  value: retrieve_hubspot_data
          - name: filter-contacts-no-owner
            templateRef:
              name: eai-tools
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
                            "formula": "str(hubspot_owner_id) == 'nan' or str(hubspot_owner_id) == 'None' or str(hubspot_owner_id) == 'null' or str(hubspot_owner_id) == ''"
                        }
                    }
                - name: metadata
                  value: ''
                - name: node_type
                  value: transform_filter_dataframe
                - name: dependencies
                  value: '["get-all-contacts"]'
            dependencies:
              - get-all-contacts
          - name: select-account-info
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {
                        "input_sources": {
                            "input": "filter-contacts-no-owner.output.csv"
                        },
                        "parameters": {
                            "column_names": ["ownercompany", "ownername", "email", "firstname", "lastname"]
                        }
                    }
                - name: metadata
                  value: ''
                - name: node_type
                  value: transform_select_columns
                - name: dependencies
                  value: '["filter-contacts-no-owner"]'
            dependencies:
              - filter-contacts-no-owner
          - name: display-mis-assigned-contacts
            templateRef:
              name: eai-views
              template: eai-report
            arguments:
              parameters:
                - name: config
                  value: >-
                    {
                        "input_sources": {
                            "input": "select-account-info.output.csv"
                        },
                        "parameters": "{
                        }"
                    }
                - name: metadata
                  value: '{}'
                - name: node_type
                  value: export_output_artifacts
                - name: dependencies
                  value: '["select-account-info"]'
            dependencies:
              - select-account-info
    - name: display-debug
      dag:
        tasks:
          - name: display-debug
            templateRef:
              name: eai-views
              template: eai-debug
"""  # noqa: E501
    data = yaml.safe_load(workflow_str)
    Workflow(**data)

    data = yaml.safe_load(workflow_str.replace("eai-tools", "invalid-value"))
    with pytest.raises(ValueError):
        Workflow(**data)

    data = yaml.safe_load(workflow_str.replace("eai-views", "invalid-value"))
    with pytest.raises(ValueError):
        Workflow(**data)

    data = yaml.safe_load(workflow_str.replace("eai-report", "invalid-value"))
    with pytest.raises(ValueError):
        Workflow(**data)


@pytest.mark.parametrize(
    "workflow_file,input_type",
    [
        ("hubspot_setup.json", "file"),
        ("hubspot_setup.json", "str_buffer"),
        ("hubspot_setup.yaml", "file"),
        ("hubspot_setup.yaml", "str_buffer"),
    ],
)
def test_load_workflow(tmp_path, workflow_file, input_type):
    workflow_path = f"tests/data/workflows/{workflow_file}"
    with open(workflow_path, "r") as f:
        content = f.read()

    if input_type == "file":
        workflow = load_workflow_file(workflow_path)
    else:  # "str_buffer"
        path = Path("path/to/workflow.yaml")
        file_format = path.suffix[1:]
        assert file_format in ["json", "yaml"]
        workflow = load_workflow_string(content, format=file_format)

    print(f"Loaded workflow: {workflow.metadata.generateName}")
    print(f"Number of templates: {len(workflow.spec.templates)}")
    print(f"Entrypoint: {workflow.spec.entrypoint}")
    main_template = next(t for t in workflow.spec.templates if t.name == "main")
    if main_template.dag:
        print(f"Number of DAG tasks: {len(main_template.dag.tasks)}")

    # Validate the model by comparing to original
    if workflow_file.endswith(".json"):
        raw_obj = json.loads(content)
    else:  # YAML
        raw_obj = yaml.safe_load(content)
    # Add default values that Pydantic adds for required fields with defaults
    for tool in raw_obj["spec"]["templates"][1]["dag"]["tasks"]:
        if "dependencies" not in tool.keys():
            tool["dependencies"] = []
    workflow_json_str = workflow.model_dump_json(indent=4, exclude_none=True)
    workflow_obj = json.loads(workflow_json_str)
    diff = DeepDiff(raw_obj, workflow_obj, ignore_order=True)
    assert not diff, diff


def test_get_output_node_names_empty_graph():
    wf = Workflow(
        **{
            "apiVersion": "v1",
            "kind": "Workflow",
            "metadata": {"generateName": "test"},
            "spec": {
                "entrypoint": "main",
                "arguments": {"parameters": []},
                "onExit": "",
                "imagePullSecrets": [],
                "volumeClaimTemplates": [],
                "templates": [{"name": "main"}],  # no dag => empty graph
            },
        }
    )
    assert wf.get_output_node_names() == []


def test_get_output_node_names_single_node():
    task = {"name": "A", "templateRef": {"name": "eai-views", "template": "eai-debug"}}
    wf = Workflow(
        **{
            "apiVersion": "v1",
            "kind": "Workflow",
            "metadata": {"generateName": "test"},
            "spec": {
                "entrypoint": "main",
                "arguments": {"parameters": []},
                "onExit": "",
                "imagePullSecrets": [],
                "volumeClaimTemplates": [],
                "templates": [{"name": "main", "dag": {"tasks": [task]}}],
            },
        }
    )
    assert wf.get_output_node_names() == ["A"]


def test_get_output_node_names_linear_chain():
    base = {"name": "A", "templateRef": {"name": "eai-views", "template": "eai-debug"}}
    mid = {"name": "B", "templateRef": base["templateRef"], "dependencies": ["A"]}
    end = {"name": "C", "templateRef": base["templateRef"], "dependencies": ["B"]}
    wf = Workflow(
        **{
            "apiVersion": "v1",
            "kind": "Workflow",
            "metadata": {"generateName": "test"},
            "spec": {
                "entrypoint": "main",
                "arguments": {"parameters": []},
                "onExit": "",
                "imagePullSecrets": [],
                "volumeClaimTemplates": [],
                "templates": [{"name": "main", "dag": {"tasks": [base, mid, end]}}],
            },
        }
    )
    assert wf.get_output_node_names() == ["C"]


def test_get_output_node_names_fork():
    base = {"name": "A", "templateRef": {"name": "eai-views", "template": "eai-debug"}}
    b = {"name": "B", "templateRef": base["templateRef"], "dependencies": ["A"]}
    c = {"name": "C", "templateRef": base["templateRef"], "dependencies": ["A"]}
    wf = Workflow(
        **{
            "apiVersion": "v1",
            "kind": "Workflow",
            "metadata": {"generateName": "test"},
            "spec": {
                "entrypoint": "main",
                "arguments": {"parameters": []},
                "onExit": "",
                "imagePullSecrets": [],
                "volumeClaimTemplates": [],
                "templates": [{"name": "main", "dag": {"tasks": [base, b, c]}}],
            },
        }
    )
    assert set(wf.get_output_node_names()) == {"B", "C"}
