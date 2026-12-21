"""Common fixtures for testing Euphonic workflow executions."""

import pytest


@pytest.fixture
def workflow_one_node():
    """Return a simple workflow with one node."""
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow-one-node-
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
    - name: eai-debug
      steps:
        - - name: debug
            templateRef:
              name: eai-views
              template: eai-debug
    - name: main
      dag:
        tasks:
          - name: multiply-data-by-10
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "input"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 * 10"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
"""


@pytest.fixture
def workflow_multi_nodes():
    """
    Define a workflow which has two nodes which reference the input "simple.csv" DF.

    It also has two nodes which produce a "final" output which doesn't get passed to another node
    """
    return """
apiVersion: argoproj.io/v1alpha1
kind: Workflow
metadata:
  generateName: workflow-multi-nodes-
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
    - name: eai-debug
      steps:
        - - name: debug
            templateRef:
              name: eai-views
              template: eai-debug
    - name: main
      dag:
        tasks:
          - name: multiply-data-by-10
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "original_input"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 * 10"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
          - name: multiply-data-by-10-again
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "multiply-data-by-10.output"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 * 10"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
                - name: dependencies
                  value: '["multiply-data-by-10"]'
            dependencies: [multiply-data-by-10]
          - name: rename-col1-to-colA
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "multiply-data-by-10-again.output"},
                    "parameters": {
                    "dataframe_column_names_list": ["colA", "col2"]}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_rename_columns
                - name: dependencies
                  value: '["multiply-data-by-10-again"]'
            dependencies: [multiply-data-by-10-again]
          - name: zip-orig-input-with-new
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {
                    "input_orig": "original_input",
                    "input_step1": "multiply-data-by-10.output",
                    "input_step2": "multiply-data-by-10-again.output",
                    "input_step3": "rename-col1-to-colA.output"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: join_zip_dataframes
                - name: dependencies
                  value: '["multiply-data-by-10", "multiply-data-by-10-again", "rename-col1-to-colA"]'
            dependencies: [
              multiply-data-by-10,
              multiply-data-by-10-again,
              rename-col1-to-colA
              ]
          - name: divide-10x-data-by-2
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "multiply-data-by-10.output"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "col1 / 2"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
                - name: dependencies
                  value: '["multiply-data-by-10"]'
            dependencies: [multiply-data-by-10]
"""


@pytest.fixture
def workflow_multi_nodes_with_template(workflow_multi_nodes):
    """
    Define a workflow which has two nodes which reference the input "simple.csv" DF.

    It also has two nodes which produce a "final" output which doesn't get passed to another node
    """
    return (
        workflow_multi_nodes
        + """
          - name: override-data-with-template-constant
            templateRef:
              name: eai-tools
              template: eai-tools
            arguments:
              parameters:
                - name: config
                  value: >-
                    {"input_sources": {"input": "divide-10x-data-by-2.output"},
                    "parameters": {
                    "dataframe_column_name": "col1",
                    "dataframe_formula": "{{metadata.global.test_value}}"}}
                - name: metadata
                  value: '{{workflow.parameters.metadata}}'
                - name: node_type
                  value: transform_apply_formula
                - name: dependencies
                  value: '["divide-10x-data-by-2"]'
            dependencies: [divide-10x-data-by-2]
    """
    )
