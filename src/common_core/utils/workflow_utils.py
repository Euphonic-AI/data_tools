"""Utilities for parsing, validating and working with Euphonic Workflows."""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator
import yaml

# TODO: Create Unified Workflow class


class TemplateRef(BaseModel):
    """Template section of workflow task."""

    name: str
    template: str

    @field_validator("name")
    def validate_name(cls, name: str) -> str:
        """Validate the name of the template."""
        valid_names = ["eai-views", "eai-tools"]
        if name not in valid_names:
            raise ValueError(f"Invalid name: {name}. Must be one of {valid_names}.")
        return name

    @field_validator("template")
    def validate_template(cls, template: str, values: ValidationInfo) -> str:
        """Validate the template type based on the name."""
        _eai_views_template_types = ["eai-report", "eai-debug", "eai-card"]
        name = values.data.get("name")
        if name == "eai-tools" and template != "eai-tools":
            raise ValueError("If name is 'eai-tools', template must be 'eai-tools'.")
        elif name == "eai-views" and template not in _eai_views_template_types:
            raise ValueError(
                f"If name is 'eai-views', template must be one of '{_eai_views_template_types}'."
            )
        return template


class Parameter(BaseModel):
    """An individual parameter for a workflow task."""

    name: str
    value: Any


class TaskArgument(BaseModel):
    """Task arguments. Holds parameters for the task."""

    parameters: List[Parameter]


class WorkflowTask(BaseModel):
    """Workflow task."""

    name: str
    templateRef: TemplateRef
    arguments: Optional[TaskArgument] = None
    dependencies: Optional[List[str]] = []

    @field_validator("arguments")
    def validate_arguments(
        cls, arguments: Optional[TaskArgument], values: ValidationInfo
    ) -> Optional[TaskArgument]:
        """Validate the arguments for the task, and check for a node_type parameter."""
        templateRef = values.data.get("templateRef")
        if not templateRef:
            raise ValueError("Unable to get templateRef")
        template = templateRef.template
        if not arguments or template == "eai-debug":
            return arguments
        if arguments is None or not any(
            param.name == "node_type" and param.value for param in arguments.parameters
        ):
            raise ValueError(
                "Must contain exactly one parameter with name 'node_type' and a non-empty value."
            )
        return arguments


class DAG(BaseModel):
    """Directed Acyclic Graph section which contains a list of workflow tasks."""

    tasks: List[WorkflowTask]


class ImagePullSecret(BaseModel):
    """Image pull secret section."""

    name: str


class VolumeClaimTemplate(BaseModel):
    """Volume claim section."""

    metadata: dict
    spec: dict


class Template(BaseModel):
    """Workflow template."""

    name: str
    dag: Optional[DAG] = None
    steps: Optional[List[List[Dict[str, Any]]]] = None


class SpecArguments(BaseModel):
    """Arguments section of the workflow spec."""

    parameters: List[Parameter]


class WorkflowSpec(BaseModel):
    """Workflow specification."""

    entrypoint: str
    arguments: Optional[SpecArguments] = None
    onExit: Optional[str] = None
    imagePullSecrets: Optional[List[ImagePullSecret]] = None
    volumeClaimTemplates: Optional[List[VolumeClaimTemplate]] = None
    templates: List[Template]


class Metadata(BaseModel):
    """Workflow metadata. Either name or generateName must be provided."""

    name: Optional[str] = None
    generateName: Optional[str] = None

    @model_validator(mode="after")
    def check_name_or_generate_name(self) -> "Metadata":
        """Validate that at least one of name or generateName is provided."""
        if not self.name and not self.generateName:
            raise ValueError("Either 'name' or 'generateName' must be provided")
        return self


class Workflow(BaseModel):
    """Euphonic Workflow."""

    apiVersion: str
    kind: str
    metadata: Metadata
    spec: WorkflowSpec

    def get_output_node_names(self) -> list[str]:
        """
        Identify output nodes from the workflow definition.

        An output node is defined as a task within the entrypoint DAG
        that is not a dependency for any other task in that DAG.
        """
        if not self.spec:
            return []

        entrypoint_template_name = self.spec.entrypoint
        dag_template = None

        if entrypoint_template_name:
            for t in self.spec.templates:
                if t.name == entrypoint_template_name and t.dag:
                    dag_template = t
                    break
        else:  # Fallback: find the first template with a DAG
            for t in self.spec.templates:
                if t.dag:
                    dag_template = t
                    break

        if not dag_template or not dag_template.dag or not dag_template.dag.tasks:
            # No DAG or no tasks in the DAG
            return []

        dag_tasks = dag_template.dag.tasks
        defined_task_names = {task.name for task in dag_tasks if task.name}

        dependency_references = set()
        for task in dag_tasks:
            if task.dependencies:
                for dep in task.dependencies:
                    # Ensure dependency names are valid task names before adding
                    if dep in defined_task_names:
                        dependency_references.add(dep)

        output_nodes = [
            name for name in defined_task_names if name not in dependency_references
        ]
        return output_nodes


def load_workflow_file(filepath: Union[str, Path]) -> Workflow:
    """Load workflow from JSON or YAML file."""
    filepath = Path(filepath)
    with open(filepath, "r") as f:
        if filepath.suffix == ".json":
            data = json.load(f)
        elif filepath.suffix in (".yaml", ".yml"):
            data = yaml.safe_load(f)
        else:
            raise ValueError(
                "Unsupported file format. Only .json and .yaml are supported."
            )
    return Workflow(**data)


def load_workflow_string(content: str, format: str = "yaml") -> Workflow:
    """Load workflow from string content."""
    if format == "json":
        data = json.loads(content)
    elif format == "yaml":
        data = yaml.safe_load(content)
    else:
        raise ValueError("Unsupported format. Use 'json' or 'yaml'")
    return Workflow(**data)
