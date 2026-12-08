# Workflows

Workflows orchestrate the full training or evaluation pipeline. A workflow composes one or more <project:stages.md>, such as a pretrain stage followed by a VMC training stage. See <project:../guide/running-workflows.md> for user-facing workflow execution and <project:../extending/writing-workflows.md> for authoring custom workflows.

Workflows are configurable dataclasses whose fields define the run. Concrete workflows subclass {class}`~jaqmc.workflow.VMCWorkflow` or {class}`~jaqmc.workflow.EvaluationWorkflow` and implement {meth}`~jaqmc.workflow.Workflow.build_runtime` to construct their stages.

```{eval-rst}
.. autoclass:: jaqmc.workflow.Workflow
   :members: from_config, to_yaml, initialize_runtime, build_runtime, run, prepare

.. autoclass:: jaqmc.workflow.VMCWorkflow
   :members: run, restore_checkpoint

.. autoclass:: jaqmc.workflow.EvaluationWorkflow
   :members: run
```

## Workflow configuration and helpers

```{eval-rst}
.. autoclass:: jaqmc.workflow.WorkflowConfig
.. autoclass:: jaqmc.workflow.evaluation.EvaluationWorkflowConfig
.. autoclass:: jaqmc.workflow.vmc.VMCTrainConfig
.. autoclass:: jaqmc.workflow.vmc.VMCPretrainConfig

.. autofunction:: jaqmc.workflow.init_batched_data
.. autofunction:: jaqmc.workflow.vmc.stage_writers
```
