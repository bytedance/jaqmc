# Work Stages

Work stages are the execution units within a <project:workflows.md>. Each stage encapsulates its own loop with, for example, optimizer, sampler, estimators, and writers. See <project:../guide/running-workflows.md> for how stages behave at runtime and <project:../extending/writing-workflows.md> for assembling stages with builders.

Stages are created through the **builder pattern**. ``VMCWorkStage.builder(run_config, wf, name="train")`` creates a training stage builder, and ``EvaluationWorkStage.builder(run_config, wf, name="evaluation")`` creates an evaluation stage builder. Calling the ``configure_*`` methods and ``build()`` produces the configured stage.

## VMC stage

```{eval-rst}
.. autoclass:: jaqmc.workflow.stage.VMCStageBuilder
   :members: configure_sample_plan, configure_estimators, configure_loss_grads, configure_writers, configure_optimizer, build

.. autoclass:: jaqmc.workflow.stage.SamplingStageBuilder
   :members:

.. autoclass:: jaqmc.workflow.stage.VMCWorkStage

.. autoclass:: jaqmc.workflow.stage.VMCWorkStageConfig
```

## Evaluation stage

```{eval-rst}
.. autoclass:: jaqmc.workflow.stage.EvalStageBuilder
   :members: configure_sample_plan, configure_estimators, configure_writers, build

.. autoclass:: jaqmc.workflow.stage.EvaluationWorkStage
   :members: write_digest

.. autoclass:: jaqmc.workflow.stage.EvaluationWorkStageConfig
```

## Base and state classes

```{eval-rst}
.. autoclass:: jaqmc.workflow.stage.RunContext
   :members:

.. autoclass:: jaqmc.workflow.stage.StageAbort
   :members:

.. autoclass:: jaqmc.workflow.stage.WorkStage
   :members:

.. autoclass:: jaqmc.workflow.stage.WorkStageConfig

.. autoclass:: jaqmc.workflow.stage.SamplingWorkStage
   :members:

.. autoclass:: jaqmc.workflow.stage.base.StageState
   :members:

.. autoclass:: jaqmc.workflow.stage.SamplingState
   :members:

.. autoclass:: jaqmc.workflow.stage.VMCState
   :members:
```
