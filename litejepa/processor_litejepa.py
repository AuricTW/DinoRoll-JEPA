#!/usr/bin/env python
from typing import Any

import torch

from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)

from ..tinyflow.processor_tinyflow import TinyflowTaskToIndexStep
from .configuration_litejepa import LiteJEPAConfig


def make_litejepa_pre_post_processors(
    config: LiteJEPAConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    dataset_meta=None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    if dataset_meta is not None:
        task_to_index = {str(name): int(row.task_index) for name, row in dataset_meta.tasks.iterrows()}
        config.task_to_index = task_to_index
    elif config.task_to_index is not None:
        task_to_index = config.task_to_index
    else:
        task_to_index = {}

    steps = make_default_policy_processor_steps(config, dataset_stats, normalizer_device=config.device)
    input_steps = [
        steps.rename_observations,
        steps.add_batch_dim,
        TinyflowTaskToIndexStep(task_to_index=task_to_index),
        steps.to_device,
        steps.normalize,
    ]
    output_steps = [steps.unnormalize, steps.to_cpu]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
