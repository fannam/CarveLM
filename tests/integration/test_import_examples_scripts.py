from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "examples.pruning.basic_usage",
        "examples.structured.llm_pruner_usage",
        "examples.evaluation.measure_latency",
        "scripts.recovery.finetune",
        "scripts.recovery.supervised_finetune_accelerate",
        "scripts.validation.validate_real_qwen_vlm",
    ],
)
def test_examples_and_recovery_scripts_import_without_side_effects(module_name):
    module = importlib.import_module(module_name)
    assert module is not None


def test_finetune_presets_and_overrides():
    from scripts.recovery.finetune import parse_args

    cfg = parse_args(["--preset", "llama", "--num-epochs", "1", "--learning-rate", "1e-5"])
    assert cfg.model_name == "TheGardener/Llama-0.93B-mlp"
    assert (cfg.num_epochs, cfg.learning_rate, cfg.seed) == (1, 1e-5, 21)
    assert parse_args(["--preset", "qwen"]).warmup_steps == 100
