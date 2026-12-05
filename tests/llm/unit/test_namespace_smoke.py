from __future__ import annotations

import importlib

import pytest
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig


def test_root_namespace_is_minimal_and_lazy():
    import carve_lm
    from carve_lm import __version__

    assert __version__
    assert carve_lm.llm is not None
    assert carve_lm.vlm is not None
    with pytest.raises(AttributeError):
        _ = carve_lm.estimators


def test_llm_public_namespaces_smoke_import():
    from carve_lm import __version__
    from carve_lm.llm.adapters import BaseModelAdapter
    from carve_lm.llm.auto_model import PrunedAutoModelForCausalLM
    from carve_lm.llm.core import ESTIMATOR_REGISTRY
    from carve_lm.llm.distillation import (
        HybridDistiller,
        HybridOTDistiller,
        LogitsDistiller,
        OTConfig,
        create_distillation_dataloader,
    )
    from carve_lm.llm.estimators import ActivationEstimator, create_estimator
    from carve_lm.llm.evaluation import LLMMeasurer
    from carve_lm.llm.pruners import WidthGroupConfig, WidthPruner

    assert __version__
    assert BaseModelAdapter is not None
    assert PrunedAutoModelForCausalLM is not None
    assert ESTIMATOR_REGISTRY is not None
    assert create_estimator is not None
    assert ActivationEstimator is not None
    assert WidthPruner is not None
    assert WidthGroupConfig is not None
    assert HybridDistiller is not None
    assert HybridOTDistiller is not None
    assert LogitsDistiller is not None
    assert OTConfig is not None
    assert create_distillation_dataloader is not None
    assert LLMMeasurer is not None


def test_vlm_public_namespaces_smoke_import():
    from carve_lm.vlm.components.language.adapters import BaseModelAdapter, resolve_model_adapter
    from carve_lm.vlm.components.language.estimators import ActivationEstimator
    from carve_lm.vlm.components.language.pruners import WidthGroupConfig, WidthPruner
    from carve_lm.vlm.components.merger.estimators import available_estimators as available_merger_estimators
    from carve_lm.vlm.components.merger.pruners import available_pruners as available_merger_pruners
    from carve_lm.vlm.components.vision.estimators import available_estimators as available_vision_estimators
    from carve_lm.vlm.components.vision.pruners import available_pruners as available_vision_pruners
    from carve_lm.vlm.distillation import (
        HybridDistiller,
        HybridOTDistiller,
        LogitsDistiller,
        OTConfig,
        create_distillation_dataloader,
    )
    from carve_lm.vlm.evaluation import VLMMeasurer

    assert BaseModelAdapter is not None
    assert resolve_model_adapter is not None
    assert ActivationEstimator is not None
    assert WidthPruner is not None
    assert WidthGroupConfig is not None
    assert HybridDistiller is not None
    assert HybridOTDistiller is not None
    assert LogitsDistiller is not None
    assert OTConfig is not None
    assert create_distillation_dataloader is not None
    assert VLMMeasurer is not None
    assert available_vision_estimators() == (
        "activation.element",
        "magnitude.element",
        "random.element",
        "similarity.block",
        "similarity.layer",
    )
    assert available_vision_pruners() == ("depth.layer", "width", "width.channel")
    assert available_merger_estimators() == (
        "activation.element",
        "magnitude.element",
        "random.element",
    )
    assert available_merger_pruners() == ("width", "width.bridge")


def test_old_root_pruning_imports_are_removed():
    for module_name in (
        "carve_lm.adapters",
        "carve_lm.core",
        "carve_lm.distillation",
        "carve_lm.estimators",
        "carve_lm.evaluation",
        "carve_lm.pruners",
        "carve_lm.vlm.adapters",
        "carve_lm.vlm.core",
        "carve_lm.vlm.estimators",
        "carve_lm.vlm.language",
        "carve_lm.vlm.merger",
        "carve_lm.vlm.pruners",
        "carve_lm.vlm.vision",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module_name)


def test_llm_canonical_registry_names_are_listed_by_default():
    from carve_lm.llm.estimators import available_estimators
    from carve_lm.llm.pruners import available_pruners

    assert available_estimators() == (
        "activation.element",
        "magnitude.channel",
        "magnitude.element",
        "magnitude.group",
        "perplexity.block",
        "perplexity.layer",
        "random.group",
        "similarity.block",
        "similarity.layer",
        "taylor.group",
    )
    assert "element.activation" not in available_estimators()
    assert "element" not in available_pruners()
    assert available_pruners() == (
        "component",
        "depth.block",
        "depth.layer",
        "width",
        "width.channel",
        "width.group",
    )


def test_legacy_registry_aliases_are_removed():
    from carve_lm.llm.estimators import create_estimator
    from carve_lm.llm.pruners import create_pruner

    model = SyntheticCausalLM(SyntheticConfig())

    with pytest.raises(KeyError, match="element.weight_magnitude"):
        create_estimator("element.weight_magnitude", model, device="cpu")
    with pytest.raises(KeyError, match="Available"):
        create_pruner("element", model, device="cpu")


@pytest.mark.parametrize(
    "module_name",
    [
        "carve_lm.llm.pruners.structured",
        "carve_lm.llm.pruners._engine",
        "carve_lm.llm.estimators._base",
        "carve_lm.llm.adapters.base",
        "carve_lm.llm.distillation.teacher_correction",
        "carve_lm.vlm.components.language.pruners._engine",
        "carve_lm.vlm.components.language.estimators._base",
    ],
)
def test_removed_compat_modules_are_gone(module_name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


def test_llm_and_vlm_language_share_one_implementation():
    from carve_lm.llm import adapters as llm_adapters
    from carve_lm.llm import estimators as llm_estimators
    from carve_lm.llm import pruners as llm_pruners
    from carve_lm.vlm.components.language import adapters as vlm_adapters
    from carve_lm.vlm.components.language import estimators as vlm_estimators
    from carve_lm.vlm.components.language import pruners as vlm_pruners

    assert llm_adapters.resolve_model_adapter is vlm_adapters.resolve_model_adapter
    assert llm_estimators.MagnitudeEstimator is vlm_estimators.MagnitudeEstimator
    assert llm_pruners.WidthPruner is vlm_pruners.WidthPruner
    assert issubclass(vlm_pruners.WidthGroupPruner, llm_pruners.WidthGroupPruner)
    assert vlm_pruners.WidthGroupPruner._manifest_filename == "vlm_pruner_manifest.json"
    assert llm_pruners.WidthGroupPruner._manifest_filename == "llm_pruner_manifest.json"


def test_llm_supervised_finetuner_namespace_smoke_import():
    pytest.importorskip("accelerate")

    from carve_lm.llm.finetuning import LoRAFineTuner, SupervisedFineTuner

    assert LoRAFineTuner is not None
    assert SupervisedFineTuner is not None


def test_vlm_supervised_finetuner_namespace_smoke_import():
    pytest.importorskip("accelerate")

    from carve_lm.vlm.finetuning import LoRAFineTuner, SupervisedFineTuner

    assert LoRAFineTuner is not None
    assert SupervisedFineTuner is not None
