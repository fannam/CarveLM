"""Saved artifacts are pickle-free and loading them cannot import arbitrary code."""

from __future__ import annotations

import json

import pytest
import torch
from tests.fixtures.synthetic_models import SyntheticCausalLM, SyntheticConfig

from carve_lm._core.objects import import_trusted_class
from carve_lm._pruning.manifest import LEGACY_STATE_FILENAME, STATE_FILENAME
from carve_lm.llm.pruners import DepthLayerConfig, DepthLayerPruner

TRUST_TESTS = ("tests",)


def _saved_depth_result(tmp_path):
    torch.manual_seed(0)
    model = SyntheticCausalLM(SyntheticConfig())
    pruner = DepthLayerPruner(model, DepthLayerConfig(target_num_layers=1, keep_strategy="prefix"))
    result = pruner.run()
    pruner.save_pruned(tmp_path, result)
    return result


def _logits(model):
    return model(input_ids=torch.tensor([[0, 1, 2]]))["logits"]


def test_weights_are_saved_as_safetensors(tmp_path):
    _saved_depth_result(tmp_path)
    assert (tmp_path / STATE_FILENAME).exists()
    assert not (tmp_path / LEGACY_STATE_FILENAME).exists()
    assert not list(tmp_path.glob("*.pt"))


def test_manifest_naming_untrusted_module_is_rejected(tmp_path):
    _saved_depth_result(tmp_path)
    manifest_path = tmp_path / "llm_pruner_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_class_path"] = "os:system"
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="not trusted"):
        DepthLayerPruner.load_pruned(tmp_path, device="cpu")
    # Trusting the module still requires the name to be a model class.
    with pytest.raises(TypeError):
        DepthLayerPruner.load_pruned(tmp_path, device="cpu", trusted_modules=("os",))


def test_test_fixture_models_need_explicit_trust(tmp_path):
    _saved_depth_result(tmp_path)
    with pytest.raises(ValueError, match="trusted_modules"):
        DepthLayerPruner.load_pruned(tmp_path, device="cpu")


def test_legacy_torch_save_weights_still_load(tmp_path):
    result = _saved_depth_result(tmp_path)
    (tmp_path / STATE_FILENAME).unlink()
    torch.save(result.model.state_dict(), tmp_path / LEGACY_STATE_FILENAME)

    loaded = DepthLayerPruner.load_pruned(tmp_path, device="cpu", trusted_modules=TRUST_TESTS)
    torch.testing.assert_close(_logits(loaded.model), _logits(result.model))


def test_legacy_weights_file_with_pickled_code_is_refused(tmp_path):
    _saved_depth_result(tmp_path)
    (tmp_path / STATE_FILENAME).unlink()
    torch.save({"payload": print}, tmp_path / LEGACY_STATE_FILENAME)

    with pytest.raises(Exception, match="(?i)weights_only|unsupported global"):
        DepthLayerPruner.load_pruned(tmp_path, device="cpu", trusted_modules=TRUST_TESTS)


def test_import_trusted_class_prefix_matching():
    assert import_trusted_class("carve_lm.llm.pruners:DepthLayerPruner") is DepthLayerPruner
    with pytest.raises(ValueError):
        import_trusted_class("carve_lm_evil.payload:Thing")
    with pytest.raises(ValueError):
        import_trusted_class("transformersx:Thing")
