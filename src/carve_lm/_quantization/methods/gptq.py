from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
import torch.nn as nn

from ..config import GPTQConfig, QuantGranularity, QuantScheme
from ..functional import _get_qmin_qmax, quantize_asymmetric, quantize_symmetric
from ..modules import QuantizedLinear

logger = logging.getLogger(__name__)


_MAX_DAMPING_RETRIES = 3


def _row_grid(
    w: torch.Tensor,
    bits: int,
    scheme: QuantScheme,
    granularity: QuantGranularity,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Scale (and zero point) for the columns in ``w``, broadcastable to ``(out, 1)``."""
    if scheme == QuantScheme.SYMMETRIC:
        _, scale = quantize_symmetric(w, bits=bits, granularity=granularity, dim=0)
        zero = None
    else:
        _, scale, zero = quantize_asymmetric(w, bits=bits, granularity=granularity, dim=0)
        zero = zero.float().expand(w.shape[0], 1) if zero.ndim == 0 else zero.float().reshape(-1, 1)
    scale = scale.float().expand(w.shape[0], 1) if scale.ndim == 0 else scale.float().reshape(-1, 1)
    return scale, zero


def _quantize_column(
    w: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor | None,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one column (shape ``(out,)``) onto a fixed grid; returns (q, dequantized)."""
    scale = scale.squeeze(1)
    if zero is None:
        q = torch.clamp(torch.round(w / scale), qmin, qmax)
        return q, q * scale
    zero = zero.squeeze(1)
    q = torch.clamp(torch.round(w / scale) + zero, qmin, qmax)
    return q, (q - zero) * scale


def _inverse_hessian_cholesky(H: torch.Tensor, damp_percent: float) -> torch.Tensor:
    """Upper Cholesky factor of ``H^-1`` with dampening; retries with 10x more damping on failure."""
    eye = torch.eye(H.shape[0], device=H.device, dtype=H.dtype)
    mean_diag = torch.mean(torch.diag(H))
    damp = damp_percent
    for attempt in range(_MAX_DAMPING_RETRIES + 1):
        try:
            L = torch.linalg.cholesky(H + damp * mean_diag * eye)
            H_inv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(H_inv, upper=True)
        except torch.linalg.LinAlgError:
            if attempt == _MAX_DAMPING_RETRIES:
                raise RuntimeError(
                    f"GPTQ: Hessian is not positive definite even with damp_percent={damp:.4g}. "
                    "Use more calibration data or a larger damp_percent."
                ) from None
            logger.warning("GPTQ: Cholesky failed with damp_percent=%.4g; retrying with %.4g.", damp, damp * 10)
            damp *= 10
    raise AssertionError("unreachable")


class GPTQQuantizer:
    """
    GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
    (Frantar et al., 2022).

    Quantizes each linear layer one column at a time. After each column, its
    rounding error is spread over the not-yet-quantized columns using the
    Cholesky factor of the inverse input Hessian (Optimal Brain Surgeon update),
    with lazy batched updates every ``block_size`` columns.
    """

    def __init__(self, config: GPTQConfig | None = None):
        self.config = config or GPTQConfig()

    @torch.no_grad()
    def quantize_layer(
        self,
        linear: nn.Linear,
        inputs: list[torch.Tensor],
        config: GPTQConfig | None = None,
    ) -> QuantizedLinear:
        """
        Quantize a single linear layer using Hessian-based error compensation.
        inputs: list of activation tensors [batch_size, seq_len, in_features] or [..., in_features].
        """
        cfg = config or self.config
        scheme = QuantScheme(cfg.scheme)
        granularity = QuantGranularity(cfg.granularity)
        if cfg.act_order and granularity == QuantGranularity.PER_GROUP:
            raise ValueError("GPTQ act_order is not supported with per_group granularity.")

        W = linear.weight.data.clone().float()
        out_features, in_features = W.shape
        device = W.device

        H = torch.zeros((in_features, in_features), device=device, dtype=torch.float32)
        total_samples = 0
        for inp in inputs:
            inp_flat = inp.reshape(-1, in_features).float().to(device)
            H += inp_flat.t().matmul(inp_flat)
            total_samples += inp_flat.shape[0]
        if total_samples == 0:
            raise ValueError("GPTQ needs at least one calibration activation for every quantized layer.")
        H /= float(total_samples)

        # Inputs that are always zero carry no information: fix their weights to zero.
        dead = torch.diag(H) == 0
        H[dead, dead] = 1.0
        W[:, dead] = 0.0

        perm = None
        if cfg.act_order:
            perm = torch.argsort(torch.diag(H), descending=True)
            W = W[:, perm]
            H = H[perm][:, perm]

        Hinv = _inverse_hessian_cholesky(H, cfg.damp_percent)

        qmin, qmax = _get_qmin_qmax(cfg.bits, symmetric=scheme == QuantScheme.SYMMETRIC)
        group_size = cfg.group_size if granularity == QuantGranularity.PER_GROUP else None
        if group_size is None:
            scale, zero = _row_grid(W, cfg.bits, scheme, granularity)
            group_scales, group_zeros = [scale], [zero]
        else:
            group_scales, group_zeros = [], []

        Q = torch.zeros_like(W)
        block_size = max(1, min(cfg.block_size, in_features))
        for start in range(0, in_features, block_size):
            end = min(start + block_size, in_features)
            W_block = W[:, start:end].clone()
            Q_block = torch.zeros_like(W_block)
            Err_block = torch.zeros_like(W_block)
            Hinv_block = Hinv[start:end, start:end]

            for i in range(end - start):
                col = start + i
                if group_size is not None and col % group_size == 0:
                    # Group grid comes from the error-updated weights, as in the reference implementation.
                    group_w = torch.cat([W_block[:, i:], W[:, end:]], dim=1)[:, :group_size]
                    scale, zero = _row_grid(group_w, cfg.bits, scheme, QuantGranularity.PER_CHANNEL)
                    group_scales.append(scale)
                    group_zeros.append(zero)

                w = W_block[:, i]
                q, dq = _quantize_column(w, scale, zero, qmin, qmax)
                Q_block[:, i] = q
                err = (w - dq) / Hinv_block[i, i]
                W_block[:, i:] -= err.unsqueeze(1).matmul(Hinv_block[i, i:].unsqueeze(0))
                Err_block[:, i] = err

            Q[:, start:end] = Q_block
            W[:, end:] -= Err_block.matmul(Hinv[start:end, end:])

        if perm is not None:
            Q = Q[:, torch.argsort(perm)]

        if group_size is None:
            scales = group_scales[0]
            zeros = group_zeros[0]
            if granularity == QuantGranularity.PER_TENSOR:
                scales = scales[:1, 0]
                zeros = zeros[:1, 0] if zeros is not None else None
        else:
            scales = torch.cat(group_scales, dim=1)
            zeros = torch.cat(group_zeros, dim=1) if scheme == QuantScheme.ASYMMETRIC else None

        layer = QuantizedLinear(
            in_features=in_features,
            out_features=out_features,
            bias=linear.bias is not None,
            bits=cfg.bits,
            scheme=scheme,
            granularity=granularity,
            group_size=cfg.group_size,
            act_bits=cfg.act_bits,
            pack_weights=cfg.pack_weights,
            device=device,
            dtype=linear.weight.dtype,
        )
        q_dtype = torch.int8 if scheme == QuantScheme.SYMMETRIC else torch.uint8
        layer.set_quantized_state(Q.to(q_dtype), scales, zeros)
        if linear.bias is not None:
            layer.bias.copy_(linear.bias.data)
        return layer

    def quantize_model(
        self,
        model: nn.Module,
        dataloader: Iterator[Any] | Sequence[Any],
        num_batches: int = 16,
        forward_fn: Callable[[nn.Module, Any], Any] | None = None,
        config: GPTQConfig | None = None,
        inplace: bool = True,
    ) -> nn.Module:
        """
        Run GPTQ layer-by-layer quantization over the model with calibration samples.
        """
        cfg = config or self.config
        target_model = model if inplace else copy_model(model)
        targets = tuple(cfg.target_modules or ())
        excludes = tuple(cfg.exclude_modules or ())

        # Collect layer inputs
        layer_inputs: dict[str, list[torch.Tensor]] = {}
        hooks = []

        def get_hook(name: str):
            def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: Any):
                if name not in layer_inputs:
                    layer_inputs[name] = []
                if len(layer_inputs[name]) < num_batches:
                    layer_inputs[name].append(input[0].detach().cpu())

            return hook

        for name, module in target_model.named_modules():
            if isinstance(module, nn.Linear):
                if any(ex in name for ex in excludes):
                    continue
                if targets and not any(t in name for t in targets):
                    continue
                hooks.append(module.register_forward_hook(get_hook(name)))

        batches_processed = 0
        with torch.no_grad():
            for batch in dataloader:
                if forward_fn is not None:
                    forward_fn(target_model, batch)
                elif isinstance(batch, dict):
                    target_model(**batch)
                elif isinstance(batch, (list, tuple)):
                    target_model(*batch)
                else:
                    target_model(batch)

                batches_processed += 1
                if batches_processed >= num_batches:
                    break

        for hook in hooks:
            hook.remove()

        # Quantize layers
        for name, module in list(target_model.named_modules()):
            if isinstance(module, nn.Linear) and name in layer_inputs:
                inputs = layer_inputs[name]
                quantized_layer = self.quantize_layer(module, inputs, cfg)
                parent_name, child_name = name.rsplit(".", 1) if "." in name else ("", name)
                parent = target_model.get_submodule(parent_name) if parent_name else target_model
                setattr(parent, child_name, quantized_layer)

        logger.info("GPTQ Quantization complete.")
        return target_model


def copy_model(model: nn.Module) -> nn.Module:
    import copy

    return copy.deepcopy(model)
