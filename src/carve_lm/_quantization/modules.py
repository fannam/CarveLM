from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import QuantConfig, QuantGranularity, QuantScheme
from .functional import (
    dequantize_asymmetric,
    dequantize_symmetric,
    dynamic_quantize_activation,
    pack_int4,
    quantize_asymmetric,
    quantize_symmetric,
    unpack_int4,
)

# torch._int_mm needs more than 16 rows; smaller batches (e.g. decoding) are padded up to this.
_INT_MM_MIN_ROWS = 17


class QuantizedLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear holding quantized weights (INT8 / INT4 packed).
    Supports symmetric/asymmetric quantization across per-channel, per-group, and per-tensor granularities.

    Two forward kernels exist (see :attr:`kernel`):

    * ``"int8_mm"``: real integer matmul through ``torch._int_mm``. Used for
      symmetric W8A8 (``bits=8, act_bits=8``) per-channel/per-tensor layers on
      CUDA whose feature sizes are multiples of 8.
    * ``"simulated"``: everything else. The weight is dequantized to the
      activation dtype and a regular float matmul runs. This saves storage, not
      compute; it is usually *slower* than the original ``nn.Linear``. Set
      :attr:`cache_dequantized` (or call :func:`set_dequantized_cache`) to keep one
      dequantized copy around for repeated inference.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        bits: int = 8,
        scheme: str | QuantScheme = QuantScheme.SYMMETRIC,
        granularity: str | QuantGranularity = QuantGranularity.PER_CHANNEL,
        group_size: int | None = 128,
        act_bits: int | None = None,
        pack_weights: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.scheme = QuantScheme(scheme)
        self.granularity = QuantGranularity(granularity)
        self.group_size = group_size
        self.act_bits = act_bits
        self.pack_weights = pack_weights and (bits == 4)
        self.weight_shape = (out_features, in_features)

        # Allocate buffers for quantized weights and scales
        if self.pack_weights:
            packed_in_features = (in_features + 1) // 2
            qweight_tensor = torch.zeros((out_features, packed_in_features), dtype=torch.uint8, device=device)
        else:
            qweight_tensor = torch.zeros(
                (out_features, in_features),
                dtype=torch.int8 if self.scheme == QuantScheme.SYMMETRIC else torch.uint8,
                device=device,
            )
        self.register_buffer("qweight", qweight_tensor)

        # Scale buffer shape
        if self.granularity == QuantGranularity.PER_TENSOR:
            scales_shape = (1,)
        elif self.granularity == QuantGranularity.PER_CHANNEL:
            scales_shape = (out_features, 1)
        elif self.granularity == QuantGranularity.PER_GROUP:
            num_groups = (in_features + group_size - 1) // group_size
            scales_shape = (out_features, num_groups)
        else:
            raise ValueError(f"Unknown granularity: {self.granularity}")

        self.register_buffer("scales", torch.ones(scales_shape, dtype=dtype, device=device))

        # Per-input-channel scale applied to activations before the matmul.
        # Used by AWQ/SmoothQuant to compensate for the channel-wise weight
        # scaling they apply before quantization: y = (x / input_scale) @ (W * input_scale)_quant^T.
        # Defaults to ones (no-op) for methods that don't use it (RTN, GPTQ).
        self.register_buffer("input_scale", torch.ones(in_features, dtype=dtype, device=device))

        if self.scheme == QuantScheme.ASYMMETRIC:
            self.register_buffer(
                "zero_points",
                torch.zeros(
                    scales_shape,
                    dtype=torch.uint8,
                    device=device,
                ),
            )
        else:
            self.zero_points = None

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

        self.cache_dequantized = False
        self._dequantized_cache: torch.Tensor | None = None

    @classmethod
    def from_float(
        cls,
        linear: nn.Linear,
        config: QuantConfig,
        input_scale: torch.Tensor | None = None,
    ) -> "QuantizedLinear":
        """
        Construct a QuantizedLinear layer from a float nn.Linear layer and QuantConfig.

        `input_scale`, if provided, is the per-input-channel scale that `linear.weight`
        was already multiplied by (e.g. by AWQ/SmoothQuant) prior to calling this method.
        It is stored so `forward` can divide incoming activations by it, keeping the
        layer's output mathematically equivalent to the original unscaled linear.
        """
        has_bias = linear.bias is not None
        device = linear.weight.device
        dtype = linear.weight.dtype

        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=has_bias,
            bits=config.bits,
            scheme=config.scheme,
            granularity=config.granularity,
            group_size=config.group_size,
            act_bits=config.act_bits,
            pack_weights=config.pack_weights,
            device=device,
            dtype=dtype,
        )

        with torch.no_grad():
            w = linear.weight.data
            if layer.scheme == QuantScheme.SYMMETRIC:
                q, scales = quantize_symmetric(
                    w,
                    bits=layer.bits,
                    granularity=layer.granularity,
                    dim=0,
                    group_size=layer.group_size,
                )
                zp = None
            else:
                q, scales, zp = quantize_asymmetric(
                    w,
                    bits=layer.bits,
                    granularity=layer.granularity,
                    dim=0,
                    group_size=layer.group_size,
                )
            layer.set_quantized_state(q, scales, zp)

            if has_bias:
                layer.bias.copy_(linear.bias.data)

            if input_scale is not None:
                layer.input_scale.copy_(input_scale.to(dtype=layer.input_scale.dtype, device=layer.input_scale.device))

        return layer

    @torch.no_grad()
    def set_quantized_state(
        self,
        q: torch.Tensor,
        scales: torch.Tensor,
        zero_points: torch.Tensor | None = None,
    ) -> None:
        """Store already-quantized integer weights (unpacked, shape ``(out, in)``) and their scales.

        Used by algorithms such as GPTQ that pick the integer grid themselves, so
        the layer keeps exactly those values instead of re-quantizing.
        """
        if tuple(q.shape) != self.weight_shape:
            raise ValueError(f"q must have shape {self.weight_shape}, got {tuple(q.shape)}")
        self._dequantized_cache = None
        if self.pack_weights:
            self.qweight.copy_(pack_int4(q))
        else:
            self.qweight.copy_(q.to(self.qweight.dtype))
        self.scales.copy_(scales.reshape(self.scales.shape).to(self.scales.dtype))
        if self.zero_points is not None:
            if zero_points is None:
                raise ValueError("zero_points are required for asymmetric quantization.")
            self.zero_points.copy_(zero_points.reshape(self.zero_points.shape).to(self.zero_points.dtype))

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """
        Dequantize stored integer weights to float tensor of shape (out_features, in_features).
        """
        target_dtype = dtype or self.scales.dtype

        if self.pack_weights:
            signed = self.scheme == QuantScheme.SYMMETRIC
            q = unpack_int4(self.qweight, self.weight_shape, signed=signed)
        else:
            q = self.qweight

        if self.scheme == QuantScheme.SYMMETRIC:
            return dequantize_symmetric(
                q,
                self.scales,
                granularity=self.granularity,
                dim=0,
                group_size=self.group_size,
                dtype=target_dtype,
            )
        else:
            return dequantize_asymmetric(
                q,
                self.scales,
                self.zero_points,
                granularity=self.granularity,
                dim=0,
                group_size=self.group_size,
                dtype=target_dtype,
            )

    def to_float(self) -> nn.Linear:
        """
        Convert back to standard float nn.Linear layer.
        """
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.qweight.device,
            dtype=self.scales.dtype,
        )
        with torch.no_grad():
            w = self.dequantize_weight()
            w = w / self.input_scale.to(dtype=w.dtype, device=w.device)
            linear.weight.copy_(w)
            if self.bias is not None:
                linear.bias.copy_(self.bias)
        return linear

    @property
    def supports_int8_mm(self) -> bool:
        """Whether this layer's format can use the integer matmul kernel (on CUDA)."""
        return (
            self.bits == 8
            and self.act_bits == 8
            and self.scheme == QuantScheme.SYMMETRIC
            and self.granularity in (QuantGranularity.PER_CHANNEL, QuantGranularity.PER_TENSOR)
            and not self.pack_weights
            and self.in_features % 8 == 0
            and self.out_features % 8 == 0
        )

    @property
    def kernel(self) -> str:
        """``"int8_mm"`` if forward runs an integer matmul, otherwise ``"simulated"``."""
        return "int8_mm" if self.supports_int8_mm and self.qweight.is_cuda else "simulated"

    def _load_from_state_dict(self, *args, **kwargs):
        self._dequantized_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def _weight_for(self, x: torch.Tensor) -> torch.Tensor:
        if not self.cache_dequantized:
            self._dequantized_cache = None
            return self.dequantize_weight(dtype=x.dtype)
        cached = self._dequantized_cache
        if cached is None or cached.dtype != x.dtype or cached.device != self.qweight.device:
            cached = self.dequantize_weight(dtype=x.dtype)
            self._dequantized_cache = cached
        return cached

    def _forward_int8_mm(self, x: torch.Tensor) -> torch.Tensor:
        """Symmetric per-token INT8 activations x per-channel INT8 weights via ``torch._int_mm``.

        Same arithmetic as the simulated W8A8 path (identical integer values), but
        the matmul runs in int32. In eager mode the elementwise quantize/rescale
        passes cost about as much as the matmul saves; wrap the model in
        ``torch.compile`` to fuse them.
        """
        leading_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        x_scale = x2d.abs().amax(dim=-1, keepdim=True).float().clamp_(min=1e-8).div_(127.0)
        x_q = (x2d.float() / x_scale).round_().clamp_(-127, 127).to(torch.int8)
        rows = x_q.shape[0]
        if rows < _INT_MM_MIN_ROWS:
            x_q = torch.cat([x_q, x_q.new_zeros(_INT_MM_MIN_ROWS - rows, self.in_features)])
        # qweight is (out, in) row-major; its transpose view is the layout cuBLASLt wants.
        acc = torch._int_mm(x_q, self.qweight.t())[:rows]
        out = (acc * x_scale).mul_(self.scales.reshape(1, -1).float()).to(x.dtype)
        if self.bias is not None:
            out = out + self.bias.to(x.dtype)
        return out.reshape(*leading_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / self.input_scale.to(dtype=x.dtype)
        if self.kernel == "int8_mm":
            return self._forward_int8_mm(x)

        if self.act_bits is not None:
            # Simulated dynamic activation quantization (e.g. W8A8 off CUDA).
            x_q, x_scale = dynamic_quantize_activation(
                x,
                bits=self.act_bits,
                per_token=True,
                symmetric=True,
            )
            x = x_q.to(x.dtype) * x_scale.to(x.dtype)

        return F.linear(x, self._weight_for(x), self.bias)

    def extra_repr(self) -> str:
        s = f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}"
        s += f", scheme={self.scheme.value}, granularity={self.granularity.value}"
        if self.granularity == QuantGranularity.PER_GROUP:
            s += f", group_size={self.group_size}"
        if self.act_bits:
            s += f", act_bits={self.act_bits}"
        if self.pack_weights:
            s += ", packed=True"
        if self.bias is None:
            s += ", bias=False"
        s += f", kernel={self.kernel}"
        return s


def set_dequantized_cache(model: nn.Module, enabled: bool = True) -> int:
    """Turn the dequantized-weight cache on or off for every simulated ``QuantizedLinear``.

    With the cache on, each layer keeps one float copy of its weight, trading the
    memory saving of quantization for faster repeated forwards. Returns the
    number of layers changed.
    """
    count = 0
    for module in model.modules():
        if isinstance(module, QuantizedLinear):
            module.cache_dequantized = enabled
            if not enabled:
                module._dequantized_cache = None
            count += 1
    return count
