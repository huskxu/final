import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812


def _per_channel_scale(weight: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    max_val = weight.abs().max(dim=1, keepdim=True).values
    scale = max_val / 127.0
    return torch.clamp(scale, min=eps)


class W8A16Linear(nn.Module):
    """Weight-only int8 linear with fp16/bf16 activations (w8a16)."""

    def __init__(
        self,
        weight_int8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ):
        super().__init__()
        self.register_buffer("weight_int8", weight_int8)
        self.register_buffer("weight_scale", weight_scale)
        if bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "W8A16Linear":
        weight = linear.weight.detach()
        scale = _per_channel_scale(weight.float())
        weight_int8 = torch.clamp((weight / scale).round(), -127, 127).to(torch.int8)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(weight_int8, scale, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight_int8.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)
        bias = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


def replace_linear_w8a16(
    module: nn.Module,
    *,
    name_prefix: str = "",
    verbose: bool = False,
) -> int:
    """Recursively replace nn.Linear with W8A16Linear. Returns number replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        child_prefix = f"{name_prefix}{name}"
        if isinstance(child, nn.Linear):
            setattr(module, name, W8A16Linear.from_linear(child))
            replaced += 1
            if verbose:
                print(f"[W8A16] replaced {child_prefix}")
        else:
            replaced += replace_linear_w8a16(child, name_prefix=f"{child_prefix}.", verbose=verbose)
    return replaced


def replace_linear_bnb_int8(
    module: nn.Module,
    *,
    name_prefix: str = "",
    verbose: bool = False,
) -> int:
    """Recursively replace nn.Linear with bitsandbytes Linear8bitLt (int8 kernel)."""
    try:
        import bitsandbytes as bnb  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "bitsandbytes is required for int8 kernel quantization. "
            "Install with: pip install bitsandbytes"
        ) from exc

    replaced = 0
    for name, child in list(module.named_children()):
        child_prefix = f"{name_prefix}{name}"
        if isinstance(child, nn.Linear):
            int8_linear = bnb.nn.Linear8bitLt(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                has_fp16_weights=True,
            )
            int8_linear.weight = bnb.nn.Int8Params(
                child.weight.detach().to(dtype=torch.float16),
                requires_grad=False,
            )
            if child.bias is not None:
                int8_linear.bias = nn.Parameter(child.bias.detach().to(dtype=torch.float16))
            setattr(module, name, int8_linear)
            replaced += 1
            if verbose:
                print(f"[INT8] replaced {child_prefix}")
        else:
            replaced += replace_linear_bnb_int8(
                child, name_prefix=f"{child_prefix}.", verbose=verbose
            )
    return replaced
