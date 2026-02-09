import math
from typing import Iterable, Optional

import numpy as np

try:
    from torch._dynamo import disable as _dynamo_disable
except Exception:  # pragma: no cover - fallback when dynamo is unavailable
    def _dynamo_disable(fn):
        return fn
import torch


def mutual_information(attn: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Compute mutual information between text queries and visual keys.
    """
    num_text, _ = attn.shape
    px = 1.0 / num_text
    p_xy = px * attn
    p_y = p_xy.sum(dim=0, keepdim=True)
    ratio = p_xy / (px * p_y + eps)
    return torch.sum(p_xy * torch.log2(torch.clamp(ratio, eps, None)))


def calculate_dynamic_k(mi_value: float, k0: float = 0.4, gamma: float = 0.2) -> float:
    """
    Compute dynamic k based on mutual information.
    """
    return max((mi_value * (-gamma)) + k0, 0.0)


@_dynamo_disable
def generate_keep_percent_abs(
    pruning_loc: Iterable[int],
    v_token_num: int,
    seq_len: int,
    target_token_num: Optional[int] = None,
    x0: float = 14.9,
    dynamic_k: float = 0.4,
    ori_token_num: Optional[int] = None,
    token_num_sum: Optional[int] = None,
) -> list[float]:
    """
    Generate layer-wise keep percents using a logistic schedule.
    Backward-compatible with the legacy `token_num_sum` argument.
    """
    if target_token_num is None and token_num_sum is not None:
        target_token_num = int(token_num_sum)
    if target_token_num is None:
        raise ValueError("target_token_num (or token_num_sum) must be provided.")

    def logistic_func(x, A, k, x0_val):
        return A / (1 + np.exp(k * (x - x0_val)))

    keep_percent = []
    for pos_idx in pruning_loc:
        val = logistic_func(pos_idx, 0.75, dynamic_k, x0 + dynamic_k)
        keep_percent.append(val)

    v_token_val = v_token_num if isinstance(v_token_num, int) else int(v_token_num)
    target_total = seq_len * target_token_num
    original_keep_percent = keep_percent[:]

    low, high = 0.0, 20.0
    best_scale = 1.0
    min_diff = float("inf")

    for _ in range(30):
        mid = (low + high) / 2
        scaled_percents = [p * mid for p in original_keep_percent]
        current_sum = sum(scaled_percents) * v_token_val
        diff = abs(current_sum - target_total)

        if diff < min_diff:
            min_diff = diff
            best_scale = mid
            if min_diff < 0.01:
                break

        if current_sum < target_total:
            low = mid
        else:
            high = mid

    return [p * best_scale for p in original_keep_percent]


def batch_index_select(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """
    Select indices along the sequence dimension for batched tensors.
    - [B, L, D] -> select dim=1
    - [B, H, L, D] -> select dim=2
    """
    if tensor.ndim < 2:
        raise ValueError(f"Unsupported tensor rank: {tensor.ndim}")

    if tensor.ndim == 4:
        seq_dim = 2
    else:
        seq_dim = 1

    index_shape = [1] * tensor.ndim
    index_shape[0] = indices.shape[0]
    index_shape[seq_dim] = indices.shape[1]

    expand_shape = list(tensor.shape)
    expand_shape[seq_dim] = indices.shape[1]

    index = indices.view(*index_shape).expand(*expand_shape)
    return torch.gather(tensor, seq_dim, index)
