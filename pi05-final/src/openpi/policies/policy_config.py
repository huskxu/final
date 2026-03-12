import logging
import os
import pathlib
from typing import Any

import openpi.policies.policy as _policy
import openpi.shared.download as download
from openpi.shared import normalize as _normalize
from openpi.training import config as _config
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
    pytorch_llm_w8a16: bool = False,
    pytorch_llm_w8a16_verbose: bool = False,
    pytorch_llm_int8: bool = False,
    pytorch_llm_int8_backend: str = "bnb",
    pytorch_llm_int8_verbose: bool = False,
) -> _policy.Policy:
    """Create a policy from a trained checkpoint.

    Args:
        train_config: The training config to use to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not provided, the default
            kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject the prompt into the input
            data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the norm stats will be loaded
            from the checkpoint directory.
        pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda", "cuda:0").
                      If None and is_pytorch=True, will use "cuda" if available, otherwise "cpu".

    Note:
        The function automatically detects whether the model is PyTorch-based by checking for the
        presence of "model.safensors" in the checkpoint directory.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    # Check if this is a PyTorch model by looking for model.safetensors
    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)

    # 提前确定 device，用于 NPU 时使用纯 bfloat16（310P 不支持 bfloat16->float32 cast）
    if is_pytorch and pytorch_device is None:
        try:
            import torch

            if hasattr(torch, "npu") and torch.npu.is_available():
                pytorch_device = "npu:0"
            elif torch.cuda.is_available():
                pytorch_device = "cuda"
            else:
                pytorch_device = "cpu"
        except ImportError:
            pytorch_device = "cpu"

    logging.info("Loading model...")
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        is_npu = pytorch_device and "npu" in str(pytorch_device)
        # NPU 310P 不支持 bfloat16（Cast 报错），必须用 float32
        model.paligemma_with_expert.to_bfloat16_for_selected_params(
            "float32" if is_npu else "bfloat16"
        )
        if pytorch_llm_int8:
            if hasattr(model, "apply_llm_int8"):
                counts = model.apply_llm_int8(
                    backend=pytorch_llm_int8_backend, verbose=pytorch_llm_int8_verbose
                )
                logging.info("Applied int8 backend=%s to LLM linear layers: %s", pytorch_llm_int8_backend, counts)
            else:
                logging.warning("Requested int8, but model has no apply_llm_int8")
        elif pytorch_llm_w8a16:
            if hasattr(model, "apply_llm_w8a16"):
                counts = model.apply_llm_w8a16(verbose=pytorch_llm_w8a16_verbose)
                logging.info("Applied w8a16 to LLM linear layers: %s", counts)
            else:
                logging.warning("Requested w8a16, but model has no apply_llm_w8a16")
    else:
        import jax.numpy as jnp
        import openpi.models.model as _model

        model = train_config.model.load(_model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16))
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None:
        # We are loading the norm stats from the checkpoint instead of the config assets dir to make sure
        # that the policy is using the same normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _normalize.load(checkpoint_dir / "assets" / data_config.asset_id)

    return _policy.Policy(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        is_pytorch=is_pytorch,
        pytorch_device=pytorch_device if is_pytorch else None,
    )
