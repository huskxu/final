import dataclasses
import json
import enum
import logging
import socket
from pathlib import Path

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)

    # AutoPrune configuration (PyTorch only).
    autoprune_enable: bool = False
    autoprune_target_token_num: int = 256
    autoprune_target_token_ratio: float | None = None
    autoprune_target_token_drop_num: int | None = None
    autoprune_single_view_index: int | None = None
    autoprune_view_indices: str | None = None
    autoprune_strict_target: bool = False
    autoprune_x0: float = 14.9
    autoprune_k0: float = 0.4
    autoprune_gamma: float = 0.2
    autoprune_min_tokens: int = 8
    autoprune_text_sample_ratio: float = 0.25
    autoprune_safe_ratio: float = 0.2
    autoprune_use_abs: bool = True
    autoprune_enable_merge: bool = False
    autoprune_scale: float = 13.5
    autoprune_bias: float = 0.0
    autoprune_verbose: bool = False
    autoprune_pruning_layers: str | None = None
    disable_kv_cache: bool = False

    # LLM weight-only int8 (w8a16) quantization (PyTorch only).
    pytorch_llm_w8a16: bool = False
    pytorch_llm_w8a16_verbose: bool = False
    # LLM int8-kernel quantization (PyTorch only).
    pytorch_llm_int8: bool = False
    pytorch_llm_int8_backend: str = "bnb"
    pytorch_llm_int8_verbose: bool = False
    # SmoothCache (PyTorch only).
    smoothcache_schedule: str | None = None
    smoothcache_verbose: bool = False

    # PyTorch 设备 (cuda:0, npu:0, cpu)，默认自动选择
    pytorch_device: str | None = None


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(
    env: EnvMode,
    *,
    default_prompt: str | None = None,
    sample_kwargs: dict | None = None,
    pytorch_device: str | None = None,
    pytorch_llm_w8a16: bool = False,
    pytorch_llm_w8a16_verbose: bool = False,
    pytorch_llm_int8: bool = False,
    pytorch_llm_int8_backend: str = "bnb",
    pytorch_llm_int8_verbose: bool = False,
) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config),
            checkpoint.dir,
            default_prompt=default_prompt,
            sample_kwargs=sample_kwargs,
            pytorch_device=pytorch_device,
            pytorch_llm_w8a16=pytorch_llm_w8a16,
            pytorch_llm_w8a16_verbose=pytorch_llm_w8a16_verbose,
            pytorch_llm_int8=pytorch_llm_int8,
            pytorch_llm_int8_backend=pytorch_llm_int8_backend,
            pytorch_llm_int8_verbose=pytorch_llm_int8_verbose,
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def _parse_int_list(value: str | None) -> list[int] | None:
    if value is None:
        return None
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        return None
    return [int(item) for item in items]


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    sample_kwargs = {
        "autoprune_enable": args.autoprune_enable,
        "autoprune_target_token_num": args.autoprune_target_token_num,
        "autoprune_target_token_ratio": args.autoprune_target_token_ratio,
        "autoprune_target_token_drop_num": args.autoprune_target_token_drop_num,
        "autoprune_single_view_index": args.autoprune_single_view_index,
        "autoprune_view_indices": _parse_int_list(args.autoprune_view_indices),
        "autoprune_strict_target": args.autoprune_strict_target,
        "autoprune_x0": args.autoprune_x0,
        "autoprune_k0": args.autoprune_k0,
        "autoprune_gamma": args.autoprune_gamma,
        "autoprune_min_tokens": args.autoprune_min_tokens,
        "autoprune_text_sample_ratio": args.autoprune_text_sample_ratio,
        "autoprune_safe_ratio": args.autoprune_safe_ratio,
        "autoprune_use_abs": args.autoprune_use_abs,
        "autoprune_enable_merge": args.autoprune_enable_merge,
        "autoprune_scale": args.autoprune_scale,
        "autoprune_bias": args.autoprune_bias,
        "autoprune_verbose": args.autoprune_verbose,
        "autoprune_pruning_layers": _parse_int_list(args.autoprune_pruning_layers),
        "disable_kv_cache": args.disable_kv_cache,
    }
    match args.policy:
        case Checkpoint():
            return _policy_config.create_trained_policy(
                _config.get_config(args.policy.config),
                args.policy.dir,
                default_prompt=args.default_prompt,
                sample_kwargs=sample_kwargs,
                pytorch_device=args.pytorch_device,
                pytorch_llm_w8a16=args.pytorch_llm_w8a16,
                pytorch_llm_w8a16_verbose=args.pytorch_llm_w8a16_verbose,
                pytorch_llm_int8=args.pytorch_llm_int8,
                pytorch_llm_int8_backend=args.pytorch_llm_int8_backend,
                pytorch_llm_int8_verbose=args.pytorch_llm_int8_verbose,
            )
        case Default():
            return create_default_policy(
                args.env,
                default_prompt=args.default_prompt,
                sample_kwargs=sample_kwargs,
                pytorch_device=args.pytorch_device,
                pytorch_llm_w8a16=args.pytorch_llm_w8a16,
                pytorch_llm_w8a16_verbose=args.pytorch_llm_w8a16_verbose,
                pytorch_llm_int8=args.pytorch_llm_int8,
                pytorch_llm_int8_backend=args.pytorch_llm_int8_backend,
                pytorch_llm_int8_verbose=args.pytorch_llm_int8_verbose,
            )


def _load_schedule(path: str, *, num_steps: int | None) -> dict:
    schedule = json.loads(Path(path).read_text())
    if "attn1" in schedule and "self_attn" not in schedule:
        schedule["self_attn"] = schedule["attn1"]
    if "attn" in schedule and "self_attn" not in schedule:
        schedule["self_attn"] = schedule["attn"]
    if num_steps is not None:
        if "mlp" not in schedule:
            schedule["mlp"] = [1] * num_steps
        for key, values in schedule.items():
            if isinstance(values, list) and num_steps > 0 and len(values) != num_steps:
                if len(values) > num_steps:
                    schedule[key] = values[:num_steps]
                else:
                    schedule[key] = values + [values[-1]] * (num_steps - len(values))
    return schedule


def main(args: Args) -> None:
    policy = create_policy(args)
    if args.smoothcache_schedule:
        schedule = _load_schedule(args.smoothcache_schedule, num_steps=None)
        policy._model.enable_smoothcache(schedule, verbose=args.smoothcache_verbose)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
