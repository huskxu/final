#!/usr/bin/env python3
"""
PI05 延迟测试脚本（含分层 breakdown）
参考 profile 实现，支持昇腾 NPU / CUDA / CPU
"""

import argparse
import functools
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

# 路径设置
_workspace = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROOT_DIR = os.path.join(_workspace, "final", "pi05-final")
SRC_DIR = os.path.join(ROOT_DIR, "src")
CLIENT_DIR = os.path.join(ROOT_DIR, "packages", "openpi-client", "src")
LIBERO_DIR_OPENPI = os.path.join(_workspace, "openpi", "third_party", "libero")
LIBERO_DIR_FINAL = os.path.join(ROOT_DIR, "third_party", "libero")

for path in (ROOT_DIR, SRC_DIR, CLIENT_DIR, LIBERO_DIR_OPENPI, LIBERO_DIR_FINAL):
    if path and os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")
os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256


def parse_args():
    parser = argparse.ArgumentParser("Profile PI05 native latency breakdown")
    parser.add_argument("--policy.config", dest="policy_config", default="pi05_libero")
    parser.add_argument(
        "--policy.dir",
        dest="policy_dir",
        default="/home/xyh/workspace/pi05_libero_model/pi05_libero_pytorch",
    )
    parser.add_argument("--task-suite-name", default="libero_spatial")
    parser.add_argument("--resize-size", type=int, default=224)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default=None, help="npu:0, cuda:0, cpu，默认自动选择")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--disable-kv-cache", action="store_true")
    parser.add_argument("--use-random-input", action="store_true", help="使用随机输入而非 LIBERO 环境")
    parser.add_argument("--pytorch-llm-w8a16", action="store_true", help="启用 w8a16 量化以降低显存")
    return parser.parse_args()


def _get_device(args_device: str | None) -> str:
    if args_device:
        return args_device
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu:0"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _build_observation_libero(task_suite_name, resize_size, num_steps_wait, seed):
    """从 LIBERO 环境构建真实观测"""
    from libero.libero import benchmark
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from openpi_client import image_tools

    def _quat2axisangle(quat):
        quat = np.array(quat)
        if quat[3] > 1.0:
            quat[3] = 1.0
        elif quat[3] < -1.0:
            quat[3] = -1.0
        den = np.sqrt(1.0 - quat[3] * quat[3])
        if np.isclose(den, 0.0):
            return np.zeros(3)
        return (quat[:3] * 2.0 * np.arccos(quat[3])) / den

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    task = task_suite.get_task(0)
    task_bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": LIBERO_ENV_RESOLUTION,
        "camera_widths": LIBERO_ENV_RESOLUTION,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)

    if hasattr(torch.serialization, "default_load_weights_only"):
        torch.serialization.default_load_weights_only(False)
    if not getattr(torch, "_openpi_torch_load_patched", False):
        _orig_torch_load = torch.load

        def _torch_load_patch(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)

        torch.load = _torch_load_patch
        torch._openpi_torch_load_patched = True

    with torch.serialization.safe_globals([np.core.multiarray._reconstruct, np.ndarray]):
        initial_states = task_suite.get_task_init_states(0)
    env.reset()
    obs = env.set_init_state(initial_states[0])
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    img = image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize_size, resize_size))
    wrist_img = image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist_img, resize_size, resize_size))

    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/state": np.concatenate(
            (
                obs["robot0_eef_pos"],
                _quat2axisangle(obs["robot0_eef_quat"]),
                obs["robot0_gripper_qpos"],
            )
        ),
        "prompt": str(task.language),
    }


def _build_observation_random(seed: int = 42) -> dict:
    """创建随机输入"""
    np.random.seed(seed)
    return {
        "observation/state": np.random.rand(8).astype(np.float32),
        "observation/image": np.random.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(0, 256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "pick up the red block",
    }


class BreakdownRecorder:
    def __init__(self):
        self.enabled = False
        self.values = defaultdict(list)

    def clear(self):
        self.values.clear()

    def add(self, key: str, ms: float):
        if self.enabled:
            self.values[key].append(ms)


def _sync_device(device: str):
    if str(device).startswith("npu"):
        torch.npu.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _timed_call(recorder: BreakdownRecorder, key: str, device: str, fn, *args, **kwargs):
    _sync_device(device)
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    _sync_device(device)
    recorder.add(key, (time.perf_counter() - t0) * 1000.0)
    return out


def _wrap_method(recorder: BreakdownRecorder, obj, name: str, key: str, device: str):
    original = getattr(obj, name)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        return _timed_call(recorder, key, device, original, *args, **kwargs)

    setattr(obj, name, wrapped)
    return original


def _install_breakdown_hooks(policy, recorder: BreakdownRecorder, device: str):
    model = policy._model
    originals = []

    original_input_transform = getattr(policy, "_input_transform")
    originals.append((policy, "_input_transform", original_input_transform))

    @functools.wraps(original_input_transform)
    def wrapped_input_transform(*args, **kwargs):
        return _timed_call(
            recorder, "policy.input_transform_ms", device, original_input_transform, *args, **kwargs
        )

    policy._input_transform = wrapped_input_transform

    original_output_transform = getattr(policy, "_output_transform")
    originals.append((policy, "_output_transform", original_output_transform))

    @functools.wraps(original_output_transform)
    def wrapped_output_transform(*args, **kwargs):
        return _timed_call(
            recorder, "policy.output_transform_ms", device, original_output_transform, *args, **kwargs
        )

    policy._output_transform = wrapped_output_transform
    originals.append((policy, "_sample_actions", _wrap_method(recorder, policy, "_sample_actions", "policy.sample_actions_ms", device)))

    originals.append((model, "sample_actions", _wrap_method(recorder, model, "sample_actions", "model.sample_actions_ms", device)))
    originals.append((model, "_preprocess_observation", _wrap_method(recorder, model, "_preprocess_observation", "model.preprocess_observation_ms", device)))
    originals.append((model, "embed_prefix", _wrap_method(recorder, model, "embed_prefix", "model.embed_prefix_ms", device)))
    originals.append((model, "embed_suffix", _wrap_method(recorder, model, "embed_suffix", "model.embed_suffix_ms", device)))
    originals.append((model, "denoise_step", _wrap_method(recorder, model, "denoise_step", "model.denoise_step_ms", device)))
    originals.append((model, "_prepare_attention_masks_4d", _wrap_method(recorder, model, "_prepare_attention_masks_4d", "model.prepare_attention_masks_4d_ms", device)))

    forward_obj = model.paligemma_with_expert
    originals.append((forward_obj, "embed_image", _wrap_method(recorder, forward_obj, "embed_image", "prefix.embed_image_ms", device)))
    originals.append((
        forward_obj,
        "embed_language_tokens",
        _wrap_method(recorder, forward_obj, "embed_language_tokens", "prefix.embed_language_tokens_ms", device),
    ))
    original_forward = getattr(forward_obj, "forward")

    @functools.wraps(original_forward)
    def wrapped_forward(*args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        if inputs_embeds is None and len(args) >= 4:
            inputs_embeds = args[3]
        key = "model.forward_unknown_ms"
        if isinstance(inputs_embeds, (list, tuple)) and len(inputs_embeds) == 2:
            if inputs_embeds[1] is None:
                key = "model.forward_prefix_cache_ms"
            elif inputs_embeds[0] is None:
                key = "model.forward_suffix_only_ms"
            else:
                key = "model.forward_joint_ms"
        return _timed_call(recorder, key, device, original_forward, *args, **kwargs)

    setattr(forward_obj, "forward", wrapped_forward)
    originals.append((forward_obj, "forward", original_forward))
    originals.append((
        model.action_out_proj,
        "forward",
        _wrap_method(recorder, model.action_out_proj, "forward", "model.action_out_proj_ms", device),
    ))

    return originals


def _restore_hooks(originals):
    for obj, name, original in originals:
        setattr(obj, name, original)


def _stats(values):
    if not values:
        return None
    return {
        "avg": mean(values),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def _print_latency_stats(title: str, values):
    stat = _stats(values)
    if stat is None:
        return
    print(f"{title}: avg={stat['avg']:.2f} p50={stat['p50']:.2f} p95={stat['p95']:.2f}")


def _metric_avg_per_infer(recorder: BreakdownRecorder, repeat: int, key: str) -> float:
    vals = recorder.values.get(key, [])
    if not vals or repeat <= 0:
        return 0.0
    return float(sum(vals) / repeat)


def _metric_calls_per_infer(recorder: BreakdownRecorder, repeat: int, key: str) -> float:
    vals = recorder.values.get(key, [])
    if repeat <= 0:
        return 0.0
    return float(len(vals) / repeat)


def _print_hierarchical_breakdown(recorder: BreakdownRecorder, repeat: int, policy_avg_ms: float | None):
    major_total_keys = {
        "Input Pipeline": ["policy.input_transform_ms", "model.preprocess_observation_ms"],
        "Prefix Encoder": ["model.embed_prefix_ms", "model.forward_prefix_cache_ms"],
        "Diffusion Solver": ["model.denoise_step_ms"],
        "Output/Postprocess": ["policy.output_transform_ms"],
    }

    subparts = {
        "Input Pipeline": ["policy.input_transform_ms", "model.preprocess_observation_ms"],
        "Prefix Encoder": [
            "model.embed_prefix_ms",
            "prefix.embed_image_ms",
            "prefix.embed_language_tokens_ms",
            "model.forward_prefix_cache_ms",
        ],
        "Diffusion Solver": [
            "model.denoise_step_ms",
            "model.embed_suffix_ms",
            "model.forward_suffix_only_ms",
            "model.forward_joint_ms",
            "model.prepare_attention_masks_4d_ms",
            "model.action_out_proj_ms",
        ],
        "Output/Postprocess": ["policy.output_transform_ms"],
    }

    print("=== Major Parts Latency (avg per inference) ===")
    for major_name, keys in major_total_keys.items():
        total_ms = sum(_metric_avg_per_infer(recorder, repeat, k) for k in keys)
        if total_ms <= 0:
            continue
        if policy_avg_ms and policy_avg_ms > 0:
            ratio = total_ms / policy_avg_ms * 100.0
            print(f"{major_name}: {total_ms:.2f} ms ({ratio:.1f}% of policy infer)")
        else:
            print(f"{major_name}: {total_ms:.2f} ms")

    print("=== Subparts Latency (avg per inference, synchronized) ===")
    for major_name, keys in subparts.items():
        lines = []
        for key in keys:
            per_infer = _metric_avg_per_infer(recorder, repeat, key)
            if per_infer <= 0:
                continue
            calls_per_infer = _metric_calls_per_infer(recorder, repeat, key)
            vals = recorder.values.get(key, [])
            per_call = mean(vals) if vals else 0.0
            lines.append(
                f"  - {key}: per_infer={per_infer:.2f} ms | "
                f"calls/infer={calls_per_infer:.2f} | per_call={per_call:.2f} ms"
            )
        if not lines:
            continue
        print(major_name)
        for line in lines:
            print(line)


def main():
    args = parse_args()
    device = _get_device(args.device)
    if device == "cuda:0" and not torch.cuda.is_available():
        device = "cpu"

    # 纯原生 baseline：不启用 AutoPrune、SmoothCache、量化
    sample_kwargs = {
        "num_steps": args.num_steps,
        "disable_kv_cache": args.disable_kv_cache,
        "autoprune_enable": False,
    }

    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config

    policy = _policy_config.create_trained_policy(
        _config.get_config(args.policy_config),
        args.policy_dir,
        sample_kwargs=sample_kwargs,
        pytorch_device=device,
        pytorch_llm_w8a16=args.pytorch_llm_w8a16,
        pytorch_llm_int8=False,
    )
    if hasattr(policy._model, "disable_smoothcache"):
        policy._model.disable_smoothcache()
    print("Baseline 模式: AutoPrune=OFF, SmoothCache=OFF, 量化=OFF")

    if args.use_random_input:
        element = _build_observation_random(args.seed)
        print("Using random input")
    else:
        try:
            element = _build_observation_libero(
                args.task_suite_name, args.resize_size, args.num_steps_wait, args.seed
            )
            print("Using LIBERO observation")
        except Exception as e:
            print(f"LIBERO observation failed ({e}), falling back to random input")
            element = _build_observation_random(args.seed)

    recorder = BreakdownRecorder()
    originals = _install_breakdown_hooks(policy, recorder, device)

    wall_times = []
    policy_times = []
    try:
        recorder.enabled = False
        for _ in range(args.warmup):
            _sync_device(device)
            t0 = time.perf_counter()
            _ = policy.infer(element)
            _sync_device(device)
            _ = (time.perf_counter() - t0) * 1000.0

        recorder.clear()
        recorder.enabled = True
        for _ in range(args.repeat):
            _sync_device(device)
            t0 = time.perf_counter()
            out = policy.infer(element)
            _sync_device(device)
            wall_times.append((time.perf_counter() - t0) * 1000.0)
            policy_t = out.get("policy_timing", {}).get("infer_ms")
            if policy_t is not None:
                policy_times.append(float(policy_t))
    finally:
        _restore_hooks(originals)

    print("=== Native PI05 Latency (No SmoothCache / Quant / AutoPrune) ===")
    print(
        f"num_steps={args.num_steps}, disable_kv_cache={args.disable_kv_cache}, "
        f"device={device}, warmup={args.warmup}, repeat={args.repeat}"
    )
    _print_latency_stats("Wall infer (ms)", wall_times)
    _print_latency_stats("Policy infer (ms)", policy_times)
    if args.num_steps > 0 and wall_times:
        print(f"Wall per-step avg: {mean(wall_times) / args.num_steps:.2f} ms")
    if args.num_steps > 0 and policy_times:
        print(f"Policy per-step avg: {mean(policy_times) / args.num_steps:.2f} ms")
    policy_avg = mean(policy_times) if policy_times else None
    _print_hierarchical_breakdown(recorder, args.repeat, policy_avg)


if __name__ == "__main__":
    main()
