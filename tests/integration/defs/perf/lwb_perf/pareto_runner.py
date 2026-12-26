#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single-engine multi-workload Pareto sweep and dual-pass module probe runner.

Load weights once, configure case-specific KV capacity and Pareto CUDA graph
batch sizes, and sweep all decode, prefill, chunked, and mixed workloads inside
one executor lifetime. Write standardized JSON for downstream DB ingestion.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import json
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

DEFAULT_PARETO_WORKLOADS: list[dict[str, Any]] = [
    {"id": "dec_b1_kv1k", "kind": "decode", "region": "low_latency", "batch_size": 1, "kv_len": 1024, "ctx_len": 0, "probe": False},
    {"id": "dec_b4_kv8k", "kind": "decode", "region": "low_latency", "batch_size": 4, "kv_len": 8192, "ctx_len": 0, "probe": False},
    {"id": "dec_b8_kv12k", "kind": "decode", "region": "low_latency", "batch_size": 8, "kv_len": 12288, "ctx_len": 0, "probe": False},
    {"id": "dec_b16_kv4k", "kind": "decode", "region": "knee", "batch_size": 16, "kv_len": 4096, "ctx_len": 0, "probe": False},
    {"id": "dec_b32_kv8k", "kind": "decode", "region": "knee", "batch_size": 32, "kv_len": 8192, "ctx_len": 0, "probe": False},
    {"id": "dec_b64_kv4k", "kind": "decode", "region": "high_tput", "batch_size": 64, "kv_len": 4096, "ctx_len": 0, "probe": False},
    {"id": "dec_b64_kv12k", "kind": "decode", "region": "high_tput", "batch_size": 64, "kv_len": 12288, "ctx_len": 0, "probe": False},
    {"id": "dec_b128_kv4k", "kind": "decode", "region": "high_tput", "batch_size": 128, "kv_len": 4096, "ctx_len": 0, "probe": False},
    {"id": "dec_b256_kv2k", "kind": "decode", "region": "high_tput", "batch_size": 256, "kv_len": 2048, "ctx_len": 0, "probe": False},
    {"id": "ctx_4k", "kind": "prefill", "region": "ctx_mixed", "batch_size": 1, "kv_len": 0, "ctx_len": 4096, "probe": True},
    {"id": "ctx_12k", "kind": "prefill", "region": "ctx_mixed", "batch_size": 1, "kv_len": 0, "ctx_len": 12288, "probe": True},
    {"id": "chunk_4k_kv8k", "kind": "chunked", "region": "ctx_mixed", "batch_size": 1, "kv_len": 8192, "ctx_len": 4096, "probe": True},
    {"id": "mixed_2k_b32_kv4k", "kind": "mixed", "region": "ctx_mixed", "batch_size": 32, "kv_len": 4096, "ctx_len": 2048, "probe": True},
]

STANDARD_MODULE_BUCKETS: tuple[str, ...] = (
    "attention",
    "recurrent_kda",
    "moe",
    "dense_mlp",
    "engram",
    "residual_norm_comm",
    "spec_draft",
)


@dataclass(frozen=True)
class ModelSpec:
    """Static launch specification for one Pareto benchmark model."""

    key: str
    name: str
    subdir: str
    total_layers: int
    default_tp: int
    default_ep: int
    tokens_per_block: int
    kv_cache_dtype: str
    modeling_v2: str
    max_seq_len: int = 16384
    max_num_tokens: int = 16384
    max_batch_size: int = 256
    default_kv_max_tokens: int = 900_000
    extra_kv_cfg: tuple[tuple[str, Any], ...] = ()
    sparse_attention_kind: Optional[str] = None


MODEL_SPECS: dict[str, ModelSpec] = {
    "glm53": ModelSpec(
        key="glm53",
        name="GLM-5.3-Flash-NVFP4",
        subdir="GLM-5.3-Flash-NVFP4",
        total_layers=45,
        default_tp=4,
        default_ep=1,
        tokens_per_block=128,
        kv_cache_dtype="auto",
        modeling_v2="require",
        extra_kv_cfg=(("enable_kv_pool_rebalance", False),),
    ),
    "dsv41": ModelSpec(
        key="dsv41",
        name="DeepSeek-V4.1-Flash-NVFP4",
        subdir="DeepSeek-V4.1-Flash-NVFP4",
        total_layers=40,
        default_tp=4,
        default_ep=2,
        tokens_per_block=128,
        kv_cache_dtype="fp8",
        modeling_v2="auto",
        sparse_attention_kind="csa2",
    ),
    "kimi31": ModelSpec(
        key="kimi31",
        name="Kimi-K3.1-Pro",
        subdir="Kimi-K3.1-Pro",
        total_layers=93,
        default_tp=8,
        default_ep=8,
        tokens_per_block=64,
        kv_cache_dtype="fp8",
        modeling_v2="require",
        extra_kv_cfg=(
            ("use_kv_cache_manager_v2", True),
            ("mamba_ssm_cache_dtype", "float32"),
        ),
        sparse_attention_kind="dsa_fp8",
    ),
}


def resolve_model_path(spec: ModelSpec, model_path_override: Optional[str] = None) -> Path:
    """Resolve model checkpoint directory from explicit override or LLM_MODELS_ROOT."""
    if model_path_override:
        return Path(model_path_override)
    models_root = os.environ.get("LLM_MODELS_ROOT", "")
    if not models_root:
        raise ValueError("Set LLM_MODELS_ROOT or pass --model-path.")
    return Path(models_root) / spec.subdir


def parse_layer_window(text: str, total_layers: int) -> tuple[int, int]:
    """Parse layer window 'start:end' or 'full' into a validated (start, end) tuple."""
    raw = text.strip().lower()
    if raw in ("full", "all", ""):
        return (0, total_layers)
    parts = raw.replace("[", "").replace(")", "").replace(",", ":").split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid layer window '{text}'; expected 'start:end' or 'full'.")
    start, end = int(parts[0]), int(parts[1])
    if start != 0:
        raise ValueError("Prefix slicing requires start=0 to preserve model routing and weights.")
    if not (1 <= end <= total_layers):
        raise ValueError(f"Layer window end={end} is outside [1, {total_layers}].")
    return (start, end)


def pareto_cuda_graph_batch_sizes(workloads: list[dict[str, Any]], max_batch_size: int) -> list[int]:
    """Collect the exact sorted decode batch sizes present in the Pareto matrix."""
    sizes = sorted(
        {int(w["batch_size"]) for w in workloads if w["kind"] == "decode" and int(w["batch_size"]) <= max_batch_size}
    )
    return sizes or [1]


def compute_proxy_metrics(
    workload: dict[str, Any],
    step_ms: float,
    world_size: int,
) -> dict[str, Optional[float]]:
    """Compute proxy Pareto coordinates from one unprobed forward step latency."""
    if step_ms <= 0 or world_size <= 0:
        return {
            "proxy_tps_per_user": None,
            "proxy_tps_per_gpu": None,
            "proxy_ctx_tok_s_per_gpu": None,
        }
    kind = workload["kind"]
    if kind == "decode":
        tps_user = 1000.0 / step_ms
        tps_gpu = float(workload["batch_size"]) * tps_user / float(world_size)
        return {
            "proxy_tps_per_user": round(tps_user, 2),
            "proxy_tps_per_gpu": round(tps_gpu, 2),
            "proxy_ctx_tok_s_per_gpu": None,
        }
    step_tokens = int(workload["ctx_len"]) + (int(workload["batch_size"]) if kind == "mixed" else 0)
    ctx_tok_s_gpu = float(step_tokens) * 1000.0 / step_ms / float(world_size)
    return {
        "proxy_tps_per_user": None,
        "proxy_tps_per_gpu": None,
        "proxy_ctx_tok_s_per_gpu": round(ctx_tok_s_gpu, 2),
    }


def classify_submodule_bucket(name: str, cls_name: str) -> str:
    """Map one decoder sub-module name/class into one of the 7 standard buckets."""
    token = f"{name} {cls_name}".lower()
    if "engram" in token:
        return "engram"
    if "kda" in token or "mamba" in token or "gdn" in token or "linear_attn" in token or "recurrent" in token:
        return "recurrent_kda"
    if "moe" in token or "expert" in token:
        return "moe"
    if "attn" in token or "mla" in token or "csa" in token or "swa" in token:
        return "attention"
    if "mlp" in token or "ffn" in token:
        return "dense_mlp"
    if "draft" in token or "mtp" in token or "eagle" in token:
        return "spec_draft"
    return "residual_norm_comm"


def aggregate_module_breakdown_ms(raw_timings_ms: dict[str, float]) -> dict[str, float]:
    """Normalize arbitrary per-submodule timings into the 7 fixed module buckets."""
    totals = {k: 0.0 for k in STANDARD_MODULE_BUCKETS}
    for key, val in raw_timings_ms.items():
        bucket = key if key in totals else classify_submodule_bucket(key, "")
        totals[bucket] += float(val)
    return {k: round(v, 3) for k, v in totals.items() if v > 0.0}


def _select_workloads(workload_ids: Optional[list[str]]) -> list[dict[str, Any]]:
    if not workload_ids:
        return list(DEFAULT_PARETO_WORKLOADS)
    wanted = set(workload_ids)
    selected = [w for w in DEFAULT_PARETO_WORKLOADS if w["id"] in wanted]
    if not selected:
        raise ValueError(f"No matching workloads for filter: {sorted(wanted)}")
    return selected


def _build_sparse_attention_config(kind: Optional[str]) -> Any:
    if kind is None:
        return None
    if kind == "csa2":
        return {"algorithm": "csa2", "enable_heuristic_topk": True}
    if kind == "dsa_fp8":
        from tensorrt_llm.llmapi import DeepSeekSparseAttentionConfig

        return DeepSeekSparseAttentionConfig(indexer_k_dtype="fp8")
    raise ValueError(f"Unknown sparse_attention_kind: {kind}")


def _make_decode_request(req_id: int, kv_len: int, model_config: Any) -> Any:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm.sampling_params import SamplingParams

    req = LlmRequest(
        request_id=req_id,
        max_new_tokens=1,
        input_tokens=[100] * max(1, kv_len),
        sampling_config=SamplingParams()._get_sampling_config(),
        is_streaming=False,
    )
    req.state = LlmRequestState.GENERATION_IN_PROGRESS
    req.context_current_position = kv_len
    return req


def _make_context_request(req_id: int, ctx_len: int, past_kv_len: int) -> Any:
    from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestState
    from tensorrt_llm.sampling_params import SamplingParams

    req = LlmRequest(
        request_id=req_id,
        max_new_tokens=1,
        input_tokens=[100] * max(1, past_kv_len + ctx_len),
        sampling_config=SamplingParams()._get_sampling_config(),
        is_streaming=False,
    )
    req.state = LlmRequestState.CONTEXT_INIT
    req.context_current_position = past_kv_len
    req.context_chunk_size = ctx_len
    return req


class _DualPassModuleProbe:
    """Zero-sync CUDA-event forward-hook probe across decoder layers."""

    def __init__(self, model: Any) -> None:
        self._layers = self._discover_layers(model)
        self._handles: list[Any] = []
        self._events: list[tuple[str, Any, Any]] = []

    @property
    def available(self) -> bool:
        return len(self._layers) > 0

    @staticmethod
    def _discover_layers(model: Any) -> list[Any]:
        for attr_path in (("model", "layers"), ("layers",), ("language_model", "model", "layers")):
            obj = model
            for attr in attr_path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if obj is not None and hasattr(obj, "__len__") and len(obj) > 0:
                return list(obj)
        return []

    @contextlib.contextmanager
    def capture(self):
        import torch

        self._events.clear()
        self._handles.clear()
        try:
            for layer in self._layers:
                for child_name, child in layer.named_children():
                    bucket = classify_submodule_bucket(child_name, type(child).__name__)

                    def _pre(_mod, _inp, _b=bucket):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        self._events.append((_b, ev, None))

                    def _post(_mod, _inp, _out, _b=bucket):
                        ev = torch.cuda.Event(enable_timing=True)
                        ev.record()
                        for idx in range(len(self._events) - 1, -1, -1):
                            if self._events[idx][0] == _b and self._events[idx][2] is None:
                                self._events[idx] = (_b, self._events[idx][1], ev)
                                break

                    self._handles.append(child.register_forward_pre_hook(_pre))
                    self._handles.append(child.register_forward_hook(_post))
            yield self
        finally:
            for h in self._handles:
                h.remove()
            self._handles.clear()

    def summarize_ms(self, n_iters: int) -> dict[str, float]:
        import torch

        torch.cuda.synchronize()
        acc: dict[str, float] = {}
        denom = max(1, int(n_iters))
        for bucket, ev_s, ev_e in self._events:
            if ev_s is not None and ev_e is not None:
                acc[bucket] = acc.get(bucket, 0.0) + float(ev_s.elapsed_time(ev_e)) / denom
        return aggregate_module_breakdown_ms(acc)


def run_pareto_sweep(
    *,
    model_key: str,
    model_path: Optional[str],
    layer_window_str: str,
    tp_size: Optional[int],
    ep_size: Optional[int],
    workload_ids: Optional[list[str]],
    warmup_iters: int,
    measure_iters: int,
    kv_max_tokens: Optional[int],
    autotuner_cache_path: Optional[str],
    output_json: Path,
) -> dict[str, Any]:
    """Execute one single-engine multi-workload Pareto sweep and write JSON on rank 0."""
    t_start = time.perf_counter()
    os.environ.setdefault("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    if autotuner_cache_path:
        os.environ["TLLM_AUTOTUNER_CACHE_PATH"] = autotuner_cache_path

    import torch
    from mpi4py import MPI

    from tensorrt_llm._torch.pyexecutor.py_executor_creator import create_py_executor
    from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
    from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
    from tensorrt_llm._utils import local_mpi_rank, mpi_rank, mpi_world_size
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs
    from tensorrt_llm.tools.layer_wise_benchmarks import layer_truncation
    from tensorrt_llm.tools.layer_wise_benchmarks.engine_runner import cache_regions, fill_random_

    t_import = time.perf_counter()
    spec = MODEL_SPECS[model_key]
    resolved_path = resolve_model_path(spec, model_path)
    win_start, win_end = parse_layer_window(layer_window_str, spec.total_layers)
    num_layers = win_end - win_start
    workloads = _select_workloads(workload_ids)

    rank = mpi_rank()
    world_size = mpi_world_size()
    torch.cuda.set_device(local_mpi_rank())

    eff_tp = tp_size if tp_size is not None else min(spec.default_tp, world_size)
    eff_ep = ep_size if ep_size is not None else min(spec.default_ep, world_size)
    cg_batches = pareto_cuda_graph_batch_sizes(workloads, spec.max_batch_size)
    eff_kv_tokens = kv_max_tokens or spec.default_kv_max_tokens

    kv_cfg: dict[str, Any] = {
        "enable_block_reuse": False,
        "dtype": spec.kv_cache_dtype,
        "tokens_per_block": spec.tokens_per_block,
        "max_tokens": eff_kv_tokens,
    }
    for k, v in spec.extra_kv_cfg:
        kv_cfg[k] = v

    llm_args_kwargs: dict[str, Any] = {
        "model": str(resolved_path),
        "tensor_parallel_size": eff_tp,
        "moe_expert_parallel_size": eff_ep,
        "max_batch_size": spec.max_batch_size,
        "max_num_tokens": spec.max_num_tokens,
        "max_seq_len": spec.max_seq_len,
        "enable_chunked_prefill": True,
        "kv_cache_config": kv_cfg,
        "cuda_graph_config": {"batch_sizes": cg_batches},
        "sparse_attention_config": _build_sparse_attention_config(spec.sparse_attention_kind),
    }
    sig = inspect.signature(TorchLlmArgs)
    if "modeling_v2" in sig.parameters:
        llm_args_kwargs["modeling_v2"] = spec.modeling_v2

    t_exec0 = time.perf_counter()
    trunc_ctx = (
        layer_truncation.truncate_layers(num_layers)
        if num_layers < spec.total_layers and hasattr(layer_truncation, "truncate_layers")
        else contextlib.nullcontext()
    )
    with trunc_ctx:
        llm_args = TorchLlmArgs(**llm_args_kwargs)
        executor = create_py_executor(llm_args=llm_args, checkpoint_dir=str(resolved_path))
    t_exec1 = time.perf_counter()

    # Fill KV cache regions once across all workloads.
    fill_random_(cache_regions(executor), seed=42)
    torch.cuda.synchronize()

    model_engine = executor.model_engine
    model_class = type(model_engine.model).__name__
    probe = _DualPassModuleProbe(model_engine.model)
    kv_mgr = executor.resource_manager.resource_managers.get(ResourceManagerType.KV_CACHE_MANAGER)
    gpu_mem_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    t_sweep0 = time.perf_counter()
    cases_out: list[dict[str, Any]] = []
    req_counter = 1

    for w in workloads:
        scheduled = ScheduledRequests()
        reqs = []
        try:
            if w["kind"] == "decode":
                for _ in range(int(w["batch_size"])):
                    r = _make_decode_request(req_counter, int(w["kv_len"]), model_engine.model.config)
                    req_counter += 1
                    reqs.append(r)
                scheduled.generation_requests = reqs
            elif w["kind"] in ("prefill", "chunked"):
                r = _make_context_request(req_counter, int(w["ctx_len"]), int(w["kv_len"]))
                req_counter += 1
                reqs.append(r)
                scheduled.context_requests = reqs
            else:
                ctx_r = _make_context_request(req_counter, int(w["ctx_len"]), 0)
                req_counter += 1
                reqs.append(ctx_r)
                scheduled.context_requests = [ctx_r]
                dec_reqs = []
                for _ in range(int(w["batch_size"])):
                    dr = _make_decode_request(req_counter, int(w["kv_len"]), model_engine.model.config)
                    req_counter += 1
                    reqs.append(dr)
                    dec_reqs.append(dr)
                scheduled.generation_requests = dec_reqs

            executor.resource_manager.prepare_resources(scheduled)

            # Pass 1: unprobed timing (CUDA graph replay for decode, eager for context/mixed).
            for _ in range(warmup_iters):
                model_engine.forward(scheduled, executor.resource_manager)
            torch.cuda.synchronize()
            MPI.COMM_WORLD.Barrier()

            step_times_ms: list[float] = []
            for _ in range(measure_iters):
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                ev_s.record()
                model_engine.forward(scheduled, executor.resource_manager)
                ev_e.record()
                torch.cuda.synchronize()
                step_times_ms.append(float(ev_s.elapsed_time(ev_e)))

            med_local = statistics.median(step_times_ms)
            p90_local = sorted(step_times_ms)[min(len(step_times_ms) - 1, int(0.9 * len(step_times_ms)))]
            jitter = (
                (max(step_times_ms) - min(step_times_ms)) / med_local * 100.0 if med_local > 0 else 0.0
            )
            max_rank_ms = float(MPI.COMM_WORLD.allreduce(med_local, op=MPI.MAX))

            probed_payload = None
            if w["probe"] and probe.available:
                probe_iters = max(2, min(5, measure_iters))
                with probe.capture():
                    ev_ps = torch.cuda.Event(enable_timing=True)
                    ev_pe = torch.cuda.Event(enable_timing=True)
                    ev_ps.record()
                    for _ in range(probe_iters):
                        model_engine.forward(scheduled, executor.resource_manager)
                    ev_pe.record()
                    torch.cuda.synchronize()
                probed_ms = float(ev_ps.elapsed_time(ev_pe)) / probe_iters
                probed_max_rank = float(MPI.COMM_WORLD.allreduce(probed_ms, op=MPI.MAX))
                probed_payload = {
                    "engine_ms_max_rank": round(probed_max_rank, 3),
                    "model_ms_max_rank": round(probed_max_rank, 3),
                    "probe": {"module_breakdown_ms": probe.summarize_ms(probe_iters)},
                }

            proxy = compute_proxy_metrics(w, max_rank_ms, world_size)
            active_kv = int(w["batch_size"]) * int(w["kv_len"]) + int(w["ctx_len"])
            step_tokens = int(w["ctx_len"]) + (
                int(w["batch_size"]) if w["kind"] in ("decode", "mixed") else 0
            )
            cases_out.append({
                "id": w["id"],
                "kind": w["kind"],
                "region": w["region"],
                "status": "OK",
                "batch_size": int(w["batch_size"]),
                "kv_len": int(w["kv_len"]),
                "active_kv_tokens": active_kv,
                "step_tokens": step_tokens,
                "unprobed": {
                    "engine_ms_max_rank": round(max_rank_ms, 3),
                    "model_ms_max_rank": round(max_rank_ms, 3),
                    "p90_ms_rank0": round(p90_local, 3),
                    "jitter_pct": round(jitter, 2),
                },
                "probed": probed_payload,
                "proxy_tps_per_user": proxy["proxy_tps_per_user"],
                "proxy_tps_per_gpu": proxy["proxy_tps_per_gpu"],
                "proxy_ctx_tok_per_s_per_gpu": proxy["proxy_ctx_tok_s_per_gpu"],
            })
        except Exception as exc:  # noqa: BLE001
            cases_out.append({
                "id": w["id"],
                "kind": w["kind"],
                "region": w["region"],
                "status": "ERROR",
                "error": str(exc),
            })
        finally:
            for r in reqs:
                executor.resource_manager.free_resources(r)

    t_sweep1 = time.perf_counter()
    result = {
        "model_key": spec.key,
        "model_name": spec.name,
        "model_class": model_class,
        "world_size": world_size,
        "tp_size": eff_tp,
        "ep_size": eff_ep,
        "layer_window": [win_start, win_end],
        "num_layers": num_layers,
        "total_layers": spec.total_layers,
        "probe_available": probe.available,
        "kv_blocks": getattr(kv_mgr, "blocks_in_primary_pool", None) if kv_mgr else None,
        "kv_max_tokens_cfg": eff_kv_tokens,
        "gpu_mem_alloc_gb": gpu_mem_alloc_gb,
        "timing_s": {
            "import_s": round(t_import - t_start, 2),
            "create_executor_s": round(t_exec1 - t_exec0, 2),
            "sweep_all_cases_s": round(t_sweep1 - t_sweep0, 2),
            "total_wall_s": round(t_sweep1 - t_start, 2),
        },
        "cases": cases_out,
    }
    if rank == 0:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    MPI.COMM_WORLD.Barrier()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-engine LWB Pareto and module-probe sweep.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS.keys()))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--layer-window", default="full", help="Layer range '0:N' or 'full'.")
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--ep", type=int, default=None)
    parser.add_argument("--workloads", nargs="*", default=None)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--measure-iters", type=int, default=15)
    parser.add_argument("--kv-max-tokens", type=int, default=None)
    parser.add_argument("--autotuner-cache", default=None)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    run_pareto_sweep(
        model_key=args.model,
        model_path=args.model_path,
        layer_window_str=args.layer_window,
        tp_size=args.tp,
        ep_size=args.ep,
        workload_ids=args.workloads,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        kv_max_tokens=args.kv_max_tokens,
        autotuner_cache_path=args.autotuner_cache,
        output_json=Path(args.output_json),
    )


if __name__ == "__main__":
    main()
