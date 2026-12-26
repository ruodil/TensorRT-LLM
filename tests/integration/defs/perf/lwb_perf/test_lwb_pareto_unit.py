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
"""CPU-only unit tests for LWB Pareto runner helpers and QA test list."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from .pareto_runner import (
    DEFAULT_PARETO_WORKLOADS,
    MODEL_SPECS,
    aggregate_module_breakdown_ms,
    classify_submodule_bucket,
    compute_proxy_metrics,
    pareto_cuda_graph_batch_sizes,
    parse_layer_window,
)

QA_TEST_LIST = (
    Path(__file__).resolve().parents[3]
    / "test_lists"
    / "qa"
    / "llm_lwb_module_perf.yml"
)


@pytest.mark.cpu_only
def test_parse_layer_window_valid_and_invalid() -> None:
    assert parse_layer_window("full", 45) == (0, 45)
    assert parse_layer_window("0:12", 45) == (0, 12)
    assert parse_layer_window("[0,16)", 93) == (0, 16)
    with pytest.raises(ValueError, match="start=0"):
        parse_layer_window("8:16", 45)
    with pytest.raises(ValueError, match="outside"):
        parse_layer_window("0:99", 45)


@pytest.mark.cpu_only
def test_pareto_cuda_graph_batch_sizes_match_decode_matrix() -> None:
    sizes = pareto_cuda_graph_batch_sizes(DEFAULT_PARETO_WORKLOADS, max_batch_size=256)
    assert sizes == [1, 4, 8, 16, 32, 64, 128, 256]
    capped = pareto_cuda_graph_batch_sizes(DEFAULT_PARETO_WORKLOADS, max_batch_size=64)
    assert capped == [1, 4, 8, 16, 32, 64]


@pytest.mark.cpu_only
def test_compute_proxy_metrics_decode_and_prefill() -> None:
    dec = {"kind": "decode", "batch_size": 64, "ctx_len": 0}
    m_dec = compute_proxy_metrics(dec, step_ms=10.0, world_size=4)
    assert m_dec["proxy_tps_per_user"] == 100.0
    assert m_dec["proxy_tps_per_gpu"] == 1600.0
    assert m_dec["proxy_ctx_tok_s_per_gpu"] is None

    ctx = {"kind": "prefill", "batch_size": 1, "ctx_len": 12288}
    m_ctx = compute_proxy_metrics(ctx, step_ms=100.0, world_size=4)
    assert m_ctx["proxy_tps_per_user"] is None
    assert m_ctx["proxy_ctx_tok_s_per_gpu"] == 30720.0


@pytest.mark.cpu_only
def test_module_bucket_classification_and_aggregation() -> None:
    assert classify_submodule_bucket("self_attn", "CSA2Attention") == "attention"
    assert classify_submodule_bucket("kda_layer", "KimiDeltaAttention") == "recurrent_kda"
    assert classify_submodule_bucket("mlp", "ConfigurableMoE") == "moe"
    assert classify_submodule_bucket("engram_gate", "EngramModule") == "engram"
    assert classify_submodule_bucket("input_layernorm", "RMSNorm") == "residual_norm_comm"

    agg = aggregate_module_breakdown_ms({"self_attn": 12.5, "mla": 7.5, "fused_moe": 35.0})
    assert agg == {"attention": 20.0, "moe": 35.0}


@pytest.mark.cpu_only
def test_qa_lwb_module_perf_yaml_schema() -> None:
    assert QA_TEST_LIST.exists(), f"Missing QA test list: {QA_TEST_LIST}"
    data = yaml.safe_load(QA_TEST_LIST.read_text(encoding="utf-8"))
    assert "llm_lwb_module_perf" in data
    blocks = data["llm_lwb_module_perf"]
    assert len(blocks) >= 2
    for block in blocks:
        assert "condition" in block and "tests" in block
        assert len(block["tests"]) >= 1
    assert set(MODEL_SPECS.keys()) >= {"glm53", "dsv41", "kimi31"}
