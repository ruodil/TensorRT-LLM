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
"""QA integration tests for LWB multi-workload Pareto and module-probe sweeps."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .pareto_runner import MODEL_SPECS, resolve_model_path

RUNNER_SCRIPT = Path(__file__).resolve().parent / "pareto_runner.py"

PARETO_CASES = [
    pytest.param("glm53", "0:45", 4, 1, id="glm_5_3_flash_nvfp4-full_45l-tp4_ep1"),
    pytest.param("dsv41", "0:40", 4, 2, id="deepseek_v4_1_flash_nvfp4-full_40l-tp4_ep2"),
    pytest.param("kimi31", "0:12", 4, 4, id="kimi_k3_1_pro-prefix_12l-tp4_ep4"),
    pytest.param("kimi31", "0:16", 4, 4, id="kimi_k3_1_pro-prefix_16l-tp4_ep4"),
    pytest.param("kimi31", "0:93", 8, 8, id="kimi_k3_1_pro-full_93l-tp8_ep8"),
]


def _output_json_path(tmp_path: Path, model_key: str, layer_window: str, tp: int, ep: int) -> Path:
    out_dir = Path(os.environ.get("LWB_PARETO_OUTPUT_DIR", str(tmp_path)))
    out_dir.mkdir(parents=True, exist_ok=True)
    win_tag = layer_window.replace(":", "_")
    return out_dir / f"lwb_pareto_{model_key}_w{win_tag}_tp{tp}_ep{ep}.json"


@pytest.mark.parametrize("model_key,layer_window,tp,ep", PARETO_CASES)
def test_lwb_pareto_sweep(
    model_key: str,
    layer_window: str,
    tp: int,
    ep: int,
    tmp_path: Path,
) -> None:
    """Run one single-engine Pareto sweep and validate the JSON artifact."""
    import torch

    spec = MODEL_SPECS[model_key]
    world_size = max(tp, ep)
    visible_gpus = torch.cuda.device_count()
    if visible_gpus < world_size:
        pytest.skip(f"Requires {world_size} GPUs, found {visible_gpus}.")

    model_path = resolve_model_path(spec)
    if not model_path.exists():
        pytest.skip(f"Checkpoint not found at {model_path}.")

    out_json = _output_json_path(tmp_path, model_key, layer_window, tp, ep)
    cmd = [
        sys.executable,
        str(RUNNER_SCRIPT),
        "--model",
        model_key,
        "--model-path",
        str(model_path),
        "--layer-window",
        layer_window,
        "--tp",
        str(tp),
        "--ep",
        str(ep),
        "--output-json",
        str(out_json),
    ]
    autotuner_cache = os.environ.get("TLLM_AUTOTUNER_CACHE_PATH")
    if autotuner_cache:
        cmd.extend(["--autotuner-cache", autotuner_cache])

    if world_size > 1:
        mpirun = shutil.which("mpirun")
        if not mpirun:
            pytest.skip("mpirun is required for multi-GPU LWB Pareto sweeps.")
        cmd = [mpirun, "--allow-run-as-root", "-n", str(world_size), *cmd]

    env = os.environ.copy()
    env.setdefault("TRTLLM_SKIP_KV_CACHE_ESTIMATION", "1")
    proc = subprocess.run(cmd, env=env, check=False)
    assert proc.returncode == 0, f"pareto_runner failed with exit code {proc.returncode}"
    assert out_json.exists(), f"Expected Pareto JSON output at {out_json}"

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["model_name"] == spec.name
    ok_cases = [c for c in payload["cases"] if c.get("status") == "OK"]
    assert len(ok_cases) >= 10, f"Too few OK workloads ({len(ok_cases)}/{len(payload['cases'])})"
    for case in ok_cases:
        assert case["unprobed"]["engine_ms_max_rank"] > 0.0
