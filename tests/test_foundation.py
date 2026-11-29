"""Milestone 1 verification tests: Ollama health, local worker models, Metal GPU speed, and VRAM config limits."""

from __future__ import annotations

import copy
import subprocess
import time
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import ValidationError

from gateway.schemas import DEFAULT_CONFIG_PATH, OrchestratorConfig, load_orchestrator_config


def test_ollama_alive() -> None:
    """Verify Ollama daemon is reachable on port 11434 and returns HTTP 200."""
    config = load_orchestrator_config()
    with httpx.Client(base_url=config.hardware.ollama_base_url, timeout=10.0) as client:
        response = client.get("/api/tags")

    assert response.status_code == 200, (
        f"Expected HTTP 200 from Ollama /api/tags, got {response.status_code}"
    )
    payload = response.json()
    assert "models" in payload and isinstance(payload["models"], list), (
        "Ollama /api/tags payload missing 'models' list"
    )


def test_models_available() -> None:
    """Verify both required local worker models (qwen314b-32k:latest and qwen3-vl:8b) are installed in Ollama."""
    config = load_orchestrator_config()
    coder_model = config.workers.coder.model_id
    vision_model = config.workers.vision.model_id

    with httpx.Client(base_url=config.hardware.ollama_base_url, timeout=15.0) as client:
        tags_resp = client.get("/api/tags")
        assert tags_resp.status_code == 200
        installed_names = {entry["name"] for entry in tags_resp.json().get("models", [])}

    missing = [m for m in (coder_model, vision_model) if m not in installed_names]
    assert not missing, (
        f"Missing required local Ollama model(s): {missing}. "
        f"Installed models: {sorted(installed_names)}. "
        "Ensure manual 'ollama pull' has finished."
    )


def test_coder_metal_gpu_latency() -> None:
    """Verify qwen314b-32k:latest offloads 100% to Apple Metal GPU and generates 50 tokens < 6.0s (think=False)."""
    config = load_orchestrator_config()
    coder_model = config.workers.coder.model_id

    with httpx.Client(base_url=config.hardware.ollama_base_url, timeout=120.0) as client:
        # Warm-load coder model into Apple Silicon Metal GPU memory so disk-load isn't conflated with token speed
        warmup_resp = client.post(
            "/api/generate",
            json={
                "model": coder_model,
                "prompt": "hi",
                "stream": False,
                "think": False,
                "keep_alive": config.workers.coder.keep_alive,
                "options": {
                    "num_predict": 1,
                    "num_ctx": 4096,
                    "temperature": 0.0,
                },
            },
        )
        assert warmup_resp.status_code == 200, f"Warmup failed: {warmup_resp.text}"

        # Verify 100% Metal GPU offloading is active via /api/ps (zero CPU layer spill)
        ps_resp = client.get("/api/ps")
        assert ps_resp.status_code == 200
        running_models = ps_resp.json().get("models", [])
        coder_proc = next((m for m in running_models if m.get("name") == coder_model), None)
        assert coder_proc is not None, f"Expected '{coder_model}' to be resident in Ollama /api/ps"
        total_size = coder_proc.get("size", 0)
        vram_size = coder_proc.get("size_vram", 0)
        assert vram_size > 0 and vram_size == total_size, (
            f"Expected 100% Metal GPU offloading for '{coder_model}', "
            f"got size_vram={vram_size} vs total size={total_size}"
        )

        # Measure 50-token coding inference latency on Metal GPU with think=False
        start_wall = time.perf_counter()
        bench_resp = client.post(
            "/api/generate",
            json={
                "model": coder_model,
                "prompt": "Write a Python function `fibonacci(n: int) -> list[int]` with type hints:",
                "stream": False,
                "think": False,
                "keep_alive": config.workers.coder.keep_alive,
                "options": {
                    "num_predict": 50,
                    "num_ctx": 4096,
                    "temperature": 0.0,
                },
            },
        )
        elapsed_wall = time.perf_counter() - start_wall

    assert bench_resp.status_code == 200, f"Inference benchmark failed: {bench_resp.text}"
    bench_data = bench_resp.json()
    eval_count = bench_data.get("eval_count", 0)
    eval_duration_s = bench_data.get("eval_duration", 0) / 1e9
    tok_per_sec = (eval_count / eval_duration_s) if eval_duration_s > 0 else 0.0

    print(
        f"\n[Metal GPU Benchmark] model={coder_model} tokens={eval_count} "
        f"wall={elapsed_wall:.2f}s speed={tok_per_sec:.1f} tok/s vram={vram_size / 1e9:.2f}GB (100% GPU)"
    )
    assert eval_count >= 40, f"Expected ~50 generated tokens, got {eval_count}"
    assert tok_per_sec >= 9.0, (
        f"Token throughput ({tok_per_sec:.1f} tok/s) indicates CPU/swap fallback instead of Metal GPU."
    )
    assert elapsed_wall < 6.0, (
        f"50-token generation on '{coder_model}' took {elapsed_wall:.2f}s "
        f"({tok_per_sec:.1f} tok/s), exceeding the 6.0s M5 MacBook Air Metal GPU target."
    )


def test_config_limits() -> None:
    """Validate orchestrator_config.yaml against Pydantic schemas, sysctl GPU limit, and safety guardrails."""
    assert Path(DEFAULT_CONFIG_PATH).is_file(), "config/orchestrator_config.yaml does not exist"
    config = load_orchestrator_config()

    # 1. Hardware & macOS wired memory check
    assert config.hardware.gpu_wired_limit_gb == 12.5
    assert config.hardware.gpu_wired_limit_mb == 12800
    assert config.hardware.max_loaded_models == 1

    sysctl_proc = subprocess.run(
        ["sysctl", "-n", "iogpu.wired_limit_mb"],
        capture_output=True,
        text=True,
        check=False,
    )
    if sysctl_proc.returncode == 0 and sysctl_proc.stdout.strip().isdigit():
        kernel_wired_mb = int(sysctl_proc.stdout.strip())
        assert kernel_wired_mb >= config.hardware.gpu_wired_limit_mb, (
            f"macOS iogpu.wired_limit_mb ({kernel_wired_mb}) is lower than "
            f"configured gpu_wired_limit_mb ({config.hardware.gpu_wired_limit_mb})"
        )

    # 2. Architect policy: ANY Gemini model available in Antigravity IS the decision-maker; local workers are NOT
    assert config.architect.provider == "antigravity_host"
    assert config.architect.model_family == "gemini"
    assert config.architect.is_decision_maker is True
    assert config.architect.allowed_models == ["*"]
    assert config.architect.is_model_allowed("gemini-4-carbon") is True
    assert config.architect.is_model_allowed("gemini-3.8-flash") is True
    assert config.architect.is_model_allowed("gemini-future-ultra") is True
    assert config.architect.is_model_allowed("qwen314b-32k:latest") is False

    # 3. Worker baselines (coder supports "*" = ANY coding domain, elastic 4K->16K anti-freeze context)
    assert config.workers.coder.model_id == "qwen314b-32k:latest"
    assert config.workers.coder.domains == ["*"]
    assert config.workers.coder.allow_decision_making is False
    assert config.workers.coder.default_context == 4096
    assert config.workers.coder.max_context == 16384
    assert config.hardware.max_cpu_threads == 4
    assert config.workers.coder.quant == "Q4_K_M"
    assert config.workers.coder.think is False

    assert config.workers.vision.model_id == "qwen3-vl:8b"
    assert config.workers.vision.allow_decision_making is False
    assert config.workers.vision.default_context == 8192
    assert config.workers.vision.max_context == 24576
    assert config.workers.vision.quant == "Q4_K_M"

    # 4. Negative guardrail checks
    with Path(DEFAULT_CONFIG_PATH).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    # Guardrail A1: Disabling decision-making on the Antigravity architect must fail
    bad_arch = copy.deepcopy(raw)
    bad_arch["architect"]["is_decision_maker"] = False
    with pytest.raises(ValidationError, match="is_decision_maker=True"):
        OrchestratorConfig.model_validate(bad_arch)

    # Guardrail A2: Enabling decision-making on any local worker must fail
    bad_worker_dm = copy.deepcopy(raw)
    bad_worker_dm["workers"]["coder"]["allow_decision_making"] = True
    with pytest.raises(ValidationError, match="Local worker decision-making is strictly forbidden"):
        OrchestratorConfig.model_validate(bad_worker_dm)

    # Guardrail A3: Putting a local worker model in architect.allowed_models must fail
    bad_arch_local = copy.deepcopy(raw)
    bad_arch_local["architect"]["allowed_models"] = ["qwen314b-32k:latest"]
    with pytest.raises(ValidationError, match="Local worker model"):
        OrchestratorConfig.model_validate(bad_arch_local)

    # Guardrail B: Loading 2 models concurrently (9.3 + 6.2 + 1.5 = 17.0 GB > 12.5 GB) must fail
    bad_concurrency = copy.deepcopy(raw)
    bad_concurrency["hardware"]["max_loaded_models"] = 2
    with pytest.raises(ValidationError, match="exceeding gpu_wired_limit_gb"):
        OrchestratorConfig.model_validate(bad_concurrency)

    # Guardrail C: Deprecated qwen2.5-coder must fail
    bad_coder = copy.deepcopy(raw)
    bad_coder["workers"]["coder"]["model_id"] = "qwen2.5-coder:14b"
    with pytest.raises(ValidationError, match="deprecated"):
        OrchestratorConfig.model_validate(bad_coder)
