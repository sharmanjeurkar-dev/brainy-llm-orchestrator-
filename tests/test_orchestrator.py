"""Milestone 3 verification tests: Antigravity architectural contracts, cross-layer checks, and domain routing."""

from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from agents.orchestrator import (
    build_architect_contract_prompt,
    classify_intent,
    decompose_contract_into_chunks,
    generate_contract,
    slice_prompt_into_rolling_chunks,
)
from gateway.mcp_server import universal_orchestrator
from gateway.schemas import ChatCompletionRequest, ChatMessage, load_orchestrator_config
from gateway.server import OllamaWorkerBackend
from tests.test_gateway import StubWorkerBackend


def _sample_order_feed_contract_dict() -> dict:
    return {
        "system_architecture": {
            "overview": "Real-time trading order feed over FastAPI WebSocket rendered in a React status badge.",
            "design_decisions": [
                "Single /ws/orders WebSocket channel pushing typed order_update payloads",
                "Heartbeat ping every 15s for connection health",
            ],
            "target_files": ["backend/order_feed.py", "ui/OrderStatusBadge.tsx"],
        },
        "backend_contract": {
            "framework": "FastAPI",
            "target_file": "backend/order_feed.py",
            "endpoints": [
                {
                    "method": "GET",
                    "path": "/api/orders/latest",
                    "request_schema": {},
                    "response_schema": {"order_id": "str", "status": "str", "price": "float"},
                }
            ],
            "websocket_events": [
                {
                    "route": "/ws/orders",
                    "event_name": "order_update",
                    "direction": "server_to_client",
                    "payload_schema": {"order_id": "str", "status": "str", "price": "float"},
                }
            ],
            "require_heartbeat": True,
            "require_reconnect_safety": True,
        },
        "ui_contract": {
            "framework": "react_tailwind_ts",
            "target_file": "ui/OrderStatusBadge.tsx",
            "component_name": "OrderStatusBadge",
            "props_schema": {"wsBaseUrl": "string"},
            "state_hierarchy": ["connectionState", "latestOrder"],
            "api_endpoints": ["/api/orders/latest"],
            "websocket_urls": ["ws://localhost:8000/ws/orders"],
            "event_listeners": ["order_update"],
        },
    }


def test_contract_generation() -> None:
    """Task 3.1: Verify contract generation, cross-domain route/event sync, and anti-freeze elastic context."""
    prompt = "Create live trading order feed with WebSocket and React badge"

    # 1. Simulate Antigravity Gemini Architect callback returning fenced JSON contract
    def gemini_architect_bridge(architect_prompt: str) -> str:
        assert prompt in architect_prompt
        assert "SystemContract" in architect_prompt or "backend_contract" in architect_prompt
        return "```json\n" + json.dumps(_sample_order_feed_contract_dict()) + "\n```"

    contract = generate_contract(prompt, architect_callable=gemini_architect_bridge)
    assert contract.backend_contract is not None
    assert contract.ui_contract is not None

    # Verify backend WebSocket path matches UI WebSocket URL path
    be_ws_paths = {ev.route for ev in contract.backend_contract.websocket_events}
    assert "/ws/orders" in be_ws_paths
    assert any(url.endswith("/ws/orders") for url in contract.ui_contract.websocket_urls)

    # 2. Mismatched WebSocket URL between backend and UI must be rejected automatically
    bad_ws_url = copy.deepcopy(_sample_order_feed_contract_dict())
    bad_ws_url["ui_contract"]["websocket_urls"] = ["ws://localhost:8000/ws/wrong_channel"]
    with pytest.raises(ValidationError, match="Contract mismatch: ui_contract WebSocket URL"):
        generate_contract(prompt, contract_payload=bad_ws_url)

    # 3. Mismatched event listener name between backend and UI must be rejected automatically
    bad_event = copy.deepcopy(_sample_order_feed_contract_dict())
    bad_event["ui_contract"]["event_listeners"] = ["trade_event"]
    with pytest.raises(ValidationError, match="Contract mismatch: ui_contract listens for event"):
        generate_contract(prompt, contract_payload=bad_event)

    # 4. General coding contract supports non-web/ML domains (e.g., Rust CLI / SQL)
    cli_contract = generate_contract(
        "Build a SQL log compaction script",
        contract_payload={
            "system_architecture": {
                "overview": "Standalone SQLite WAL compaction CLI utility.",
                "target_files": ["scripts/compact_db.py"],
            },
            "general_coding_contract": {
                "language": "python",
                "target_file": "scripts/compact_db.py",
                "entrypoints": ["compact_database(db_path: str) -> int"],
                "io_contract": {"db_path": "str", "reclaimed_bytes": "int"},
                "constraints": ["Use contextlib.closing"],
            },
        },
    )
    assert cli_contract.general_coding_contract is not None

    # 5. Verify elastic context sizing & anti-freeze guardrails prevent 32K VRAM spike on 14B
    config = load_orchestrator_config()
    small_req = ChatCompletionRequest(
        model=config.workers.coder.model_id,
        messages=[ChatMessage(role="user", content="Write a 10-line helper")],
    )
    assert OllamaWorkerBackend.compute_elastic_context(config.workers.coder, small_req) == 4096

    medium_req = ChatCompletionRequest(
        model=config.workers.coder.model_id,
        messages=[ChatMessage(role="user", content="x" * 10000)],
    )
    assert OllamaWorkerBackend.compute_elastic_context(config.workers.coder, medium_req) == 8192

    # Ensure build_architect_contract_prompt produces valid schema guidance
    arch_prompt = build_architect_contract_prompt(prompt)
    assert "backend_contract" in arch_prompt and "ui_contract" in arch_prompt

    # 6. Verify multi-domain contract is sliced into context-bounded chunks (<4096 each) + ReviewPacket
    chunks = decompose_contract_into_chunks(contract, has_images=True)
    assert [c.domain for c in chunks] == ["VISION", "BACKEND", "UI"]
    assert chunks[0].worker_model == config.workers.vision.model_id
    assert chunks[0].allocated_context_window == 8192
    assert chunks[1].worker_model == config.workers.coder.model_id
    assert chunks[1].allocated_context_window == 4096
    assert "UIContract" not in chunks[1].scoped_prompt  # Backend chunk never gets bloated with UI spec
    assert chunks[2].allocated_context_window == 4096
    assert "BackendContract" not in chunks[2].scoped_prompt  # UI chunk never gets bloated with Backend spec


async def test_chunked_execution_and_architect_review_packet() -> None:
    """Verify `universal_orchestrator` executes sliced chunks and returns an Architect ReviewPacket."""
    config = load_orchestrator_config()
    stub = StubWorkerBackend()
    contract_str = json.dumps(_sample_order_feed_contract_dict())

    res = await universal_orchestrator(
        prompt="Implement live trading order feed",
        domain="HYBRID",
        contract_json=contract_str,
        config=config,
        backend=stub,
    )
    assert res["status"] == "awaiting_architect_review"
    assert len(res["chunks"]) == 2
    assert res["review_packet"]["requires_architect_review"] is True
    assert res["review_packet"]["total_chunks"] == 2
    assert any("match BackendContract 100%" in item for item in res["review_packet"]["review_checklist"])

    # Verify non-FastAPI/non-React stacks (e.g., Spring Boot + Vue + TensorFlow) validate cleanly
    polyglot_contract = generate_contract(
        "Build Spring Boot + Vue + TensorFlow service",
        contract_payload={
            "system_architecture": {"overview": "Polyglot enterprise stack."},
            "backend_contract": {
                "language": "java",
                "framework": "Spring Boot",
                "target_file": "src/main/java/OrderController.java",
                "endpoints": [{"method": "POST", "path": "/api/v1/orders"}],
            },
            "ml_contract": {
                "language": "python",
                "framework": "tensorflow",
                "target_file": "ml/tf_forecaster.py",
                "model_class_name": "PriceForecaster",
                "input_shape": [32, 20, 8],
                "output_shape": [32, 1],
            },
            "ui_contract": {
                "language": "typescript",
                "framework": "Vue 3",
                "target_file": "ui/OrderView.vue",
                "component_name": "OrderView",
                "api_endpoints": ["/api/v1/orders"],
            },
        },
    )
    assert polyglot_contract.backend_contract is not None
    assert polyglot_contract.backend_contract.framework == "Spring Boot"
    assert polyglot_contract.ui_contract is not None
    assert polyglot_contract.ui_contract.framework == "Vue 3"

    # Verify a 10K+ token prompt (~32,000 chars) flows task-by-task inside 4096-token buckets without overload
    huge_10k_token_prompt = ("Implement endpoint section with validation rules.\n" * 650)
    rolling = slice_prompt_into_rolling_chunks(
        huge_10k_token_prompt,
        domain="BACKEND",
        target_file="backend/big_service.py",
        config=config,
    )
    assert len(rolling) >= 6
    assert all(c.allocated_context_window == 4096 for c in rolling)

    huge_res = await universal_orchestrator(
        prompt=huge_10k_token_prompt,
        domain="BACKEND",
        target_files=["backend/big_service.py"],
        config=config,
        backend=stub,
    )
    assert huge_res["tasks_executed"] == len(rolling)


def test_domain_classification() -> None:
    """Task 3.2: Verify zero-LLM deterministic intent classification across all domains."""
    r_backend = classify_intent("Write a FastAPI WebSocket pinger")
    assert r_backend.domain == "BACKEND"
    assert r_backend.requires_vision is False

    r_ml = classify_intent("Build a PyTorch Lightning temporal transformer module")
    assert r_ml.domain == "ML"

    r_ui = classify_intent("Create a React status badge from this screenshot")
    assert r_ui.domain == "UI"
    assert r_ui.requires_vision is True

    r_hybrid = classify_intent("Build a full telemetry dashboard with live broker socket")
    assert r_hybrid.domain == "HYBRID"
    assert set(r_hybrid.active_tracks) == {"BACKEND", "UI"}

    r_vision_only = classify_intent("Extract visual layout tokens", files=["mockup.png"])
    assert r_vision_only.domain == "VISION"
    assert r_vision_only.requires_vision is True

    r_general = classify_intent("Write a Bash script to rotate nginx logs and compress old archives")
    assert r_general.domain == "GENERAL_CODE"
