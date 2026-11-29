"""Milestone 3 verification tests: Antigravity-native contracts, stack-agnostic validation, and routing."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import ValidationError

from agents.orchestrator import (
    DomainCategory,
    build_antigravity_classification_prompt,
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


def _sample_order_feed_contract_dict() -> dict[str, Any]:
    return {
        "system_architecture": {
            "overview": "Real-time trading order feed over WebSocket rendered in a frontend status badge.",
            "design_decisions": [
                "Single /ws/orders channel pushing typed order_update payloads",
                "Heartbeat ping every 15s for connection health",
            ],
            "target_files": ["backend/order_feed.py", "ui/OrderStatusBadge.tsx"],
        },
        "backend_contract": {
            "language": "python",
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
            "language": "typescript",
            "framework": "React",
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
    """Task 3.1: Verify Antigravity contract validation, cross-domain sync, and polyglot stack support."""
    prompt = "Create live trading order feed with WebSocket and status badge"

    # 1. Validate contract passed down from Antigravity host
    fenced_contract = "```json\n" + json.dumps(_sample_order_feed_contract_dict()) + "\n```"
    contract = generate_contract(prompt, contract_payload=fenced_contract)
    assert contract.backend_contract is not None
    assert contract.ui_contract is not None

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

    # 4. Verify ANY stack / ML model / language works (Spring Boot + XGBoost + Flutter + Rust)
    polyglot = generate_contract(
        "Enterprise polyglot system",
        contract_payload={
            "system_architecture": {"overview": "Spring Boot API + XGBoost scorer + Flutter client + Rust CLI."},
            "backend_contract": {
                "language": "java",
                "framework": "Spring Boot",
                "target_file": "src/main/java/OrderController.java",
                "endpoints": [{"method": "POST", "path": "/api/v1/score"}],
            },
            "ml_contract": {
                "language": "python",
                "framework": "xgboost",
                "target_file": "ml/credit_risk_xgb.py",
                "model_class_name": "CreditRiskBooster",
                "input_shape": ["N", 24],
                "output_shape": ["N", 1],
                "loss_criterion": "binary:logistic",
            },
            "ui_contract": {
                "language": "dart",
                "framework": "Flutter",
                "target_file": "lib/screens/score_card.dart",
                "component_name": "ScoreCardScreen",
                "api_endpoints": ["/api/v1/score"],
            },
            "general_coding_contract": {
                "language": "rust",
                "framework": "clap",
                "target_file": "cli/src/main.rs",
                "entrypoints": ["fn main()"],
            },
        },
    )
    assert polyglot.backend_contract is not None and polyglot.backend_contract.framework == "Spring Boot"
    assert polyglot.ml_contract is not None and polyglot.ml_contract.framework == "xgboost"
    assert polyglot.ui_contract is not None and polyglot.ui_contract.framework == "Flutter"
    assert polyglot.general_coding_contract is not None and polyglot.general_coding_contract.language == "rust"

    # 5. Verify elastic context sizing & chunk isolation
    config = load_orchestrator_config()
    small_req = ChatCompletionRequest(
        model=config.workers.coder.model_id,
        messages=[ChatMessage(role="user", content="Write a 10-line helper")],
    )
    assert OllamaWorkerBackend.compute_elastic_context(config.workers.coder, small_req) == 4096

    chunks = decompose_contract_into_chunks(contract, has_images=True)
    assert [c.domain for c in chunks] == ["VISION", "BACKEND", "UI"]
    assert chunks[0].worker_model == config.workers.vision.model_id
    assert chunks[1].allocated_context_window == 4096
    assert "UIContract" not in chunks[1].scoped_prompt
    assert "BackendContract" not in chunks[2].scoped_prompt

    assert "SystemContract" in build_architect_contract_prompt(prompt) or "backend_contract" in build_architect_contract_prompt(prompt)


async def test_chunked_execution_and_architect_review_packet() -> None:
    """Verify `universal_orchestrator` slices all domains into 4K rolling tasks and returns a ReviewPacket."""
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

    # Verify 10K+ token prompt flows continuously task-by-task inside 4096-token buckets across ALL domains
    huge_10k_token_prompt = ("Implement module section with validation rules.\n" * 650)
    for dom in ("BACKEND", "UI", "ML", "HYBRID", "GENERAL_CODE"):
        rolling = slice_prompt_into_rolling_chunks(
            huge_10k_token_prompt,
            domain=dom,  # type: ignore[arg-type]
            target_file=f"out/{dom.lower()}.txt",
            config=config,
        )
        assert len(rolling) >= 6
        assert all(c.allocated_context_window == 4096 and c.domain == dom for c in rolling)


@pytest.mark.parametrize(
    ("prompt", "files", "antigravity_decision", "expected_domain", "expected_vision", "expected_worker"),
    [
        (
            "Write a Django or Spring Boot order microservice",
            None,
            {"domain": "BACKEND", "active_tracks": ["BACKEND"], "requires_vision": False},
            "BACKEND",
            False,
            "qwen314b-32k:latest",
        ),
        (
            "Train an XGBoost / ResNet / JAX model for churn prediction",
            None,
            {"domain": "ML", "active_tracks": ["ML"], "requires_vision": False},
            "ML",
            False,
            "qwen314b-32k:latest",
        ),
        (
            "Create a status badge component from this screenshot",
            ["mockup.png"],
            {"domain": "UI", "active_tracks": ["UI"], "requires_vision": True},
            "UI",
            True,
            "qwen314b-32k:latest",
        ),
        (
            "Build a full telemetry dashboard with live broker socket",
            None,
            {"domain": "HYBRID", "active_tracks": ["BACKEND", "UI"], "requires_vision": False},
            "HYBRID",
            False,
            "qwen314b-32k:latest",
        ),
        (
            "Audit spacing defects on rendered card screenshot",
            ["card.png"],
            "VISION",
            "VISION",
            True,
            "qwen3-vl:8b",
        ),
        (
            "Write a Rust CLI binary for log rotation",
            None,
            "GENERAL_CODE",
            "GENERAL_CODE",
            False,
            "qwen314b-32k:latest",
        ),
    ],
)
def test_domain_classification(
    prompt: str,
    files: list[str] | None,
    antigravity_decision: DomainCategory | dict[str, Any],
    expected_domain: DomainCategory,
    expected_vision: bool,
    expected_worker: str,
) -> None:
    """Task 3.2: Verify Antigravity-native intent routing across arbitrary stacks/models (zero hardcoded strings)."""
    routing = classify_intent(
        prompt,
        files=files,
        antigravity_decision=antigravity_decision,
    )
    assert routing.domain == expected_domain
    assert routing.requires_vision is expected_vision
    assert routing.worker_model == expected_worker

    # Verify classification schema builder works for any prompt
    cls_prompt = build_antigravity_classification_prompt(prompt, files=files)
    assert prompt in cls_prompt

    # Verify calling without an Antigravity decision refuses to guess locally
    with pytest.raises(ValueError, match="Antigravity is the sole Decision-Maker"):
        classify_intent(prompt)
