"""Milestone 3: Stack-Agnostic Contract Schemas, Continuous Rolling Chunker & Domain Classifier."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gateway.schemas import OrchestratorConfig, WorkerModelConfig, load_orchestrator_config

DomainCategory = Literal[
    "BACKEND",
    "ML",
    "UI",
    "VISION",
    "GENERAL_CODE",
    "SYSTEM_DESIGN",
    "HYBRID",
]
ChunkDomain = Literal["VISION", "BACKEND", "ML", "UI", "GENERAL_CODE"]

_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"})
_SIGNATURE_LINE_RE = re.compile(
    r"^\s*(?:async\s+def\s+\w+|def\s+\w+|class\s+\w+|interface\s+\w+|type\s+\w+|"
    r"export\s+(?:default\s+)?(?:function|const|class|interface)\s+\w+|"
    r"(?:public|private|protected)?\s*(?:class|interface|record)\s+\w+|"
    r"@(?:app|router|GetMapping|PostMapping|RequestMapping)\b.*)",
    re.MULTILINE,
)


def _normalize_route_path(url_or_path: str) -> str:
    """Strip scheme/host from URLs like `ws://localhost:8000/ws/orders` -> `/ws/orders` for contract matching."""
    cleaned = url_or_path.strip()
    if "://" in cleaned:
        parsed = urlparse(cleaned)
        cleaned = parsed.path or "/"
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned.rstrip("/") or "/"


def _estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3 chars/token for code & JSON + framing buffer)."""
    return (len(text) // 3) + 128


def _select_context_bucket(needed_tokens: int, worker: WorkerModelConfig) -> int:
    """Pick the smallest power-of-two context bucket for a chunk; fail if it exceeds worker max_context."""
    if needed_tokens > worker.max_context:
        raise ValueError(
            f"Chunk requires ~{needed_tokens} tokens, exceeding '{worker.model_id}' "
            f"safe max_context ({worker.max_context}). Split this contract into smaller file chunks."
        )
    bucket = worker.default_context
    while bucket < needed_tokens and bucket < worker.max_context:
        bucket = min(bucket * 2, worker.max_context)
    return bucket


def extract_interface_summary(generated_text: str, max_chars: int = 750) -> str:
    """Extract compact class/function/route signatures (~200 tokens) to pass continuity into the next chunk."""
    matches = [m.group(0).strip() for m in _SIGNATURE_LINE_RE.finditer(generated_text)]
    if not matches:
        first_lines = [ln.strip() for ln in generated_text.strip().splitlines()[:6] if ln.strip()]
        summary = " | ".join(first_lines)
    else:
        summary = "\n".join(matches)
    return summary[:max_chars]


# ---------------------------------------------------------------------------
# Task 3.1: Stack-Agnostic Architectural Contract Schemas
# ---------------------------------------------------------------------------


class SystemArchitecture(BaseModel):
    """High-level architectural summary authored by the Gemini model in Antigravity."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(min_length=5)
    design_decisions: list[str] = Field(default_factory=list)
    target_files: list[str] = Field(default_factory=list)


class EndpointSpec(BaseModel):
    """HTTP / RPC endpoint specification inside `BackendContract`."""

    model_config = ConfigDict(extra="forbid")

    method: str = Field(default="GET", min_length=2)
    path: str = Field(min_length=1)
    request_schema: dict[str, str] = Field(default_factory=dict)
    response_schema: dict[str, str] = Field(default_factory=dict)


class WebSocketEventSpec(BaseModel):
    """WebSocket / real-time stream route and typed event payload contract."""

    model_config = ConfigDict(extra="forbid")

    route: str = Field(min_length=1)
    event_name: str = Field(min_length=1)
    direction: Literal["server_to_client", "client_to_server", "bidirectional"] = "server_to_client"
    payload_schema: dict[str, str] = Field(min_length=1)


class BackendContract(BaseModel):
    """Stack-agnostic Backend contract (FastAPI, Django, Flask, Spring Boot, Express, Go, Rust, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="python", min_length=1)
    framework: str = Field(
        default="FastAPI",
        min_length=1,
        description="Any backend framework: FastAPI, Django, Flask, Spring Boot, Express, NestJS, Gin, Axum, etc.",
    )
    target_file: str = Field(default="backend/app.py", min_length=1)
    endpoints: list[EndpointSpec] = Field(default_factory=list)
    websocket_events: list[WebSocketEventSpec] = Field(default_factory=list)
    require_heartbeat: bool = True
    require_reconnect_safety: bool = True

    @model_validator(mode="after")
    def ensure_non_empty_backend_spec(self) -> BackendContract:
        if not self.endpoints and not self.websocket_events:
            raise ValueError(
                "BackendContract must define at least one endpoint or real-time WebSocket event."
            )
        return self


class MLContract(BaseModel):
    """Stack-agnostic ML / Data Science contract (PyTorch, Lightning, TensorFlow, JAX, Scikit-Learn, XGBoost, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="python", min_length=1)
    framework: str = Field(
        default="pytorch",
        min_length=1,
        description="Any ML framework: pytorch, pytorch_lightning, tensorflow, keras, jax, sklearn, xgboost, etc.",
    )
    target_file: str = Field(default="ml/model.py", min_length=1)
    model_class_name: str = Field(min_length=1)
    input_shape: tuple[int | str, ...] = Field(min_length=2)
    output_shape: tuple[int | str, ...] = Field(min_length=1)
    loss_criterion: str = Field(default="MSELoss", min_length=1)
    dataloader_interface: str = Field(default="Dataset", min_length=1)


class UIContract(BaseModel):
    """Stack-agnostic Frontend/UI contract (React, Vue, Svelte, Angular, Next.js, Flutter, SwiftUI, HTML/CSS, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="typescript", min_length=1)
    framework: str = Field(
        default="react_tailwind_ts",
        min_length=1,
        description="Any UI stack: React, Vue, Svelte, Angular, Next.js, Flutter, SwiftUI, Jetpack Compose, HTML/CSS, etc.",
    )
    target_file: str = Field(default="ui/Component.tsx", min_length=1)
    component_name: str = Field(min_length=1)
    props_schema: dict[str, str] = Field(default_factory=dict)
    state_hierarchy: list[str] = Field(default_factory=list)
    api_endpoints: list[str] = Field(default_factory=list)
    websocket_urls: list[str] = Field(default_factory=list)
    event_listeners: list[str] = Field(default_factory=list)


class GeneralCodingContract(BaseModel):
    """General-purpose contract enabling ANY coding domain (CLI, SQL, Rust, C++, Go, DevOps, scripts, etc.)."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(min_length=1)
    framework: str = Field(default="standard_library", min_length=1)
    target_file: str = Field(min_length=1)
    entrypoints: list[str] = Field(min_length=1)
    io_contract: dict[str, str] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list)


class SystemContract(BaseModel):
    """Master multi-domain contract enforcing 100% cross-layer alignment before worker code generation."""

    model_config = ConfigDict(extra="forbid")

    system_architecture: SystemArchitecture
    backend_contract: BackendContract | None = None
    ml_contract: MLContract | None = None
    ui_contract: UIContract | None = None
    general_coding_contract: GeneralCodingContract | None = None

    @model_validator(mode="after")
    def validate_cross_domain_consistency(self) -> SystemContract:
        has_any = any(
            c is not None
            for c in (
                self.backend_contract,
                self.ml_contract,
                self.ui_contract,
                self.general_coding_contract,
            )
        )
        if not has_any:
            raise ValueError(
                "SystemContract must populate at least one domain contract "
                "(backend_contract, ml_contract, ui_contract, or general_coding_contract)."
            )

        # Enforce 100% alignment between BackendContract and UIContract routes & WebSocket events
        if self.backend_contract is not None and self.ui_contract is not None:
            be_ws_routes = {_normalize_route_path(ev.route) for ev in self.backend_contract.websocket_events}
            be_ws_events = {ev.event_name for ev in self.backend_contract.websocket_events}
            be_http_paths = {_normalize_route_path(ep.path) for ep in self.backend_contract.endpoints}

            for ui_ws in self.ui_contract.websocket_urls:
                norm_ui_ws = _normalize_route_path(ui_ws)
                if norm_ui_ws not in be_ws_routes:
                    raise ValueError(
                        f"Contract mismatch: ui_contract WebSocket URL '{ui_ws}' ('{norm_ui_ws}') "
                        f"does not match any backend_contract WebSocket route {sorted(be_ws_routes)}."
                    )

            for ui_ep in self.ui_contract.api_endpoints:
                norm_ui_ep = _normalize_route_path(ui_ep)
                if norm_ui_ep not in be_http_paths:
                    raise ValueError(
                        f"Contract mismatch: ui_contract API endpoint '{ui_ep}' ('{norm_ui_ep}') "
                        f"does not match any backend_contract endpoint {sorted(be_http_paths)}."
                    )

            for listener in self.ui_contract.event_listeners:
                if listener not in be_ws_events:
                    raise ValueError(
                        f"Contract mismatch: ui_contract listens for event '{listener}', "
                        f"but backend_contract emits {sorted(be_ws_events)}."
                    )

        return self


# ---------------------------------------------------------------------------
# Continuous Task-by-Task Rolling Chunk Slicer & Architect Review Handoff
# ---------------------------------------------------------------------------


class WorkChunk(BaseModel):
    """Single context-bounded unit of work sliced for continuous task-by-task GPU execution."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    order: int
    domain: ChunkDomain
    worker_model: str
    target_file: str
    scoped_prompt: str
    estimated_input_tokens: int
    max_output_tokens: int
    allocated_context_window: int


class OrchestratorReviewPacket(BaseModel):
    """Structured review bundle returned to Gemini in Antigravity so the Architect verifies every chunk."""

    model_config = ConfigDict(extra="forbid")

    requires_architect_review: bool = True
    contract_overview: str
    total_chunks: int
    chunk_summaries: list[dict[str, Any]]
    review_checklist: list[str]


def slice_prompt_into_rolling_chunks(
    prompt: str,
    *,
    domain: ChunkDomain = "GENERAL_CODE",
    target_file: str = "output.txt",
    soft_input_token_limit: int = 1800,
    max_output_tokens: int = 1536,
    config: OrchestratorConfig | None = None,
) -> list[WorkChunk]:
    """Slice large prompts (e.g., 10K+ tokens) into sequential ~4K-safe rolling tasks so VRAM never overloads."""
    resolved_config = config or load_orchestrator_config()
    worker = (
        resolved_config.workers.vision
        if domain == "VISION"
        else resolved_config.workers.coder
    )
    max_chars_per_slice = max(1200, (soft_input_token_limit - 256) * 3)

    if len(prompt) <= max_chars_per_slice:
        in_tok = _estimate_tokens(prompt) + (1024 if domain == "VISION" else 0)
        return [
            WorkChunk(
                chunk_id="chunk_01_task",
                order=1,
                domain=domain,
                worker_model=worker.model_id,
                target_file=target_file,
                scoped_prompt=prompt.strip(),
                estimated_input_tokens=in_tok,
                max_output_tokens=max_output_tokens,
                allocated_context_window=_select_context_bucket(in_tok + max_output_tokens, worker),
            )
        ]

    # Split cleanly along paragraph/line boundaries, falling back to fixed char slices for unbroken blobs
    paragraphs = prompt.splitlines(keepends=True)
    raw_slices: list[str] = []
    current_buf: list[str] = []
    current_len = 0

    for line in paragraphs:
        while len(line) > max_chars_per_slice:
            head, line = line[:max_chars_per_slice], line[max_chars_per_slice:]
            if current_buf:
                raw_slices.append("".join(current_buf).strip())
                current_buf, current_len = [], 0
            raw_slices.append(head.strip())

        if current_len + len(line) > max_chars_per_slice and current_buf:
            raw_slices.append("".join(current_buf).strip())
            current_buf = [line]
            current_len = len(line)
        else:
            current_buf.append(line)
            current_len += len(line)

    if current_buf and "".join(current_buf).strip():
        raw_slices.append("".join(current_buf).strip())

    total_parts = len(raw_slices)
    rolling_chunks: list[WorkChunk] = []
    for idx, text_part in enumerate(raw_slices, start=1):
        framed = (
            f"[CONTINUOUS TASK {idx}/{total_parts} for `{target_file}`]\n"
            f"Implement this slice cleanly so it composes with prior/subsequent slices:\n\n{text_part}"
        )
        in_tok = _estimate_tokens(framed) + 256  # +256 headroom for rolling interface summary injection
        rolling_chunks.append(
            WorkChunk(
                chunk_id=f"chunk_{idx:02d}_{domain.lower()}_part{idx}",
                order=idx,
                domain=domain,
                worker_model=worker.model_id,
                target_file=target_file,
                scoped_prompt=framed,
                estimated_input_tokens=in_tok,
                max_output_tokens=max_output_tokens,
                allocated_context_window=_select_context_bucket(in_tok + max_output_tokens, worker),
            )
        )
    return rolling_chunks


def decompose_contract_into_chunks(
    contract: SystemContract,
    *,
    has_images: bool = False,
    soft_input_token_limit: int = 1800,
    max_chunk_output_tokens: int = 1800,
    config: OrchestratorConfig | None = None,
) -> list[WorkChunk]:
    """Slice a `SystemContract` into context-bounded tasks; auto-subdivides any oversized sub-contract."""
    resolved_config = config or load_orchestrator_config()
    overview = contract.system_architecture.overview

    chunks: list[WorkChunk] = []

    def _append_or_subdivide(domain: ChunkDomain, target_file: str, raw_prompt: str, out_tokens: int) -> None:
        sub_chunks = slice_prompt_into_rolling_chunks(
            raw_prompt,
            domain=domain,
            target_file=target_file,
            soft_input_token_limit=soft_input_token_limit,
            max_output_tokens=out_tokens,
            config=resolved_config,
        )
        for sc in sub_chunks:
            next_order = len(chunks) + 1
            suffix = f"_part{sc.order}" if len(sub_chunks) > 1 else ""
            chunks.append(
                sc.model_copy(
                    update={
                        "chunk_id": f"chunk_{next_order:02d}_{domain.lower()}{suffix}",
                        "order": next_order,
                    }
                )
            )

    if has_images:
        v_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            "Extract structured UI layout, colors, spacing, and component hierarchy JSON from the attached image."
        )
        _append_or_subdivide("VISION", "vision_spec.json", v_prompt, min(1024, max_chunk_output_tokens))

    if contract.backend_contract is not None:
        be_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.backend_contract.target_file}` using "
            f"{contract.backend_contract.framework} ({contract.backend_contract.language}) "
            f"adhering strictly to this BackendContract:\n"
            f"{contract.backend_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("BACKEND", contract.backend_contract.target_file, be_prompt, max_chunk_output_tokens)

    if contract.ml_contract is not None:
        ml_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.ml_contract.target_file}` using "
            f"{contract.ml_contract.framework} ({contract.ml_contract.language}) "
            f"adhering strictly to this MLContract:\n"
            f"{contract.ml_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("ML", contract.ml_contract.target_file, ml_prompt, max_chunk_output_tokens)

    if contract.ui_contract is not None:
        ui_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.ui_contract.target_file}` using "
            f"{contract.ui_contract.framework} ({contract.ui_contract.language}) "
            f"adhering strictly to this UIContract:\n"
            f"{contract.ui_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide("UI", contract.ui_contract.target_file, ui_prompt, max_chunk_output_tokens)

    if contract.general_coding_contract is not None:
        gen_prompt = (
            f"ARCHITECTURE CONTEXT: {overview}\n"
            f"Generate ONLY `{contract.general_coding_contract.target_file}` using "
            f"{contract.general_coding_contract.framework} ({contract.general_coding_contract.language}) "
            f"adhering strictly to this contract:\n"
            f"{contract.general_coding_contract.model_dump_json(indent=2)}"
        )
        _append_or_subdivide(
            "GENERAL_CODE",
            contract.general_coding_contract.target_file,
            gen_prompt,
            max_chunk_output_tokens,
        )

    return chunks


def build_review_packet(
    contract: SystemContract,
    chunk_results: list[dict[str, Any]],
) -> OrchestratorReviewPacket:
    """Create the verification checklist returned to Gemini in Antigravity for post-worker review."""
    checklist: list[str] = [
        "Verify generated files compile cleanly without syntax or import errors.",
    ]
    if contract.backend_contract and contract.ui_contract:
        checklist.append(
            "Verify UI WebSocket URLs, REST endpoints, and event payload keys match BackendContract 100%."
        )
    if contract.ml_contract:
        checklist.append(
            f"Verify `{contract.ml_contract.model_class_name}` enforces input_shape={contract.ml_contract.input_shape} "
            f"and output_shape={contract.ml_contract.output_shape}."
        )
    return OrchestratorReviewPacket(
        requires_architect_review=True,
        contract_overview=contract.system_architecture.overview,
        total_chunks=len(chunk_results),
        chunk_summaries=[
            {
                "chunk_id": item["chunk_id"],
                "domain": item["domain"],
                "worker_model": item["worker_model"],
                "target_file": item["target_file"],
                "allocated_context_window": item["allocated_context_window"],
            }
            for item in chunk_results
        ],
        review_checklist=checklist,
    )


def build_architect_contract_prompt(user_prompt: str) -> str:
    """Build the strict JSON-schema instruction for the Antigravity Gemini Architect."""
    schema_json = json.dumps(SystemContract.model_json_schema(), indent=2)
    return (
        "You are the Antigravity Gemini Master Architect. Design a complete, unambiguous JSON "
        "SystemContract for the following engineering request before any local worker writes code.\n"
        "Any tech stack or framework (FastAPI, Django, Spring Boot, Express, React, Vue, Svelte, PyTorch, "
        "TensorFlow, Rust, Go, SQL, etc.) is supported. Ensure frontend and backend routes/events match 100%.\n\n"
        f"USER REQUEST:\n{user_prompt.strip()}\n\n"
        f"REQUIRED JSON SCHEMA:\n{schema_json}\n\n"
        "Respond with valid JSON only."
    )


def parse_and_validate_contract(raw_contract: str | dict[str, Any]) -> SystemContract:
    """Parse raw JSON (stripping optional markdown fences) and validate against `SystemContract`."""
    if isinstance(raw_contract, dict):
        return SystemContract.model_validate(raw_contract)

    cleaned = raw_contract.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed = json.loads(cleaned)
    return SystemContract.model_validate(parsed)


def generate_contract(
    prompt: str,
    *,
    contract_payload: str | dict[str, Any] | None = None,
    architect_callable: Callable[[str], str | dict[str, Any]] | None = None,
    config: OrchestratorConfig | None = None,
) -> SystemContract:
    """Validate an Antigravity-authored contract or invoke an injected Gemini architect callback."""
    resolved_config = config or load_orchestrator_config()
    if not resolved_config.architect.is_decision_maker:
        raise RuntimeError("Architect decision-making is disabled in configuration.")

    if contract_payload is not None:
        return parse_and_validate_contract(contract_payload)

    if architect_callable is not None:
        architect_prompt = build_architect_contract_prompt(prompt)
        raw_output = architect_callable(architect_prompt)
        return parse_and_validate_contract(raw_output)

    raise ValueError(
        "Contract generation requires either `contract_payload` from the Antigravity Gemini host "
        "or an `architect_callable` Gemini bridge (local Ollama models are forbidden from decision-making)."
    )


# ---------------------------------------------------------------------------
# Task 3.2: Deterministic & Host-Driven Universal Domain Classifier
# ---------------------------------------------------------------------------

_BACKEND_PATTERNS = re.compile(
    r"\b(fastapi|django|flask|spring\s*boot|express|nestjs|gin|axum|grpc|"
    r"websocket|websockets|socket|broker\s+socket|rest\s+api|endpoint|uvicorn|"
    r"asyncio|pinger|webhook|graphql|microservice|auth\s+middleware|redis)\b",
    re.IGNORECASE,
)
_ML_PATTERNS = re.compile(
    r"\b(pytorch|lightning|torch|tensorflow|keras|jax|sklearn|scikit-learn|xgboost|"
    r"tensor|transformer|tft|lstm|neural|backtest|"
    r"dataloader|loss\s+function|volatility\s+calculator|gradient|embedding|training\s+step)\b",
    re.IGNORECASE,
)
_UI_PATTERNS = re.compile(
    r"\b(react|vue|svelte|angular|next\.?js|nuxt|flutter|swiftui|tailwind|tsx|jsx|"
    r"component|badge|dashboard|button|modal|card|frontend|navbar|sidebar|css|pill|ui)\b",
    re.IGNORECASE,
)
_VISION_CUE_PATTERNS = re.compile(
    r"\b(screenshot|mockup|wireframe|image|visual\s+audit|pixel|overflowing)\b",
    re.IGNORECASE,
)
_SYSTEM_DESIGN_PATTERNS = re.compile(
    r"\b(system\s+design|architecture\s+diagram|high-level\s+design|scalability\s+plan|tradeoffs)\b",
    re.IGNORECASE,
)


class TaskRouting(BaseModel):
    """Deterministic routing result mapping a task to active tracks and safe local workers."""

    model_config = ConfigDict(extra="forbid")

    domain: DomainCategory
    active_tracks: list[str]
    requires_vision: bool = False
    worker_model: str
    vision_model: str | None = None


def classify_intent(
    prompt: str,
    files: list[str] | None = None,
    contract: SystemContract | None = None,
    config: OrchestratorConfig | None = None,
) -> TaskRouting:
    """Deterministically classify tasks in 0 ms with zero local LLM calls."""
    resolved_config = config or load_orchestrator_config()
    coder_id = resolved_config.workers.coder.model_id
    vision_id = resolved_config.workers.vision.model_id

    has_image_file = any(
        Path(f).suffix.lower() in _IMAGE_EXTENSIONS for f in (files or [])
    )
    has_vision_cue = has_image_file or bool(_VISION_CUE_PATTERNS.search(prompt))

    if contract is not None:
        contract_tracks: list[DomainCategory] = []
        if contract.backend_contract is not None:
            contract_tracks.append("BACKEND")
        if contract.ml_contract is not None:
            contract_tracks.append("ML")
        if contract.ui_contract is not None:
            contract_tracks.append("UI")
        if contract.general_coding_contract is not None:
            contract_tracks.append("GENERAL_CODE")

        domain: DomainCategory = "HYBRID" if len(contract_tracks) > 1 else contract_tracks[0]
        return TaskRouting(
            domain=domain,
            active_tracks=list(contract_tracks),
            requires_vision=has_vision_cue,
            worker_model=coder_id,
            vision_model=vision_id if has_vision_cue else None,
        )

    matched_tracks: list[DomainCategory] = []
    if _BACKEND_PATTERNS.search(prompt):
        matched_tracks.append("BACKEND")
    if _ML_PATTERNS.search(prompt):
        matched_tracks.append("ML")
    if _UI_PATTERNS.search(prompt):
        matched_tracks.append("UI")

    if len(matched_tracks) > 1:
        return TaskRouting(
            domain="HYBRID",
            active_tracks=list(matched_tracks),
            requires_vision=has_vision_cue,
            worker_model=coder_id,
            vision_model=vision_id if has_vision_cue else None,
        )

    if len(matched_tracks) == 1:
        single_domain: DomainCategory = matched_tracks[0]
        return TaskRouting(
            domain=single_domain,
            active_tracks=list(matched_tracks),
            requires_vision=has_vision_cue,
            worker_model=coder_id,
            vision_model=vision_id if has_vision_cue else None,
        )

    if has_vision_cue:
        return TaskRouting(
            domain="VISION",
            active_tracks=["VISION"],
            requires_vision=True,
            worker_model=vision_id,
            vision_model=vision_id,
        )

    if _SYSTEM_DESIGN_PATTERNS.search(prompt):
        return TaskRouting(
            domain="SYSTEM_DESIGN",
            active_tracks=["SYSTEM_DESIGN"],
            requires_vision=False,
            worker_model="antigravity-gemini-architect",
            vision_model=None,
        )

    return TaskRouting(
        domain="GENERAL_CODE",
        active_tracks=["GENERAL_CODE"],
        requires_vision=False,
        worker_model=coder_id,
        vision_model=None,
    )
