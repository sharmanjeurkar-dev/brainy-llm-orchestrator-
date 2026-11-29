"""Origin-aware session tracking, deterministic worker selection, and origin-tailored formatting."""

from __future__ import annotations

import re
import uuid
from typing import get_args

from fastapi.responses import JSONResponse, PlainTextResponse, Response

from gateway.schemas import (
    AntigravityOriginResponse,
    ChatCompletionChoice,
    ChatCompletionChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
    OrchestratorConfig,
    OriginType,
    SessionRecord,
    WorkerModelConfig,
    WorkspaceFileUpdate,
)

VALID_ORIGINS: frozenset[str] = frozenset(get_args(OriginType))

# Matches fenced code blocks optionally annotated with language and path:
# e.g. ```python:gateway/app.py or ```tsx src/Badge.tsx or comment header inside block
_FENCED_BLOCK_RE = re.compile(
    r"```(?P<header>[^\n`]*)\n(?P<body>.*?)```",
    re.DOTALL,
)
_INLINE_FILE_COMMENT_RE = re.compile(
    r"^\s*(?:#|//|/\*+|<!--)\s*(?:file|filepath|path)\s*:\s*(?P<path>[^\s*>-]+)",
    re.IGNORECASE,
)
_PROMPT_PATH_RE = re.compile(
    r"(?:^|[\s`'\"])(?P<path>(?:[a-zA-Z0-9_.-]+/)+[a-zA-Z0-9_.-]+\.[a-zA-Z0-9]+)(?:$|[\s`'\",.:;])"
)


def resolve_origin(origin_header: str | None) -> OriginType:
    """Normalize and validate `X-Origin-Client` header (defaults to 'ide' for standard OpenAI SDKs)."""
    if origin_header is None or not origin_header.strip():
        return "ide"
    normalized = origin_header.strip().lower()
    if normalized not in VALID_ORIGINS:
        raise ValueError(
            f"Unsupported X-Origin-Client '{origin_header}'. "
            f"Expected one of {sorted(VALID_ORIGINS)}."
        )
    return normalized  # type: ignore[return-value]


class OriginSessionStore:
    """In-memory registry binding incoming requests to `(session_id, origin_id)`."""

    def __init__(self) -> None:
        self._sessions: dict[str, SessionRecord] = {}

    def track(
        self,
        origin_id: OriginType,
        session_id: str | None = None,
        model_id: str | None = None,
    ) -> SessionRecord:
        """Create or update a tracked session while enforcing origin affinity."""
        resolved_id = (session_id or "").strip() or f"sess_{uuid.uuid4().hex[:12]}"
        existing = self._sessions.get(resolved_id)
        if existing is None:
            record = SessionRecord(
                session_id=resolved_id,
                origin_id=origin_id,
                request_count=1,
                last_model=model_id,
            )
            self._sessions[resolved_id] = record
            return record

        if existing.origin_id != origin_id:
            raise ValueError(
                f"Session '{resolved_id}' belongs to origin '{existing.origin_id}', "
                f"cannot dispatch to mismatched origin '{origin_id}'."
            )
        existing.request_count += 1
        if model_id:
            existing.last_model = model_id
        return existing

    def get(self, session_id: str) -> SessionRecord | None:
        """Look up a tracked session by ID."""
        return self._sessions.get(session_id)


def resolve_worker_model(
    request: ChatCompletionRequest,
    config: OrchestratorConfig,
    domain: str = "auto",
) -> WorkerModelConfig:
    """Deterministically select the local worker from config (zero local LLM decision-making)."""
    requested = request.model.strip().lower()
    domain_norm = domain.strip().upper()
    has_images = any(bool(msg.extracted_images()) for msg in request.messages)

    if (
        requested in {config.workers.vision.model_id.lower(), "vision"}
        or domain_norm in {"VISION", "UI_AUDIT"}
        or (requested == "auto" and has_images)
    ):
        return config.workers.vision

    if requested in {config.workers.coder.model_id.lower(), "coder", "auto"} or domain_norm != "VISION":
        if requested not in {
            config.workers.coder.model_id.lower(),
            config.workers.vision.model_id.lower(),
            "auto",
            "coder",
            "vision",
        }:
            raise ValueError(
                f"Unknown local worker model '{request.model}'. "
                f"Available workers: '{config.workers.coder.model_id}', '{config.workers.vision.model_id}'."
            )
        return config.workers.coder

    return config.workers.coder


def extract_workspace_files(
    assistant_text: str,
    prompt_text: str = "",
    explicit_targets: list[str] | None = None,
) -> list[WorkspaceFileUpdate]:
    """Extract target workspace file paths and code payloads for Antigravity workspace sync."""
    updates: list[WorkspaceFileUpdate] = []
    explicit_list = [p.strip() for p in (explicit_targets or []) if p.strip()]
    prompt_paths = [m.group("path") for m in _PROMPT_PATH_RE.finditer(prompt_text)]
    fallback_paths = explicit_list or prompt_paths

    blocks = list(_FENCED_BLOCK_RE.finditer(assistant_text))
    for idx, match in enumerate(blocks):
        header = match.group("header").strip()
        body = match.group("body")
        language: str | None = None
        detected_path: str | None = None

        if ":" in header:
            lang_part, path_part = header.split(":", 1)
            language = lang_part.strip() or None
            detected_path = path_part.strip() or None
        elif " " in header:
            lang_part, path_part = header.split(None, 1)
            language = lang_part.strip() or None
            if "/" in path_part or "." in path_part:
                detected_path = path_part.strip()
        elif header:
            if "/" in header or "." in header:
                detected_path = header
            else:
                language = header

        body_lines = body.splitlines()
        if detected_path is None and body_lines:
            comment_match = _INLINE_FILE_COMMENT_RE.match(body_lines[0])
            if comment_match:
                detected_path = comment_match.group("path")
                body = "\n".join(body_lines[1:])

        if detected_path is None and idx < len(fallback_paths):
            detected_path = fallback_paths[idx]

        if detected_path:
            updates.append(
                WorkspaceFileUpdate(
                    path=detected_path,
                    language=language,
                    content=body.strip("\n"),
                )
            )

    if not updates and fallback_paths:
        updates.append(
            WorkspaceFileUpdate(
                path=fallback_paths[0],
                language=None,
                content=assistant_text.strip(),
            )
        )

    return updates


def format_terminal_text(assistant_text: str) -> str:
    """Format completion output as clean terminal stdout text for `X-Origin-Client: cli`."""
    return assistant_text.strip() + "\n"


def dispatch_origin_response(
    *,
    session: SessionRecord,
    model_id: str,
    assistant_text: str,
    prompt_text: str,
    usage: ChatCompletionUsage,
    explicit_targets: list[str] | None = None,
) -> Response:
    """Construct the origin-tailored HTTP response while attaching session & origin headers."""
    headers = {
        "X-Origin-Client": session.origin_id,
        "X-Session-ID": session.session_id,
    }

    if session.origin_id == "cli":
        return PlainTextResponse(
            content=format_terminal_text(assistant_text),
            headers=headers,
        )

    choice = ChatCompletionChoice(
        index=0,
        message=ChatCompletionChoiceMessage(content=assistant_text),
        finish_reason="stop",
    )

    if session.origin_id == "antigravity":
        file_updates = extract_workspace_files(
            assistant_text=assistant_text,
            prompt_text=prompt_text,
            explicit_targets=explicit_targets,
        )
        payload = AntigravityOriginResponse(
            session_id=session.session_id,
            model=model_id,
            target_files=file_updates,
            choices=[choice],
            usage=usage,
        )
        return JSONResponse(content=payload.model_dump(), headers=headers)

    standard_payload = ChatCompletionResponse(
        model=model_id,
        choices=[choice],
        usage=usage,
    )
    return JSONResponse(content=standard_payload.model_dump(), headers=headers)
