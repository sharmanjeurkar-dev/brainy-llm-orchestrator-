"""FastAPI OpenAI-compatible Universal Gateway Server (`/v1/models`, `/v1/chat/completions`)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response, StreamingResponse

from gateway.router import (
    OriginSessionStore,
    dispatch_origin_response,
    resolve_origin,
    resolve_worker_model,
)
from gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionUsage,
    ModelDescriptor,
    ModelListResponse,
    OrchestratorConfig,
    SessionRecord,
    WorkerModelConfig,
    load_orchestrator_config,
)


@dataclass
class BackendCompletionResult:
    """Normalized generation output returned by an Ollama execution backend."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class WorkerBackend(Protocol):
    """Protocol allowing real Ollama execution in production and deterministic injection in unit tests."""

    async def chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> BackendCompletionResult: ...

    def stream_chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str]: ...


class OllamaWorkerBackend:
    """Production async Ollama client with elastic context sizing, VRAM lock, and CPU thread cap."""

    def __init__(self, config: OrchestratorConfig) -> None:
        self._base_url = config.hardware.ollama_base_url
        self._max_cpu_threads = config.hardware.max_cpu_threads
        self._semaphore = asyncio.Semaphore(config.hardware.max_loaded_models)

    @staticmethod
    def compute_elastic_context(
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> int:
        """Select the smallest safe power-of-two context bucket so 16 GB RAM never swaps or freezes."""
        prompt_chars = sum(len(m.text_content()) for m in request.messages)
        estimated_prompt_tokens = (prompt_chars // 3) + 256
        desired_output = request.max_tokens if request.max_tokens is not None else 1536
        needed = estimated_prompt_tokens + desired_output

        bucket = worker.default_context
        while bucket < needed and bucket < worker.max_context:
            bucket = min(bucket * 2, worker.max_context)
        return min(bucket, worker.max_context)

    def _build_ollama_payload(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        ollama_messages: list[dict[str, Any]] = []
        for msg in request.messages:
            entry: dict[str, Any] = {
                "role": msg.role,
                "content": msg.text_content(),
            }
            imgs = msg.extracted_images()
            if imgs:
                entry["images"] = imgs
            ollama_messages.append(entry)

        elastic_ctx = self.compute_elastic_context(worker, request)
        options: dict[str, Any] = {
            "num_ctx": elastic_ctx,
            "num_thread": self._max_cpu_threads,
            "temperature": request.temperature if request.temperature is not None else worker.temperature,
        }
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens

        return {
            "model": worker.model_id,
            "messages": ollama_messages,
            "stream": stream,
            "think": request.think if request.think is not None else worker.think,
            "keep_alive": worker.keep_alive,
            "options": options,
        }

    async def chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> BackendCompletionResult:
        payload = self._build_ollama_payload(worker, request, stream=False)
        async with self._semaphore:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=180.0) as client:
                resp = await client.post("/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()

        message_obj = data.get("message") or {}
        return BackendCompletionResult(
            content=str(message_obj.get("content", "")),
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
        )

    async def stream_chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str]:
        payload = self._build_ollama_payload(worker, request, stream=True)
        async with self._semaphore:
            async with httpx.AsyncClient(base_url=self._base_url, timeout=180.0) as client:
                async with client.stream("POST", "/api/chat", json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        token = (chunk.get("message") or {}).get("content", "")
                        if token:
                            yield str(token)


def create_app(
    config: OrchestratorConfig | None = None,
    backend: WorkerBackend | None = None,
) -> FastAPI:
    """Create and configure the Universal Gateway FastAPI application."""
    resolved_config = config or load_orchestrator_config()
    resolved_backend: WorkerBackend = backend or OllamaWorkerBackend(resolved_config)
    session_store = OriginSessionStore()

    gateway_app = FastAPI(
        title="Universal Hybrid AI Orchestration Gateway",
        version="0.2.0",
        description="OpenAI-compatible local gateway with Prompt-Origin Affinity for CLI, Antigravity, and IDE.",
    )
    gateway_app.state.config = resolved_config
    gateway_app.state.backend = resolved_backend
    gateway_app.state.sessions = session_store

    @gateway_app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "architect_family": resolved_config.architect.model_family,
            "coder_worker": resolved_config.workers.coder.model_id,
            "vision_worker": resolved_config.workers.vision.model_id,
        }

    @gateway_app.get("/v1/models", response_model=ModelListResponse)
    async def list_models() -> ModelListResponse:
        now_ts = int(time.time())
        return ModelListResponse(
            data=[
                ModelDescriptor(
                    id="antigravity-gemini-architect",
                    created=now_ts,
                    owned_by=resolved_config.architect.provider,
                    role="architect",
                ),
                ModelDescriptor(
                    id=resolved_config.workers.coder.model_id,
                    created=now_ts,
                    owned_by="ollama_local",
                    role="coder",
                ),
                ModelDescriptor(
                    id=resolved_config.workers.vision.model_id,
                    created=now_ts,
                    owned_by="ollama_local",
                    role="vision",
                ),
            ]
        )

    @gateway_app.get("/v1/sessions/{session_id}", response_model=SessionRecord)
    async def get_session(session_id: str) -> SessionRecord:
        record = session_store.get(session_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return record

    @gateway_app.post("/v1/chat/completions")
    async def chat_completions(
        body: ChatCompletionRequest,
        x_origin_client: str | None = Header(default=None, alias="X-Origin-Client"),
        x_session_id: str | None = Header(default=None, alias="X-Session-ID"),
    ) -> Response:
        try:
            origin = resolve_origin(x_origin_client)
            worker = resolve_worker_model(body, resolved_config)
            session = session_store.track(
                origin_id=origin,
                session_id=x_session_id,
                model_id=worker.model_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if body.stream:
            headers = {
                "X-Origin-Client": session.origin_id,
                "X-Session-ID": session.session_id,
            }
            if session.origin_id == "cli":
                return StreamingResponse(
                    resolved_backend.stream_chat(worker, body),
                    media_type="text/plain; charset=utf-8",
                    headers=headers,
                )

            stream_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"

            async def sse_generator() -> AsyncIterator[str]:
                async for token in resolved_backend.stream_chat(worker, body):
                    chunk_obj = {
                        "id": stream_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": worker.model_id,
                        "choices": [{"index": 0, "delta": {"content": token}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk_obj)}\n\n"
                done_obj = {
                    "id": stream_id,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": worker.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(done_obj)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                sse_generator(),
                media_type="text/event-stream",
                headers=headers,
            )

        try:
            result = await resolved_backend.chat(worker, body)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Local worker execution failed: {exc}") from exc

        usage = ChatCompletionUsage(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.prompt_tokens + result.completion_tokens,
        )
        prompt_text = "\n".join(m.text_content() for m in body.messages if m.role == "user")

        return dispatch_origin_response(
            session=session,
            model_id=worker.model_id,
            assistant_text=result.content,
            prompt_text=prompt_text,
            usage=usage,
            explicit_targets=body.target_files,
        )

    return gateway_app


app = create_app()


if __name__ == "__main__":
    uvicorn.run("gateway.server:app", host="127.0.0.1", port=8000, reload=False)
