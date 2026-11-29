"""Milestone 2 verification tests: OpenAI spec conformance, origin header dispatch, and Antigravity MCP bridge."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx

from gateway.mcp_server import MCPBridgeServer, universal_orchestrator
from gateway.schemas import ChatCompletionRequest, WorkerModelConfig, load_orchestrator_config
from gateway.server import BackendCompletionResult, create_app

MCP_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "mcp_config.json"


class StubWorkerBackend:
    """Fast deterministic backend used to test routing, SSE framing, and origin formatting."""

    def __init__(self, reply: str | None = None) -> None:
        self.reply = reply or (
            "Here is the module:\n"
            "```python:src/pinger.py\n"
            "async def ping() -> str:\n"
            "    return 'pong'\n"
            "```\n"
        )
        self.last_worker: str | None = None

    async def chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> BackendCompletionResult:
        self.last_worker = worker.model_id
        return BackendCompletionResult(
            content=self.reply,
            prompt_tokens=18,
            completion_tokens=24,
        )

    async def stream_chat(
        self,
        worker: WorkerModelConfig,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str]:
        self.last_worker = worker.model_id
        for piece in ("def ", "add(a, b):\n", "    return a + b\n"):
            yield piece


async def test_openai_spec_conformance() -> None:
    """Task 2.1: Verify `/v1/models` and `/v1/chat/completions` (standard, streaming, and live Ollama)."""
    config = load_orchestrator_config()
    stub = StubWorkerBackend()
    test_app = create_app(config=config, backend=stub)

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testgateway") as client:
        # 1. GET /v1/models
        models_resp = await client.get("/v1/models")
        assert models_resp.status_code == 200
        models_json = models_resp.json()
        assert models_json["object"] == "list"
        model_ids = {item["id"] for item in models_json["data"]}
        assert "antigravity-gemini-architect" in model_ids
        assert config.workers.coder.model_id in model_ids
        assert config.workers.vision.model_id in model_ids

        # 2. POST /v1/chat/completions (standard non-streaming)
        comp_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": config.workers.coder.model_id,
                "messages": [{"role": "user", "content": "Write an async ping helper."}],
                "temperature": 0.1,
                "stream": False,
            },
        )
        assert comp_resp.status_code == 200
        comp_json = comp_resp.json()
        assert comp_json["object"] == "chat.completion"
        assert comp_json["model"] == config.workers.coder.model_id
        assert len(comp_json["choices"]) == 1
        assert comp_json["choices"][0]["message"]["role"] == "assistant"
        assert "async def ping" in comp_json["choices"][0]["message"]["content"]
        assert comp_json["usage"]["total_tokens"] == 42

        # 3. POST /v1/chat/completions (SSE streaming)
        stream_resp = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Write add(a, b)"}],
                "stream": True,
            },
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers["content-type"].startswith("text/event-stream")
        assert "data: [DONE]" in stream_resp.text

    # 4. Live end-to-end check against real local Ollama worker
    live_app = create_app(config=config)
    live_transport = httpx.ASGITransport(app=live_app)
    async with httpx.AsyncClient(
        transport=live_transport, base_url="http://livegateway", timeout=120.0
    ) as live_client:
        live_resp = await live_client.post(
            "/v1/chat/completions",
            json={
                "model": config.workers.coder.model_id,
                "messages": [{"role": "user", "content": "Reply with the exact word READY."}],
                "max_tokens": 12,
                "temperature": 0.0,
            },
        )
        assert live_resp.status_code == 200
        live_json = live_resp.json()
        assert live_json["object"] == "chat.completion"
        assert len(live_json["choices"][0]["message"]["content"].strip()) > 0
        assert live_json["usage"]["completion_tokens"] > 0


async def test_origin_header_dispatch() -> None:
    """Task 2.2: Verify `X-Origin-Client` tracking (`cli`, `antigravity`, `ide`) and tailored formatting."""
    config = load_orchestrator_config()
    stub = StubWorkerBackend()
    test_app = create_app(config=config, backend=stub)

    transport = httpx.ASGITransport(app=test_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testgateway") as client:
        # 1. CLI origin -> plain formatted terminal text + tracked session
        cli_resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Origin-Client": "cli", "X-Session-ID": "sess_cli_01"},
            json={
                "model": "coder",
                "messages": [{"role": "user", "content": "Show ping helper"}],
            },
        )
        assert cli_resp.status_code == 200
        assert cli_resp.headers["content-type"].startswith("text/plain")
        assert cli_resp.headers["X-Origin-Client"] == "cli"
        assert cli_resp.headers["X-Session-ID"] == "sess_cli_01"
        assert "async def ping() -> str:" in cli_resp.text

        # Session lookup verifies request_count tracking
        sess_resp = await client.get("/v1/sessions/sess_cli_01")
        assert sess_resp.status_code == 200
        assert sess_resp.json()["origin_id"] == "cli"
        assert sess_resp.json()["request_count"] == 1

        # Cross-origin session hijack attempt must fail with HTTP 400
        mismatch_resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Origin-Client": "antigravity", "X-Session-ID": "sess_cli_01"},
            json={
                "model": "coder",
                "messages": [{"role": "user", "content": "Hijack attempt"}],
            },
        )
        assert mismatch_resp.status_code == 400

        # 2. Antigravity origin -> structured JSON with extracted target workspace file paths
        agy_resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Origin-Client": "antigravity", "X-Session-ID": "sess_agy_01"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Create src/pinger.py async ping helper"}],
            },
        )
        assert agy_resp.status_code == 200
        assert agy_resp.headers["X-Origin-Client"] == "antigravity"
        agy_json = agy_resp.json()
        assert agy_json["origin_id"] == "antigravity"
        assert agy_json["session_id"] == "sess_agy_01"
        assert len(agy_json["target_files"]) == 1
        assert agy_json["target_files"][0]["path"] == "src/pinger.py"
        assert agy_json["target_files"][0]["language"] == "python"
        assert "return 'pong'" in agy_json["target_files"][0]["content"]

        # 3. IDE origin -> standard OpenAI JSON response
        ide_resp = await client.post(
            "/v1/chat/completions",
            headers={"X-Origin-Client": "ide"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Inline completion"}],
            },
        )
        assert ide_resp.status_code == 200
        assert ide_resp.headers["X-Origin-Client"] == "ide"
        ide_json = ide_resp.json()
        assert ide_json["object"] == "chat.completion"
        assert "target_files" not in ide_json

        # 4. Unknown origin must be rejected cleanly
        bad_origin = await client.post(
            "/v1/chat/completions",
            headers={"X-Origin-Client": "browser_extension"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Test"}],
            },
        )
        assert bad_origin.status_code == 400


async def test_mcp_tool_invocation() -> None:
    """Task 2.3: Verify `mcp_config.json`, programmatic `universal_orchestrator`, and JSON-RPC stdio server."""
    # 1. Validate mcp_config.json structure
    assert MCP_CONFIG_PATH.is_file(), "config/mcp_config.json is missing"
    mcp_cfg = json.loads(MCP_CONFIG_PATH.read_text(encoding="utf-8"))
    server_entry = mcp_cfg["mcpServers"]["universal-orchestrator"]
    assert server_entry["args"] == ["-m", "gateway.mcp_server"]

    # 2. Programmatic invocation with vision routing check
    config = load_orchestrator_config()
    stub = StubWorkerBackend()
    vision_res = await universal_orchestrator(
        prompt="Extract layout tokens from attached screenshot",
        domain="VISION",
        config=config,
        backend=stub,
    )
    assert vision_res["status"] == "completed"
    assert vision_res["worker_model"] == config.workers.vision.model_id

    # 3. JSON-RPC 2.0 MCP protocol flow (`initialize` -> `tools/list` -> `tools/call`)
    mcp_bridge = MCPBridgeServer(config=config, backend=stub)
    init_reply = await mcp_bridge.handle_rpc(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert init_reply is not None
    assert init_reply["result"]["serverInfo"]["name"] == "universal-ai-orchestrator-mcp"

    list_reply = await mcp_bridge.handle_rpc(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    assert list_reply is not None
    tool_names = [t["name"] for t in list_reply["result"]["tools"]]
    assert "universal_orchestrator" in tool_names

    call_reply = await mcp_bridge.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "universal_orchestrator",
                "arguments": {
                    "prompt": "Generate src/pinger.py",
                    "domain": "BACKEND",
                    "target_files": ["src/pinger.py"],
                },
            },
        }
    )
    assert call_reply is not None
    assert call_reply["result"]["isError"] is False
    parsed_payload = json.loads(call_reply["result"]["content"][0]["text"])
    assert parsed_payload["status"] == "completed"
    assert parsed_payload["worker_model"] == config.workers.coder.model_id
    assert parsed_payload["target_files"][0]["path"] == "src/pinger.py"

    # 4. Real stdio subprocess smoke test using `config/mcp_config.json` command
    proc = await asyncio.create_subprocess_exec(
        server_entry["command"],
        *server_entry["args"],
        cwd=server_entry["cwd"],
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    rpc_line = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "tools/list"}) + "\n"
    stdout_bytes, stderr_bytes = await asyncio.wait_for(
        proc.communicate(rpc_line.encode("utf-8")),
        timeout=15.0,
    )
    assert proc.returncode == 0, f"MCP stdio server failed: {stderr_bytes.decode()}"
    stdio_reply = json.loads(stdout_bytes.decode("utf-8").strip())
    assert stdio_reply["id"] == 99
    assert stdio_reply["result"]["tools"][0]["name"] == "universal_orchestrator"
