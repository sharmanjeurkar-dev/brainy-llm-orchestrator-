# Universal Hybrid AI Orchestration System

A multi-domain, hardware-optimized AI orchestration engine that combines **Antigravity architectural intelligence (`Neon` / `Argon` / `Carbon`)** as the sole decision-maker with **local Apple Silicon GPU workers (`qwen314b-32k:latest` & `qwen3-vl:8b`)**.

Designed for unified software engineering across **Backend & WebSockets**, **Machine Learning (PyTorch/Lightning)**, **UI & Frontend (React/Tailwind)**, and **System Architecture**—with **zero local decision-making**.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph ClientOrigins["1. CLIENT ORIGINS (Prompt Origin)"]
        CLI["Terminal CLI Chat"]
        AGY["Antigravity Chat (Neon / Argon / Carbon)"]
        IDE["VS Code / Cursor"]
    end

    subgraph GatewayLayer["2. UNIFIED HARNESS GATEWAY"]
        GW["FastAPI Universal Gateway / MCP Bridge<br/>(Captures Request & Tracks Origin ID)"]
        CLI -->|HTTP/REST| GW
        IDE -->|OpenAI API /v1| GW
        AGY <-->|Native MCP / Direct Host Brain| GW
    end

    subgraph SystemDesignLayer["3. ARCHITECT & SOLE DECISION MAKER (Antigravity: Neon / Argon / Carbon)"]
        ORCH["Antigravity Host Brain (Zero Local Decision-Making)"]
        SYS_DESIGN["Performs System Design & Architecture:<br/>• Classifies intent (BACKEND / ML / UI / HYBRID)<br/>• Defines API / WebSocket contracts<br/>• Sets PyTorch tensor shapes & schemas"]
        ROUTER{"Dispatch Strict Contract"}
        
        GW --> ORCH
        ORCH --> SYS_DESIGN
        SYS_DESIGN --> ROUTER
    end

    subgraph WorkersLayer["4. SPECIALIZED LOCAL WORKERS (Apple M5 GPU via Ollama)"]
        subgraph UIPath["UI & Frontend Track"]
            V1["qwen3-vl:8b (Vision)"]
            V_SPEC["Extracts layout & visual tokens"]
            C_UI["qwen314b-32k:latest (think=false)"]
            UI_CODE["Generates React + Tailwind Component"]
            V1 --> V_SPEC --> C_UI --> UI_CODE
        end

        subgraph BackendPath["Backend & Network Track"]
            C_BE["qwen314b-32k:latest (think=false)"]
            BE_CODE["FastAPI, WebSockets, DB schemas,<br/>asyncio event loops & auth"]
            C_BE --> BE_CODE
        end

        subgraph MLPath["Machine Learning Track"]
            C_ML["qwen314b-32k:latest (think=false)"]
            ML_CODE["PyTorch Lightning models, TFT architectures,<br/>data loaders, backtest indicators"]
            C_ML --> ML_CODE
        end
    end

    ROUTER -->|Has Screenshot/UI| V1
    ROUTER -->|UI Code Contract| C_UI
    ROUTER -->|Backend / API Contract| C_BE
    ROUTER -->|ML / Deep Learning Contract| C_ML

    subgraph ReviewLayer["5. SYNTHESIS & CONTRACT VERIFICATION"]
        REV["Contract Linter & Antigravity Reviewer"]
        VERIFY["Verifies Integration:<br/>• Backend routes match Frontend fetch/sockets<br/>• Tensor dimensions match ML pipeline<br/>• No race conditions or deadlocks"]
        
        UI_CODE --> REV
        BE_CODE --> REV
        ML_CODE --> REV
        REV --> VERIFY
    end

    subgraph DeliveryLayer["6. UNIVERSAL RESPONSE DELIVERY"]
        WRITE["Workspace File Sync (Writes / Updates .py, .tsx, .json)"]
        DISPATCH{"Return Output to Origin"}
        
        VERIFY --> WRITE
        WRITE --> DISPATCH
        
        DISPATCH -->|Origin: Antigravity| AGY_OUT["Displayed in Antigravity Chat"]
        DISPATCH -->|Origin: Terminal| CLI_OUT["Returned to Terminal CLI Output"]
        DISPATCH -->|Origin: IDE| IDE_OUT["Returned to VS Code / Cursor"]
    end
```

---

## ⚡ Hardware & Memory Profile (Apple Silicon M5 — 16 GB)

This architecture is calibrated specifically for an Apple Silicon Mac with **16 GB Unified Memory** and a **12.5 GB GPU Wired Memory limit** (`iogpu.wired_limit_mb: 12800`), loading **at most 1 local model in VRAM at a time**:

| Model | Role | Quantization | Footprint | Safe Context Window | Speed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Antigravity (`Neon` / `Argon` / `Carbon`)** | **Sole Architect, Router & Reviewer** | Host Cloud Brain | **0 GB** | **1M+ tokens** | Cloud |
| **`qwen314b-32k:latest`** | **Backend, ML & UI Code Engine** | `Q4_K_M` | **~9.3 GB** | **32K tokens** | ~12–15 t/s (`100% GPU`, `think=false`) |
| **`qwen3-vl:8b`** | **Visual Perception & Screenshot Audit** | `Q4_K_M` | **~6.2 GB** | **32K tokens** | ~22–28 t/s (`100% GPU`) |

---

## 🎯 Key Design Principles

1. **Antigravity Owns All Decisions:** Local models never invent architecture, never classify tasks, and never guess cross-file schemas. Antigravity (`Neon` / `Argon` / `Carbon`) designs every API endpoint, WebSocket event, and PyTorch tensor contract **before** delegating code generation.
2. **Single Local Code Engine (`qwen314b-32k:latest`):** All routine code implementation (FastAPI/WebSockets, PyTorch ML, React/Tailwind) executes privately on your Mac GPU via Ollama Metal acceleration with a full 32K context window and `think: false` for fast direct code generation.
3. **Prompt-Origin Affinity:** The gateway tracks request origins using request headers (`X-Origin-Client`). Prompts from the terminal CLI return to the terminal CLI; prompts inside Antigravity resolve in Antigravity and directly modify workspace files.
4. **Visual Closed-Loop Self-Healing:** Frontends are audited visually—feeding a rendered screenshot into `qwen3-vl:8b` extracts exact CSS adjustments for `qwen314b-32k:latest` to patch automatically.

---

## 📁 Repository Layout

```tree
orchestrator/
├── README.md                      # Architecture overview and reference
├── PROJECT_PLAN.md                # Phased agent task list with verification tests
├── pyproject.toml                 # Dependencies & package metadata (Python 3.11+)
├── config/
│   ├── orchestrator_config.yaml   # Hardware VRAM limits & local worker definitions
│   └── mcp_config.json            # Antigravity MCP integration config
├── gateway/
│   ├── __init__.py
│   ├── server.py                  # FastAPI OpenAI-compatible proxy server
│   ├── mcp_server.py              # MCP bridge for Antigravity (Neon/Argon/Carbon)
│   ├── router.py                  # Origin tracking and contract dispatch
│   └── schemas.py                 # Config & Request/Response Pydantic models
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py            # Contract schemas, validator & task dispatcher
│   ├── local_coder.py             # Ollama client for qwen314b-32k:latest
│   ├── vision_agent.py            # Ollama client for qwen3-vl:8b
│   └── reviewer.py                # Cross-domain contract verification & linter
├── cli/
│   └── chat_client.py             # Interactive terminal interface
└── tests/
    ├── test_foundation.py         # Ollama health, Metal latency & config limit tests
    ├── test_gateway.py            # Origin tracking & MCP tests
    ├── test_orchestrator.py       # Contract validation & domain routing tests
    ├── test_backend_worker.py     # Ollama execution & WebSocket tests
    ├── test_ml_worker.py          # PyTorch tensor generation tests
    ├── test_ui_worker.py          # React + Tailwind TSX generation tests
    ├── test_visual_feedback.py    # Screenshot-to-code parser & CSS audit tests
    ├── test_review.py             # Cross-domain mismatch & self-healing tests
    ├── test_cli.py                # Terminal CLI integration tests
    └── test_e2e_integration.py    # Full multi-domain pipeline benchmark (<60s)
```

---

## 🚀 Quick Setup

### 1. Create Virtual Environment (Python 3.11)
```bash
~/.pyenv/versions/3.11.9/bin/python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Local Ollama Models (Pulled Manually)
Ensure `qwen314b-32k:latest` and `qwen3-vl:8b` are available in `ollama list`.

### 3. Run Verification Tests
```bash
.venv/bin/pytest -v
```

### 4. Start the Gateway
```bash
.venv/bin/python -m gateway.server
```
The gateway starts on `http://127.0.0.1:8000/v1`. Connect via Antigravity MCP (`Neon` / `Argon` / `Carbon`), IDE, or `.venv/bin/python cli/chat_client.py`.
