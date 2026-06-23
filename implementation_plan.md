## version 1

# AutoResearch Agent — Implementation Plan

A production-grade system where a self-served, fine-tuned Mistral 7B powers a multi-agent workflow that researches technical topics and produces cited, structured reports.

```mermaid
graph LR
    subgraph "Layer 1 — Model Serving"
        FT[QLoRA Fine-tune] --> Q[AWQ Quantize] --> V[vLLM Engine] --> API[FastAPI /v1/generate]
    end
    subgraph "Layer 2 — Agent Orchestration"
        P[Planner] --> S[Search Agent]
        S --> RAG[RAG Agent]
        RAG --> W[Writer Agent]
        W --> C[Critic Agent]
        C -->|below threshold| W
        C -->|pass| OUT[Markdown Report]
    end
    subgraph "Observability"
        PROM[Prometheus] --> GRAF[Grafana Dashboard]
    end
    API -.->|HTTP| W
    API -.-> PROM
```

---

## Open Questions

> [!IMPORTANT]
> **GPU Instance**: What GPU do you plan to use on vast.ai? An A100 40GB is ideal, but an A10G (24GB) or RTX 4090 (24GB) can work for both fine-tuning and AWQ quantization of a 7B model. This affects batch size configs and quantization memory settings.

> [!IMPORTANT]
> **Dataset**: The spec mentions "science-instruct dataset (~10k rows)." Options:
> - **Teknium/OpenHermes-2.5** (broad instruct, ~1M rows — we'd sample 10k)
> - **camel-ai/physics** or **camel-ai/chemistry** (domain-specific)
> - **Open-Orca/SlimOrca** (high quality, multi-turn)
>
> Recommendation: **OpenHermes-2.5 sampled to 10k rows** — it's high quality and broad enough to not hurt the model on general tasks. Confirm?

> [!IMPORTANT]
> **Deployment target**: The plan assumes development happens locally (or on vast.ai via SSH), and the final deliverable is a `docker-compose.yml` that can be deployed on any GPU machine. Is that correct, or do you want a dedicated vast.ai deployment automation script?

---

## Directory Structure

```
autoresearch-agent/
├── README.md
├── docker-compose.yml
├── .env.example
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── layer1_serving/
│   ├── finetune/
│   │   ├── train.py              # QLoRA fine-tune script
│   │   ├── merge_adapters.py     # Merge LoRA into base model
│   │   ├── config.yaml           # Training hyperparameters
│   │   └── requirements.txt
│   │
│   ├── quantize/
│   │   ├── quantize_awq.py       # AWQ quantization script
│   │   └── requirements.txt
│   │
│   └── serve/
│       ├── Dockerfile
│       ├── app/
│       │   ├── __init__.py
│       │   ├── main.py           # FastAPI app
│       │   ├── engine.py         # vLLM engine wrapper
│       │   ├── schemas.py        # Pydantic request/response models
│       │   ├── metrics.py        # Prometheus instrumentation
│       │   └── logging_config.py # structlog setup
│       ├── requirements.txt
│       └── tests/
│           ├── test_health.py
│           └── test_generate.py
│
├── layer2_agents/
│   ├── Dockerfile
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI entry + /research endpoint
│   │   ├── config.py             # Settings via pydantic-settings
│   │   ├── logging_config.py     # structlog setup
│   │   ├── metrics.py            # Prometheus metrics
│   │   │
│   │   ├── graph/
│   │   │   ├── __init__.py
│   │   │   ├── state.py          # AgentState TypedDict
│   │   │   ├── builder.py        # StateGraph assembly
│   │   │   ├── nodes/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── planner.py    # Decomposes topic → sub-questions
│   │   │   │   ├── searcher.py   # ArXiv + Semantic Scholar
│   │   │   │   ├── retriever.py  # ChromaDB RAG
│   │   │   │   ├── writer.py     # Calls /v1/generate
│   │   │   │   └── critic.py     # Scores + conditional loop
│   │   │   └── edges.py          # Conditional edge functions
│   │   │
│   │   ├── rag/
│   │   │   ├── __init__.py
│   │   │   ├── ingest.py         # PDF → chunks → ChromaDB
│   │   │   ├── retriever.py      # Hybrid search + reranking
│   │   │   └── chunker.py        # RecursiveCharacterTextSplitter config
│   │   │
│   │   ├── tools/
│   │   │   ├── __init__.py
│   │   │   ├── arxiv_client.py   # ArXiv API wrapper
│   │   │   ├── semantic_scholar.py  # S2 API wrapper
│   │   │   └── llm_client.py     # httpx async client to Layer 1
│   │   │
│   │   └── schemas.py            # Shared Pydantic models
│   │
│   ├── requirements.txt
│   └── tests/
│       ├── test_planner.py
│       ├── test_searcher.py
│       ├── test_retriever.py
│       ├── test_writer.py
│       ├── test_critic.py
│       └── test_graph_e2e.py
│
├── observability/
│   ├── prometheus/
│   │   └── prometheus.yml        # Scrape configs for both services
│   └── grafana/
│       ├── provisioning/
│       │   ├── datasources/
│       │   │   └── prometheus.yml
│       │   └── dashboards/
│       │       └── dashboard.yml
│       └── dashboards/
│           └── autoresearch.json # Pre-built dashboard
│
└── scripts/
    ├── run_finetune.sh           # Convenience wrapper
    ├── run_quantize.sh
    └── test_e2e.sh               # End-to-end smoke test
```

---

## Proposed Changes

### Component 1: QLoRA Fine-Tuning (`layer1_serving/finetune/`)

This is the training pipeline. Runs once on a GPU instance to produce LoRA adapter weights, then merges them into the base model.

#### [NEW] [config.yaml](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/config.yaml)
Training hyperparameters in a separate YAML to keep `train.py` clean:
- `model_id`: `mistralai/Mistral-7B-Instruct-v0.3`
- `dataset`: `teknium/OpenHermes-2.5` (sampled to 10k)
- `lora_r`: 16, `lora_alpha`: 32
- `target_modules`: `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`
- `per_device_train_batch_size`: 1, `gradient_accumulation_steps`: 4
- `learning_rate`: 2e-4, `num_train_epochs`: 1
- `max_seq_length`: 2048
- `bf16`: true

#### [NEW] [train.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/train.py)
- Load base model with `BitsAndBytesConfig` (4-bit NF4, double quant, bf16 compute)
- Apply `prepare_model_for_kbit_training()`
- Configure `LoraConfig` from `config.yaml`
- Load dataset, format into chat template (Mistral `[INST]...[/INST]` format)
- Sample 10k rows, split 90/10 train/eval
- Train via `SFTTrainer` from `trl`
- Save adapter checkpoint to `./outputs/lora-adapter/`
- Log training metrics to console via structlog

#### [NEW] [merge_adapters.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/merge_adapters.py)
- Load base model in fp16 + LoRA adapter via `PeftModel`
- `model.merge_and_unload()` → save to `./outputs/merged-model/`
- Save tokenizer alongside

---

### Component 2: AWQ Quantization (`layer1_serving/quantize/`)

#### [NEW] [quantize_awq.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/quantize/quantize_awq.py)
- Load merged model via `AutoAWQForCausalLM.from_pretrained()`
- Config: `w_bit=4, q_group_size=128, zero_point=True, version="GEMM"`
- Use 256 calibration samples from the training dataset (same distribution)
- Save quantized model to `./outputs/awq-model/`
- Include a validation step: load the quantized model, generate a test completion, print it

---

### Component 3: Model Serving (`layer1_serving/serve/`)

This is the production service — a FastAPI app wrapping vLLM.

#### [NEW] [engine.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/engine.py)
- Initialize `AsyncLLMEngine` with `AsyncEngineArgs`:
  - `model`: path to AWQ model (or fallback to HF model ID for dev)
  - `quantization`: `"awq"`
  - `dtype`: `"half"`
  - `max_model_len`: 4096
  - `gpu_memory_utilization`: 0.90
  - `enforce_eager`: false (allow CUDA graphs)
- Expose `generate()` method that wraps `engine.generate()` with `SamplingParams`
- Handle request cancellation gracefully

#### [NEW] [schemas.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/schemas.py)
```python
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    stop: list[str] | None = None

class GenerateResponse(BaseModel):
    text: str
    usage: UsageInfo  # prompt_tokens, completion_tokens, total_tokens
    model: str
    request_id: str
```

#### [NEW] [main.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/main.py)
Three endpoints:
- `POST /v1/generate` — accepts `GenerateRequest`, calls engine, returns `GenerateResponse`
  - Instruments with Prometheus: request count, latency histogram, tokens generated counter
  - Structured logging with request_id correlation
- `GET /health` — checks engine is loaded and responsive
- `GET /metrics` — Prometheus metrics endpoint (via `prometheus_client`)

Lifespan handler to initialize/shutdown the vLLM engine.

#### [NEW] [metrics.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/metrics.py)
Prometheus instrumentation:
- `model_request_total` (Counter) — total requests by status
- `model_request_duration_seconds` (Histogram) — p50/p95/p99 latency
- `model_tokens_generated_total` (Counter) — total output tokens
- `model_tokens_per_second` (Gauge) — rolling tokens/sec
- `gpu_memory_utilization` (Gauge) — if available from vLLM stats

#### [NEW] [logging_config.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/logging_config.py)
- `structlog` configured with JSON renderer for production, console renderer for dev
- Add `request_id`, `service=layer1`, timestamp processors
- Bind to uvicorn logger

#### [NEW] [Dockerfile](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/Dockerfile)
- Base: `nvidia/cuda:12.4.1-runtime-ubuntu22.04`
- Install Python 3.11, vLLM, FastAPI, uvicorn, prometheus_client, structlog
- Copy app code
- `ENTRYPOINT`: `uvicorn app.main:app --host 0.0.0.0 --port 8100`
- Expect model path via `MODEL_PATH` env var (volume-mounted)

---

### Component 4: RAG Pipeline (`layer2_agents/app/rag/`)

#### [NEW] [chunker.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/chunker.py)
- `RecursiveCharacterTextSplitter` with `chunk_size=512, chunk_overlap=50`
- Metadata preservation: source filename, page number, chunk index

#### [NEW] [ingest.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/ingest.py)
- Accept PDF file path or directory of PDFs
- Extract text via PyMuPDF (`fitz`)
- Chunk via `chunker.py`
- Embed via `sentence-transformers/all-MiniLM-L6-v2`
- Upsert into ChromaDB persistent collection
- Return ingestion stats (num docs, num chunks, collection size)

#### [NEW] [retriever.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/retriever.py)
Three-stage retrieval:
1. **Dense search**: ChromaDB `.query()` with embedding
2. **Sparse search**: BM25 via `rank-bm25` over the same collection's documents
3. **Fusion**: Reciprocal Rank Fusion to merge results
4. **Rerank**: `cross-encoder/ms-marco-MiniLM-L-6-v2` on top-50 candidates → return top-10

Returns `list[RetrievedChunk]` with text, source, score, page number.

---

### Component 5: External Tool Clients (`layer2_agents/app/tools/`)

#### [NEW] [arxiv_client.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/arxiv_client.py)
- Async wrapper around the `arxiv` Python library
- `search_papers(query, max_results=10)` → returns title, abstract, authors, PDF URL, published date
- `download_pdf(paper_id, dest_dir)` → downloads PDF for RAG ingestion
- Retry logic with exponential backoff (ArXiv rate limits)

#### [NEW] [semantic_scholar.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/semantic_scholar.py)
- Async `httpx` client hitting `api.semanticscholar.org/graph/v1/paper/search`
- `search_papers(query, limit=10)` → returns title, abstract, year, citation count, TLDR, paper ID
- Fields: `title,abstract,year,citationCount,tldr,externalIds`
- Rate limit handling (100 req / 5 min without key)
- Optional API key from env var

#### [NEW] [llm_client.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/llm_client.py)
- Async `httpx` client that calls Layer 1's `POST /v1/generate`
- `generate(prompt, max_tokens, temperature)` → returns text
- Includes health check, retries (3x with backoff), timeout (60s)
- Configurable base URL via env var `LLM_SERVICE_URL`

---

### Component 6: LangGraph Agent Orchestration (`layer2_agents/app/graph/`)

#### [NEW] [state.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/state.py)
```python
class AgentState(TypedDict):
    topic: str                          # Original research topic
    sub_questions: list[str]            # From Planner
    search_results: list[PaperResult]   # From Search Agent
    retrieved_chunks: list[RetrievedChunk]  # From RAG Agent
    draft_report: str                   # From Writer Agent
    critic_score: float                 # From Critic Agent
    critic_feedback: str                # From Critic Agent
    iteration: int                      # Loop counter (max 3)
    final_report: str                   # Final output
    error_count: int                    # For retry routing
    last_error: str | None              # For debugging
```

#### [NEW] [nodes/planner.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/planner.py)
- Calls LLM client with a structured prompt:
  *"Given the topic '{topic}', generate 3-5 specific sub-questions that would need to be answered for a comprehensive research report. Return as JSON array."*
- Parses JSON response → updates `sub_questions`
- Fallback: if JSON parse fails, split by newlines

#### [NEW] [nodes/searcher.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/searcher.py)
- For each sub-question, queries both ArXiv and Semantic Scholar in parallel (`asyncio.gather`)
- Deduplicates results by title similarity
- Downloads top-K PDFs (configurable, default 5) for RAG ingestion
- Updates `search_results` with merged, deduplicated paper metadata

#### [NEW] [nodes/retriever.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/retriever.py)
- Ingests downloaded PDFs into ChromaDB (if not already ingested)
- For each sub-question, runs hybrid retrieval
- Aggregates top chunks across all sub-questions
- Updates `retrieved_chunks`

#### [NEW] [nodes/writer.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/writer.py)
- Constructs a synthesis prompt with:
  - Original topic
  - Sub-questions
  - Retrieved chunks (with source citations)
  - Previous critic feedback (if iteration > 0)
- Calls LLM via `llm_client.generate()` with `max_tokens=2048, temperature=0.3`
- Formats output as structured markdown with inline citations `[1]`, `[2]` etc.
- Updates `draft_report`

#### [NEW] [nodes/critic.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/critic.py)
- Calls LLM with a scoring prompt:
  *"Rate this research report on: completeness (1-10), accuracy (1-10), citation quality (1-10). Provide specific feedback for improvement. Return as JSON."*
- Parses score → average of three dimensions → `critic_score`
- Updates `critic_feedback` with specific improvement suggestions

#### [NEW] [edges.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/edges.py)
Conditional edge logic:
```python
def should_revise(state: AgentState) -> str:
    if state["critic_score"] >= 7.0:
        return "accept"
    if state["iteration"] >= 3:
        return "accept"  # Max retries, accept best effort
    return "revise"
```

#### [NEW] [builder.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/builder.py)
Assembles the full graph:
```
START → planner → searcher → retriever → writer → critic
                                          ↑                ↓
                                          └── revise ──────┘
                                               (if score < 7)
                                          critic → accept → END
```
- Uses `MemorySaver` checkpointer (sufficient for this project scope — not multi-tenant)
- Compiles graph with `interrupt_before=[]` (no HITL needed for automated flow)

#### [NEW] [main.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/main.py)
FastAPI endpoints:
- `POST /research` — accepts `{"topic": "..."}`, invokes graph, returns final report
- `GET /health` — checks ChromaDB + LLM service connectivity
- `GET /metrics` — Prometheus metrics

Metrics:
- `agent_research_total` (Counter)
- `agent_research_duration_seconds` (Histogram)
- `agent_iterations_total` (Counter) — how many critic loops
- `agent_node_duration_seconds` (Histogram, labeled by node name)

---

### Component 7: Observability (`observability/`)

#### [NEW] [prometheus.yml](file:///home/grishma/Desktop/agentic-model/observability/prometheus/prometheus.yml)
```yaml
scrape_configs:
  - job_name: 'layer1-serving'
    static_configs:
      - targets: ['layer1:8100']
    metrics_path: /metrics
  - job_name: 'layer2-agents'
    static_configs:
      - targets: ['layer2:8200']
    metrics_path: /metrics
```

#### [NEW] [autoresearch.json](file:///home/grishma/Desktop/agentic-model/observability/grafana/dashboards/autoresearch.json)
Pre-built Grafana dashboard with panels:
- **Layer 1**: Request rate, p50/p95 latency, tokens/sec, GPU memory
- **Layer 2**: Research requests, avg iterations per request, node execution times, error rate
- **End-to-End**: Total pipeline duration, success rate

---

### Component 8: Docker Compose (`docker-compose.yml`)

#### [NEW] [docker-compose.yml](file:///home/grishma/Desktop/agentic-model/docker-compose.yml)
Services:
- `layer1` — model serving (GPU, port 8100), volume-mounts the quantized model
- `layer2` — agent orchestration (CPU, port 8200), depends on `layer1`
- `chromadb` — persistent vector store (port 8300)
- `prometheus` — metrics scraping (port 9090)
- `grafana` — dashboard (port 3000)

Network: `autoresearch-net` (bridge)

#### [NEW] [.env.example](file:///home/grishma/Desktop/agentic-model/.env.example)
```
MODEL_PATH=/models/mistral-7b-awq
LLM_SERVICE_URL=http://layer1:8100
CHROMA_HOST=chromadb
CHROMA_PORT=8300
SEMANTIC_SCHOLAR_API_KEY=  # optional
```

---

### Component 9: CI/CD (`.github/workflows/`)

#### [NEW] [ci.yml](file:///home/grishma/Desktop/agentic-model/.github/workflows/ci.yml)
- Trigger on push/PR to `main`
- Jobs: lint (`ruff`), type check (`mypy`), unit tests (`pytest`)
- Does NOT run fine-tuning or GPU-dependent tests in CI

---

## Build Order (Sequential, each step verified before next)

| Step | What | Verification |
|------|------|-------------|
| 1 | Project scaffolding — dirs, requirements, configs, Docker skeleton | `tree` shows correct structure |
| 2 | `layer1_serving/finetune/train.py` + `merge_adapters.py` | Run on GPU, produces `merged-model/` dir with valid weights |
| 3 | `layer1_serving/quantize/quantize_awq.py` | Produces `awq-model/`, validation script generates coherent text |
| 4 | `layer1_serving/serve/` — FastAPI + vLLM | `curl POST /v1/generate` returns text; `/health` returns 200; `/metrics` shows counters |
| 5 | `layer2_agents/app/tools/` — ArXiv, S2, LLM clients | Unit tests pass; `test_arxiv.py` returns real papers |
| 6 | `layer2_agents/app/rag/` — ingest + retrieve | Ingest a test PDF, query returns relevant chunks |
| 7 | `layer2_agents/app/graph/nodes/` — each node individually | Unit test each node with mocked dependencies |
| 8 | `layer2_agents/app/graph/builder.py` — wire the graph | E2E test: topic → report (initially without critic loop) |
| 9 | Critic loop + conditional edges | E2E test: verify iteration count, score threshold works |
| 10 | Observability — Prometheus + Grafana | `docker-compose up`, dashboards show real metrics |
| 11 | Polish — README, `.env.example`, CI, Dockerfiles | CI passes, full `docker-compose up` works |

---

## Verification Plan

### Automated Tests
```bash
# Lint + type check
ruff check .
mypy layer1_serving/ layer2_agents/

# Unit tests (no GPU needed — mocked engine)
pytest layer1_serving/serve/tests/ -v
pytest layer2_agents/tests/ -v

# Integration test (requires running Layer 1)
pytest layer2_agents/tests/test_graph_e2e.py -v --timeout=120

# E2E smoke test
./scripts/test_e2e.sh  # Sends a topic, waits for report, validates structure
```

### Manual Verification
- **Layer 1**: `curl -X POST http://localhost:8100/v1/generate -H 'Content-Type: application/json' -d '{"prompt": "Explain transformers", "max_tokens": 200}'`
- **Layer 2**: `curl -X POST http://localhost:8200/research -H 'Content-Type: application/json' -d '{"topic": "Recent advances in efficient attention mechanisms"}'`
- **Grafana**: Open `http://localhost:3000`, verify dashboard panels populate with live data
- **Demo**: Record a screen capture of the full flow for portfolio

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Separate Docker services for L1 and L2 | L1 needs GPU; L2 is CPU-only. Different scaling profiles. Mirrors real production architectures. |
| `MemorySaver` over PostgresSaver | This is a single-user research tool, not multi-tenant SaaS. Postgres adds complexity without benefit here. Mention in interviews that you'd use PostgresSaver in production. |
| BM25 via `rank-bm25` + dense via ChromaDB (not Chroma native hybrid) | More explicit control, easier to explain in interviews, and `rank-bm25` is well-understood. |
| Critic threshold of 7.0, max 3 iterations | Prevents infinite loops while demonstrating the concept. Configurable via env var. |
| structlog over stdlib logging | JSON-structured logs with request correlation — exactly what production systems use. |
| FastAPI custom wrapper over vLLM's built-in server | Shows you understand both options. Custom wrapper lets you add business logic, custom metrics, auth. |

---

## Timeline Estimate

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Scaffolding + Layer 1 serve (no fine-tune yet, use base model) | 2-3 days | Working `/v1/generate` endpoint |
| Fine-tune + quantize scripts | 2-3 days | AWQ model checkpoint |
| Layer 2 tools + RAG | 2-3 days | Working retrieval pipeline |
| LangGraph agents | 3-4 days | Full agent graph with critic loop |
| Observability + Docker Compose | 2 days | Grafana dashboard |
| Polish + README + tests | 2 days | Portfolio-ready repo |

**Total: ~2-3 weeks of focused work**

> [!NOTE]
> I'll start with Step 1 (scaffolding) and Step 4 (serving with the base model) so you have something running immediately. Fine-tuning and quantization are "offline" tasks that can run on vast.ai while we build the agent layer locally.


## version 2
# AutoResearch Agent — Implementation Plan

A production-grade system where a self-served, fine-tuned Mistral 7B powers a multi-agent workflow that researches technical topics and produces cited, structured reports.

```mermaid
graph LR
    subgraph "Layer 1 — Model Serving"
        FT[QLoRA Fine-tune] --> Q[AWQ Quantize] --> V[vLLM Engine] --> API[FastAPI /v1/generate]
    end
    subgraph "Layer 2 — Agent Orchestration"
        P[Planner] --> S[Search Agent]
        S --> RAG[RAG Agent]
        RAG --> W[Writer Agent]
        W --> C[Critic Agent]
        C -->|below threshold| W
        C -->|pass| OUT[Markdown Report]
    end
    subgraph "Observability"
        PROM[Prometheus] --> GRAF[Grafana Dashboard]
    end
    API -.->|HTTP| W
    API -.-> PROM
```

---

## Open Questions

> [!IMPORTANT]
> **GPU Instance**: What GPU do you plan to use on vast.ai? An A100 40GB is ideal, but an A10G (24GB) or RTX 4090 (24GB) can work for both fine-tuning and AWQ quantization of a 7B model. This affects batch size configs and quantization memory settings.

> [!IMPORTANT]
> **Dataset**: The spec mentions "science-instruct dataset (~10k rows)." Options:
> - **Teknium/OpenHermes-2.5** (broad instruct, ~1M rows — we'd sample 10k)
> - **camel-ai/physics** or **camel-ai/chemistry** (domain-specific)
> - **Open-Orca/SlimOrca** (high quality, multi-turn)
>
> Recommendation: **OpenHermes-2.5 sampled to 10k rows** — it's high quality and broad enough to not hurt the model on general tasks. Confirm?

> [!IMPORTANT]
> **Deployment target**: The plan assumes development happens locally (or on vast.ai via SSH), and the final deliverable is a `docker-compose.yml` that can be deployed on any GPU machine. Is that correct, or do you want a dedicated vast.ai deployment automation script?

---

## Directory Structure

```
autoresearch-agent/
├── README.md
├── docker-compose.yml
├── .env.example
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── layer1_serving/
│   ├── finetune/
│   │   ├── train.py              # QLoRA fine-tune script
│   │   ├── merge_adapters.py     # Merge LoRA into base model
│   │   ├── config.yaml           # Training hyperparameters
│   │   └── requirements.txt
│   │
│   ├── quantize/
│   │   ├── quantize_awq.py       # AWQ quantization script
│   │   └── requirements.txt
│   │
│   └── serve/
│       ├── Dockerfile
│       ├── app/
│       │   ├── __init__.py
│       │   ├── main.py           # FastAPI app
│       │   ├── engine.py         # vLLM engine wrapper
│       │   ├── schemas.py        # Pydantic request/response models
│       │   ├── metrics.py        # Prometheus instrumentation
│       │   └── logging_config.py # structlog setup
│       ├── requirements.txt
│       └── tests/
│           ├── test_health.py
│           └── test_generate.py
│
├── layer2_agents/
│   ├── Dockerfile
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI entry + /research endpoint
│   │   ├── config.py             # Settings via pydantic-settings
│   │   ├── logging_config.py     # structlog setup
│   │   ├── metrics.py            # Prometheus metrics
│   │   │
│   │   ├── graph/
│   │   │   ├── __init__.py
│   │   │   ├── state.py          # AgentState TypedDict
│   │   │   ├── builder.py        # StateGraph assembly
│   │   │   ├── nodes/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── planner.py    # Decomposes topic → sub-questions
│   │   │   │   ├── searcher.py   # ArXiv + Semantic Scholar
│   │   │   │   ├── retriever.py  # ChromaDB RAG
│   │   │   │   ├── writer.py     # Calls /v1/generate
│   │   │   │   └── critic.py     # Scores + conditional loop
│   │   │   └── edges.py          # Conditional edge functions
│   │   │
│   │   ├── rag/
│   │   │   ├── __init__.py
│   │   │   ├── ingest.py         # PDF → chunks → ChromaDB
│   │   │   ├── retriever.py      # Hybrid search + reranking
│   │   │   └── chunker.py        # RecursiveCharacterTextSplitter config
│   │   │
│   │   ├── tools/
│   │   │   ├── __init__.py
│   │   │   ├── arxiv_client.py   # ArXiv API wrapper
│   │   │   ├── semantic_scholar.py  # S2 API wrapper
│   │   │   └── llm_client.py     # httpx async client to Layer 1
│   │   │
│   │   └── schemas.py            # Shared Pydantic models
│   │
│   ├── requirements.txt
│   └── tests/
│       ├── test_planner.py
│       ├── test_searcher.py
│       ├── test_retriever.py
│       ├── test_writer.py
│       ├── test_critic.py
│       └── test_graph_e2e.py
│
├── observability/
│   ├── prometheus/
│   │   └── prometheus.yml        # Scrape configs for both services
│   └── grafana/
│       ├── provisioning/
│       │   ├── datasources/
│       │   │   └── prometheus.yml
│       │   └── dashboards/
│       │       └── dashboard.yml
│       └── dashboards/
│           └── autoresearch.json # Pre-built dashboard
│
└── scripts/
    ├── run_finetune.sh           # Convenience wrapper
    ├── run_quantize.sh
    └── test_e2e.sh               # End-to-end smoke test
```

---

## Proposed Changes

### Component 1: QLoRA Fine-Tuning (`layer1_serving/finetune/`)

This is the training pipeline. Runs once on a GPU instance to produce LoRA adapter weights, then merges them into the base model.

#### [NEW] [config.yaml](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/config.yaml)
Training hyperparameters in a separate YAML to keep `train.py` clean:
- `model_id`: `mistralai/Mistral-7B-Instruct-v0.3`
- `dataset`: `teknium/OpenHermes-2.5` (sampled to 10k)
- `lora_r`: 16, `lora_alpha`: 32
- `target_modules`: `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`
- `per_device_train_batch_size`: 1, `gradient_accumulation_steps`: 4
- `learning_rate`: 2e-4, `num_train_epochs`: 1
- `max_seq_length`: 2048
- `bf16`: true

#### [NEW] [train.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/train.py)
- Load base model with `BitsAndBytesConfig` (4-bit NF4, double quant, bf16 compute)
- Apply `prepare_model_for_kbit_training()`
- Configure `LoraConfig` from `config.yaml`
- Load dataset, format into chat template (Mistral `[INST]...[/INST]` format)
- Sample 10k rows, split 90/10 train/eval
- Train via `SFTTrainer` from `trl`
- Save adapter checkpoint to `./outputs/lora-adapter/`
- Log training metrics to console via structlog

#### [NEW] [merge_adapters.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/finetune/merge_adapters.py)
- Load base model in fp16 + LoRA adapter via `PeftModel`
- `model.merge_and_unload()` → save to `./outputs/merged-model/`
- Save tokenizer alongside

---

### Component 2: AWQ Quantization (`layer1_serving/quantize/`)

#### [NEW] [quantize_awq.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/quantize/quantize_awq.py)
- Load merged model via `AutoAWQForCausalLM.from_pretrained()`
- Config: `w_bit=4, q_group_size=128, zero_point=True, version="GEMM"`
- Use 256 calibration samples from the training dataset (same distribution)
- Save quantized model to `./outputs/awq-model/`
- Include a validation step: load the quantized model, generate a test completion, print it

---

### Component 3: Model Serving (`layer1_serving/serve/`)

This is the production service — a FastAPI app wrapping vLLM.

#### [NEW] [engine.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/engine.py)
- Initialize `AsyncLLMEngine` with `AsyncEngineArgs`:
  - `model`: path to AWQ model (or fallback to HF model ID for dev)
  - `quantization`: `"awq"`
  - `dtype`: `"half"`
  - `max_model_len`: 4096
  - `gpu_memory_utilization`: 0.90
  - `enforce_eager`: false (allow CUDA graphs)
- Expose `generate()` method that wraps `engine.generate()` with `SamplingParams`
- Handle request cancellation gracefully

#### [NEW] [schemas.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/schemas.py)
```python
class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    stop: list[str] | None = None

class GenerateResponse(BaseModel):
    text: str
    usage: UsageInfo  # prompt_tokens, completion_tokens, total_tokens
    model: str
    request_id: str
```

#### [NEW] [main.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/main.py)
Three endpoints:
- `POST /v1/generate` — accepts `GenerateRequest`, calls engine, returns `GenerateResponse`
  - Instruments with Prometheus: request count, latency histogram, tokens generated counter
  - Structured logging with request_id correlation
- `GET /health` — checks engine is loaded and responsive
- `GET /metrics` — Prometheus metrics endpoint (via `prometheus_client`)

Lifespan handler to initialize/shutdown the vLLM engine.

#### [NEW] [metrics.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/metrics.py)
Prometheus instrumentation:
- `model_request_total` (Counter) — total requests by status
- `model_request_duration_seconds` (Histogram) — p50/p95/p99 latency
- `model_tokens_generated_total` (Counter) — total output tokens
- `model_tokens_per_second` (Gauge) — rolling tokens/sec
- `gpu_memory_utilization` (Gauge) — if available from vLLM stats

#### [NEW] [logging_config.py](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/app/logging_config.py)
- `structlog` configured with JSON renderer for production, console renderer for dev
- Add `request_id`, `service=layer1`, timestamp processors
- Bind to uvicorn logger

#### [NEW] [Dockerfile](file:///home/grishma/Desktop/agentic-model/layer1_serving/serve/Dockerfile)
- Base: `nvidia/cuda:12.4.1-runtime-ubuntu22.04`
- Install Python 3.11, vLLM, FastAPI, uvicorn, prometheus_client, structlog
- Copy app code
- `ENTRYPOINT`: `uvicorn app.main:app --host 0.0.0.0 --port 8100`
- Expect model path via `MODEL_PATH` env var (volume-mounted)

---

### Component 4: RAG Pipeline (`layer2_agents/app/rag/`)

#### [NEW] [chunker.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/chunker.py)
- `RecursiveCharacterTextSplitter` with `chunk_size=512, chunk_overlap=50`
- Metadata preservation: source filename, page number, chunk index

#### [NEW] [ingest.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/ingest.py)
- Accept PDF file path or directory of PDFs
- Extract text via PyMuPDF (`fitz`)
- Chunk via `chunker.py`
- Embed via `sentence-transformers/all-MiniLM-L6-v2`
- Upsert into ChromaDB persistent collection
- Return ingestion stats (num docs, num chunks, collection size)

#### [NEW] [retriever.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/rag/retriever.py)
Three-stage retrieval:
1. **Dense search**: ChromaDB `.query()` with embedding
2. **Sparse search**: BM25 via `rank-bm25` over the same collection's documents
3. **Fusion**: Reciprocal Rank Fusion to merge results
4. **Rerank**: `cross-encoder/ms-marco-MiniLM-L-6-v2` on top-50 candidates → return top-10

Returns `list[RetrievedChunk]` with text, source, score, page number.

---

### Component 5: External Tool Clients (`layer2_agents/app/tools/`)

#### [NEW] [arxiv_client.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/arxiv_client.py)
- Async wrapper around the `arxiv` Python library
- `search_papers(query, max_results=10)` → returns title, abstract, authors, PDF URL, published date
- `download_pdf(paper_id, dest_dir)` → downloads PDF for RAG ingestion
- Retry logic with exponential backoff (ArXiv rate limits)

#### [NEW] [semantic_scholar.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/semantic_scholar.py)
- Async `httpx` client hitting `api.semanticscholar.org/graph/v1/paper/search`
- `search_papers(query, limit=10)` → returns title, abstract, year, citation count, TLDR, paper ID
- Fields: `title,abstract,year,citationCount,tldr,externalIds`
- Rate limit handling (100 req / 5 min without key)
- Optional API key from env var

#### [NEW] [llm_client.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/tools/llm_client.py)
- Async `httpx` client that calls Layer 1's `POST /v1/generate`
- `generate(prompt, max_tokens, temperature)` → returns text
- Includes health check, retries (3x with backoff), timeout (60s)
- Configurable base URL via env var `LLM_SERVICE_URL`

---

### Component 6: LangGraph Agent Orchestration (`layer2_agents/app/graph/`)

#### [NEW] [state.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/state.py)
```python
class AgentState(TypedDict):
    topic: str                          # Original research topic
    sub_questions: list[str]            # From Planner
    search_results: list[PaperResult]   # From Search Agent
    retrieved_chunks: list[RetrievedChunk]  # From RAG Agent
    draft_report: str                   # From Writer Agent
    critic_score: float                 # From Critic Agent
    critic_feedback: str                # From Critic Agent
    iteration: int                      # Loop counter (max 3)
    final_report: str                   # Final output
    error_count: int                    # For retry routing
    last_error: str | None              # For debugging
```

#### [NEW] [nodes/planner.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/planner.py)
- Calls LLM client with a structured prompt:
  *"Given the topic '{topic}', generate 3-5 specific sub-questions that would need to be answered for a comprehensive research report. Return as JSON array."*
- Parses JSON response → updates `sub_questions`
- Fallback: if JSON parse fails, split by newlines

#### [NEW] [nodes/searcher.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/searcher.py)
- For each sub-question, queries both ArXiv and Semantic Scholar in parallel (`asyncio.gather`)
- Deduplicates results by title similarity
- Downloads top-K PDFs (configurable, default 5) for RAG ingestion
- Updates `search_results` with merged, deduplicated paper metadata

#### [NEW] [nodes/retriever.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/retriever.py)
- Ingests downloaded PDFs into ChromaDB (if not already ingested)
- For each sub-question, runs hybrid retrieval
- Aggregates top chunks across all sub-questions
- Updates `retrieved_chunks`

#### [NEW] [nodes/writer.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/writer.py)
- Constructs a synthesis prompt with:
  - Original topic
  - Sub-questions
  - Retrieved chunks (with source citations)
  - Previous critic feedback (if iteration > 0)
- Calls LLM via `llm_client.generate()` with `max_tokens=2048, temperature=0.3`
- Formats output as structured markdown with inline citations `[1]`, `[2]` etc.
- Updates `draft_report`

#### [NEW] [nodes/critic.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/nodes/critic.py)
- Calls LLM with a scoring prompt:
  *"Rate this research report on: completeness (1-10), accuracy (1-10), citation quality (1-10). Provide specific feedback for improvement. Return as JSON."*
- Parses score → average of three dimensions → `critic_score`
- Updates `critic_feedback` with specific improvement suggestions

#### [NEW] [edges.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/edges.py)
Conditional edge logic:
```python
def should_revise(state: AgentState) -> str:
    if state["critic_score"] >= 7.0:
        return "accept"
    if state["iteration"] >= 3:
        return "accept"  # Max retries, accept best effort
    return "revise"
```

#### [NEW] [builder.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/graph/builder.py)
Assembles the full graph:
```
START → planner → searcher → retriever → writer → critic
                                          ↑                ↓
                                          └── revise ──────┘
                                               (if score < 7)
                                          critic → accept → END
```
- Uses `MemorySaver` checkpointer (sufficient for this project scope — not multi-tenant)
- Compiles graph with `interrupt_before=[]` (no HITL needed for automated flow)

#### [NEW] [main.py](file:///home/grishma/Desktop/agentic-model/layer2_agents/app/main.py)
FastAPI endpoints:
- `POST /research` — accepts `{"topic": "..."}`, invokes graph, returns final report
- `GET /health` — checks ChromaDB + LLM service connectivity
- `GET /metrics` — Prometheus metrics

Metrics:
- `agent_research_total` (Counter)
- `agent_research_duration_seconds` (Histogram)
- `agent_iterations_total` (Counter) — how many critic loops
- `agent_node_duration_seconds` (Histogram, labeled by node name)

---

### Component 7: Observability (`observability/`)

#### [NEW] [prometheus.yml](file:///home/grishma/Desktop/agentic-model/observability/prometheus/prometheus.yml)
```yaml
scrape_configs:
  - job_name: 'layer1-serving'
    static_configs:
      - targets: ['layer1:8100']
    metrics_path: /metrics
  - job_name: 'layer2-agents'
    static_configs:
      - targets: ['layer2:8200']
    metrics_path: /metrics
```

#### [NEW] [autoresearch.json](file:///home/grishma/Desktop/agentic-model/observability/grafana/dashboards/autoresearch.json)
Pre-built Grafana dashboard with panels:
- **Layer 1**: Request rate, p50/p95 latency, tokens/sec, GPU memory
- **Layer 2**: Research requests, avg iterations per request, node execution times, error rate
- **End-to-End**: Total pipeline duration, success rate

---

### Component 8: Docker Compose (`docker-compose.yml`)

#### [NEW] [docker-compose.yml](file:///home/grishma/Desktop/agentic-model/docker-compose.yml)
Services:
- `layer1` — model serving (GPU, port 8100), volume-mounts the quantized model
- `layer2` — agent orchestration (CPU, port 8200), depends on `layer1`
- `chromadb` — persistent vector store (port 8300)
- `prometheus` — metrics scraping (port 9090)
- `grafana` — dashboard (port 3000)

Network: `autoresearch-net` (bridge)

#### [NEW] [.env.example](file:///home/grishma/Desktop/agentic-model/.env.example)
```
MODEL_PATH=/models/mistral-7b-awq
LLM_SERVICE_URL=http://layer1:8100
CHROMA_HOST=chromadb
CHROMA_PORT=8300
SEMANTIC_SCHOLAR_API_KEY=  # optional
```

---

### Component 9: CI/CD (`.github/workflows/`)

#### [NEW] [ci.yml](file:///home/grishma/Desktop/agentic-model/.github/workflows/ci.yml)
- Trigger on push/PR to `main`
- Jobs: lint (`ruff`), type check (`mypy`), unit tests (`pytest`)
- Does NOT run fine-tuning or GPU-dependent tests in CI

---

## Build Order (Sequential, each step verified before next)

| Step | What | Verification |
|------|------|-------------|
| 1 | Project scaffolding — dirs, requirements, configs, Docker skeleton | `tree` shows correct structure |
| 2 | `layer1_serving/finetune/train.py` + `merge_adapters.py` | Run on GPU, produces `merged-model/` dir with valid weights |
| 3 | `layer1_serving/quantize/quantize_awq.py` | Produces `awq-model/`, validation script generates coherent text |
| 4 | `layer1_serving/serve/` — FastAPI + vLLM | `curl POST /v1/generate` returns text; `/health` returns 200; `/metrics` shows counters |
| 5 | `layer2_agents/app/tools/` — ArXiv, S2, LLM clients | Unit tests pass; `test_arxiv.py` returns real papers |
| 6 | `layer2_agents/app/rag/` — ingest + retrieve | Ingest a test PDF, query returns relevant chunks |
| 7 | `layer2_agents/app/graph/nodes/` — each node individually | Unit test each node with mocked dependencies |
| 8 | `layer2_agents/app/graph/builder.py` — wire the graph | E2E test: topic → report (initially without critic loop) |
| 9 | Critic loop + conditional edges | E2E test: verify iteration count, score threshold works |
| 10 | Observability — Prometheus + Grafana | `docker-compose up`, dashboards show real metrics |
| 11 | Polish — README, `.env.example`, CI, Dockerfiles | CI passes, full `docker-compose up` works |

---

## Verification Plan

### Automated Tests
```bash
# Lint + type check
ruff check .
mypy layer1_serving/ layer2_agents/

# Unit tests (no GPU needed — mocked engine)
pytest layer1_serving/serve/tests/ -v
pytest layer2_agents/tests/ -v

# Integration test (requires running Layer 1)
pytest layer2_agents/tests/test_graph_e2e.py -v --timeout=120

# E2E smoke test
./scripts/test_e2e.sh  # Sends a topic, waits for report, validates structure
```

### Manual Verification
- **Layer 1**: `curl -X POST http://localhost:8100/v1/generate -H 'Content-Type: application/json' -d '{"prompt": "Explain transformers", "max_tokens": 200}'`
- **Layer 2**: `curl -X POST http://localhost:8200/research -H 'Content-Type: application/json' -d '{"topic": "Recent advances in efficient attention mechanisms"}'`
- **Grafana**: Open `http://localhost:3000`, verify dashboard panels populate with live data
- **Demo**: Record a screen capture of the full flow for portfolio

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Separate Docker services for L1 and L2 | L1 needs GPU; L2 is CPU-only. Different scaling profiles. Mirrors real production architectures. |
| `MemorySaver` over PostgresSaver | This is a single-user research tool, not multi-tenant SaaS. Postgres adds complexity without benefit here. Mention in interviews that you'd use PostgresSaver in production. |
| BM25 via `rank-bm25` + dense via ChromaDB (not Chroma native hybrid) | More explicit control, easier to explain in interviews, and `rank-bm25` is well-understood. |
| Critic threshold of 7.0, max 3 iterations | Prevents infinite loops while demonstrating the concept. Configurable via env var. |
| structlog over stdlib logging | JSON-structured logs with request correlation — exactly what production systems use. |
| FastAPI custom wrapper over vLLM's built-in server | Shows you understand both options. Custom wrapper lets you add business logic, custom metrics, auth. |

---

## Timeline Estimate

| Phase | Duration | Deliverable |
|-------|----------|-------------|
| Scaffolding + Layer 1 serve (no fine-tune yet, use base model) | 2-3 days | Working `/v1/generate` endpoint |
| Fine-tune + quantize scripts | 2-3 days | AWQ model checkpoint |
| Layer 2 tools + RAG | 2-3 days | Working retrieval pipeline |
| LangGraph agents | 3-4 days | Full agent graph with critic loop |
| Observability + Docker Compose | 2 days | Grafana dashboard |
| Polish + README + tests | 2 days | Portfolio-ready repo |

**Total: ~2-3 weeks of focused work**

> [!NOTE]
> I'll start with Step 1 (scaffolding) and Step 4 (serving with the base model) so you have something running immediately. Fine-tuning and quantization are "offline" tasks that can run on vast.ai while we build the agent layer locally.
