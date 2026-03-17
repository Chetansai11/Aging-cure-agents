# Aging Cure AI Agent System

A multi-agent AI system that runs **50–52+ simultaneous clinical-trial simulations**, each managed by a dedicated **Simulation Agent** and orchestrated by a **General Agent**. The system continuously searches for aging-related cures by aggregating results, synthesising literature, and dynamically creating new agents.

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    General Agent                         │
│  (aggregation, cure evaluation, meta-dispatch, decide)   │
│                                                          │
│  ┌──────────────┐  ┌──────────────────────────────────┐  │
│  │ Meta-Agents  │  │  Knowledge Store (cures, trends) │  │
│  │  Literature  │  └──────────────────────────────────┘  │
│  │  Synthetic   │                                        │
│  └──────────────┘                                        │
└──────────────┬───────────────────────────────────────────┘
               │  OrchestrationHub (pub/sub messages)
    ┌──────────┼──────────┬───────────┐
    ▼          ▼          ▼           ▼
┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐
│Agent 0 │ │Agent 1 │ │Agent 2 │ │ ...N   │
│ verify │ │ verify │ │ verify │ │        │
│improve │ │improve │ │improve │ │        │
│research│ │research│ │research│ │        │
│  cure  │ │  cure  │ │  cure  │ │        │
│ ideas  │ │ ideas  │ │ ideas  │ │        │
└────────┘ └────────┘ └────────┘ └────────┘
```

### Key components

| Module | Purpose |
|--------|---------|
| `src/main.py` | Entry point — `AgentSystem` class with `init_agents()`, `start_system()`, `setup_health()`, `shutdown()` |
| `src/general_agent/` | Aggregation, cure-confidence scoring, meta-agent dispatch, new-agent decisions |
| `src/simulation_agent/` | Per-simulation 5-task loop (verify → improve → research → cure → ideas) |
| `src/orchestration/` | Message hub, pub/sub, agent registration |
| `src/llm/` | Google GenAI client with 3-stage JSON fallback, rate limiter, circuit breaker, caching |
| `src/external_apis/` | ClinicalTrials.gov, PubMed, EU CTR, Tavily web search |
| `src/meta_agents/` | Literature synthesis, synthetic trial design |
| `src/memory/` | Per-agent JSON memory, GeneralKnowledge store, optional SQLite backend |
| `src/rag/` | Optional ChromaDB vector store for retrieval-augmented generation |
| `dashboard/app.py` | Streamlit dashboard for real-time observability |

### Resilience patterns

- **LLM JSON fallback**: strict parse → retry with tightened prompt → model-based repair → safe default
- **Rate limiting**: global concurrency + per-minute cap with task-priority support
- **Circuit breaker**: per-provider breaker via pybreaker
- **Failed report isolation**: `FAILED` notebook reports excluded from aggregation and cure evaluation
- **Retry with backoff**: tenacity-based retries with jitter for LLM and external API calls

## Quick start

### Prerequisites

- Python 3.10+
- A Google API key (`GOOGLE_API_KEY`) for Gemini, or use mock mode

### Setup

```bash
cd aging-cure-agents
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### Run with mock LLM (no API key needed)

```bash
# Windows
set LLM_PROVIDER=mock
python -m src.main

# Linux / macOS
LLM_PROVIDER=mock python -m src.main
```

### Run with a real LLM

```bash
# Set your API key
export GOOGLE_API_KEY=your-key-here

python -m src.main
```

### Launch the dashboard

```bash
python -m streamlit run dashboard/app.py --server.headless=true
```

### CLI

```bash
python cli.py run --profile test          # run with test settings
python cli.py run --max-agents 10         # limit to 10 agents
python cli.py dashboard                   # launch Streamlit dashboard
python cli.py test                        # run test suite
```

### Stop

Press **Ctrl+C** for graceful shutdown (SIGINT/SIGTERM handled).

## Configuration

All settings live in `config/settings.yaml` and can be overridden via environment variables.

Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `system.max_simulations` | 52 | Max simulation agents |
| `llm.provider` | `google-genai` | LLM provider (`google-genai`, `vertex`, `mock`) |
| `llm.max_concurrent_calls` | 5 | Global LLM concurrency cap |
| `llm.max_calls_per_minute` | 30 | Global LLM rate limit |
| `general_agent.cure_confidence_threshold` | 0.75 | Threshold to emit CURE_FINDING |
| `general_agent.cure_confidence_use_llm` | false | Use LLM for cure confidence scoring |
| `metrics.enabled` | true | Expose Prometheus metrics |
| `rag.enabled` | false | Enable ChromaDB vector store |

## Docker

```bash
# Build
docker build -t aging-cure-agents .

# Run
docker run -e GOOGLE_API_KEY=your-key aging-cure-agents

# Or use docker-compose
docker-compose up
```

The Dockerfile uses a multi-stage build to keep the production image small. A `.dockerignore` excludes tests, docs, and development files.

## Kubernetes (Helm)

```bash
helm install aging-cure helm/ \
  --set image.tag=latest \
  --set env.GOOGLE_API_KEY=your-key
```

The Helm chart includes liveness/readiness probes on port 8080.

## Testing

```bash
# Run full test suite with coverage
pytest tests/ -v --tb=short --cov=src --cov-report=term-missing

# Lint
ruff check src/ tests/
```

## CI/CD

GitHub Actions (`.github/workflows/ci.yml`) runs:

1. **Lint** — `ruff check` and `ruff format --check`
2. **Test** — `pytest` with coverage reporting
3. **Build** — Docker image build (on push to main)

## Project structure

```
aging-cure-agents/
├── config/
│   └── settings.yaml          # Full configuration
├── src/
│   ├── main.py                # AgentSystem entry point
│   ├── general_agent/         # General Agent + tasks
│   ├── simulation_agent/      # Simulation Agent + tasks + notebook agent
│   ├── orchestration/         # Message hub + routing
│   ├── llm/                   # LLM client, cache, rate limiter
│   ├── external_apis/         # ClinicalTrials.gov, PubMed, EU CTR, Tavily
│   ├── meta_agents/           # Literature synthesis, synthetic design
│   ├── memory/                # JSON/SQLite memory stores
│   ├── rag/                   # ChromaDB vector store
│   ├── scaling/               # Resource controller, agent creation queue
│   ├── resilience/            # Circuit breaker registry
│   ├── plugins/               # Plugin loader for custom agents/data sources
│   ├── data/                  # Schemas, loader, simulation creation
│   ├── prompts/               # Handoff protocol prompts
│   ├── utils/                 # Logging, health server, Prometheus, webhooks
│   └── workflows/             # Optional LangGraph integration
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── simulations/               # Clinical trial simulation JSON files
├── tests/                     # Unit, integration, and API client tests
├── helm/                      # Kubernetes Helm chart
├── .github/workflows/ci.yml   # CI pipeline (lint → test → build)
├── Dockerfile                 # Multi-stage production image
├── docker-compose.yml         # Local orchestration
├── requirements.txt           # Pinned dependencies
└── README.md
```

## Simulation data format

Each file in `simulations/` should be JSON:

| Field | Description |
|-------|-------------|
| `id` | Unique simulation ID |
| `type` | `retrospective` or `blinded` |
| `disease_or_focus` | Disease / research focus |
| `payload` | Full trial/simulation data |
| `metadata` | Optional metadata |
| `results_known` | `true` / `false` |

## License

Use according to your project agreement.
