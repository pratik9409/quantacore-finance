# Environment Setup — `.env.example` and `requirements.txt`

## .env.example — Complete File

```ini
# OpenAI
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o
OPENAI_MINI_MODEL=gpt-4o-mini

# HuggingFace
HF_TOKEN=hf_...
HF_FINSAGE_MODEL=mistralai/Mistral-7B-Instruct-v0.3

# Neo4j AuraDB (free tier at aura.neo4j.io)
NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...

# Weights & Biases
WANDB_API_KEY=...
WANDB_PROJECT=quantacore-finance
WANDB_ENTITY=your-username

# App
APP_ENV=development
APP_HOST=0.0.0.0
APP_PORT=8000
LOG_LEVEL=INFO

# Data Paths
FAISS_INDEX_PATH=./data/faiss_index
CHECKPOINTS_DIR=./checkpoints
REPORTS_DIR=./reports
DATA_RAW_DIR=./data/raw

# Feature Flags
ENABLE_FINSAGE=true
ENABLE_EARNINGS_ALPHA=true
ENABLE_CREW_MA=true
ENABLE_TEMPORAL_RAG=true
```

---

## requirements.txt — Exact Versions (Do NOT Approximate)

```txt
# Core API
fastapi==0.115.0
uvicorn[standard]==0.30.6
pydantic==2.8.2
pydantic-settings==2.4.0
python-multipart==0.0.9
httpx==0.27.2
aiofiles==24.1.0

# ML / Deep Learning
torch==2.4.0
torchvision==0.19.0
transformers==4.44.2
accelerate==0.34.0

# Fine-Tuning
trl==0.11.1
peft==0.12.0
bitsandbytes==0.44.1

# NLP
sentence-transformers==3.1.0
tokenizers==0.19.1

# Knowledge Graph
neo4j==5.24.0
langchain-neo4j==0.1.0

# Vector Store
faiss-cpu==1.8.0.post1

# Agent Frameworks
langchain==0.2.16
langchain-openai==0.2.0
langchain-community==0.2.16
langgraph==0.2.19
crewai==0.67.0
crewai-tools==0.12.0

# LlamaIndex
llama-index==0.11.13
llama-index-vector-stores-faiss==0.2.0

# Data & Finance
yfinance==0.2.43
pandas==2.2.2
numpy==1.26.4
scipy==1.14.1
scikit-learn==1.5.2
xgboost==2.1.1

# Audio Processing
openai-whisper==20240930
librosa==0.10.2
soundfile==0.12.1

# PDF / Document Processing
pdfplumber==0.11.4
PyMuPDF==1.24.10
python-docx==1.1.2

# Report Generation
weasyprint==62.3
jinja2==3.1.4

# Backtesting
vectorbt==0.26.2

# Explainability
shap==0.46.0

# Experiment Tracking
wandb==0.17.9
mlflow==2.16.0

# Monitoring
evidently==0.4.30
prometheus-fastapi-instrumentator==7.0.0

# Logging
loguru==0.7.2

# Visualization
matplotlib==3.9.2
seaborn==0.13.2
plotly==5.23.0

# Testing
pytest==8.3.3
pytest-asyncio==0.24.0
pytest-cov==5.0.0

# Code Quality
black==24.8.0
ruff==0.6.5
mypy==1.11.2
```

---

## .gitignore — Required Additions to Python Standard

Add these entries on top of the standard Python `.gitignore`:

```
checkpoints/
data/raw/
wandb/
mlruns/
*.gguf
reports/
*.env
!.env.example
logs/
```
