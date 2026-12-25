# 🔬 AI Research Assistant

A **production-ready, full-stack AI Research Assistant** built with Streamlit, LangChain, Groq, and FAISS. Upload PDFs, chat with your documents, and run multi-agent research analysis — all in a clean, modern UI.

---

## ✨ Features

| Category | Features |
|---|---|
| **Auth** | Register, Login, Logout · BCrypt hashing · SQLite persistence |
| **Upload** | Multi-PDF upload · Chunking · Embeddings (MiniLM-L6-v2) · FAISS indexing |
| **Chat** | RAG-powered QA · Chat history · Persistent conversations · Source citations |
| **Research** | Summary · Key Insights · FAQ Generator · Action Items · Deep Research |
| **Citations** | Extract & reformat in APA / MLA / Chicago |
| **Export** | Download as styled PDF or plain TXT |
| **Security** | Env vars · Password hashing · Input validation · No hardcoded secrets |
| **DevOps** | Dockerfile · Docker Compose · GitHub Actions CI/CD |

---
## 📸 Screenshots

### 1. PDF Upload and Processing
![PDF Upload](assets/screenshots/193515_redacted.png)

### 2. Document Summarization
![Document Summarization](assets/screenshots/193612_redacted.png)

### 3. Key Insights
![Key Insights](assets/screenshots/193639_redacted.png)

### 4. Deep Research
![Deep Research](assets/screenshots/193716_redacted.png)

### 5. Chat with Documents
![Chat with Documents](assets/screenshots/194024_redacted.png)

### 6. AI-Generated Recommendations
![AI Recommendations](assets/screenshots/194107_redacted.png)

---

## 🏗️ Architecture

```
project/
├── app.py                   # Main Streamlit app (routing, UI)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
│
├── agents/                  # Multi-agent system
│   ├── research_agent.py    # Deep analysis & action items
│   ├── summarization_agent.py
│   ├── qa_agent.py          # Grounded Q&A + FAQ generation
│   └── citation_agent.py    # APA/MLA/Chicago extraction
│
├── database/
│   ├── models.py            # SQLAlchemy ORM (User, Conversation, Message, Document)
│   └── db_manager.py        # All CRUD operations
│
├── rag/
│   ├── document_processor.py  # PDF loading & chunking
│   └── retriever.py           # FAISS vector store management
│
├── utils/
│   ├── auth.py              # BCrypt + session helpers
│   ├── helpers.py           # Formatting, validation, timing
│   └── logger.py            # Rotating file + console logging
│
├── exports/
│   └── export_manager.py    # ReportLab PDF + TXT generation
│
├── uploads/                 # Saved PDFs (per-user subdirs)
├── vectorstore/             # FAISS indices (per-user subdirs)
├── exports/                 # Generated export files
└── logs/                    # Rotating application logs
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.10+
- A **Groq API key** — get one free at [console.groq.com](https://console.groq.com)

### 1 · Clone & create environment

```bash
git clone https://github.com/your-username/ai-research-assistant.git
cd ai-research-assistant

python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows
venv\Scripts\activate
```

### 2 · Install dependencies

```bash
pip install --upgrade pip
# CPU-only PyTorch (recommended for most deployments)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> ⏱ First run downloads the `sentence-transformers/all-MiniLM-L6-v2` model (~80 MB). Subsequent runs use the local cache.

### 3 · Configure environment

```bash
cp .env.example .env
# Open .env in your editor and set GROQ_API_KEY
```

Minimum required:
```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

### 4 · Run

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 🐳 Docker Deployment

### Build & run with Docker

```bash
# Build image
docker build -t ai-research-assistant .

# Run (pass your Groq key)
docker run -p 8501:8501 \
  -e GROQ_API_KEY=your_key_here \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/vectorstore:/app/vectorstore \
  -v $(pwd)/database:/app/database \
  ai-research-assistant
```

### Docker Compose (recommended)

```bash
# Create .env with your GROQ_API_KEY first
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## ☁️ Cloud Deployment

### Streamlit Cloud (free)

1. Push the repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Select your repo and `app.py`
4. Under **Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_key_here"
   ```
5. Click **Deploy**

### Railway / Render

1. Connect your GitHub repo
2. Set the start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
3. Add `GROQ_API_KEY` as an environment variable

---

## 🔧 Configuration Reference

All settings via `.env`:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Groq API key |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model ID |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K_RETRIEVAL` | `5` | Number of chunks retrieved per query |
| `DB_PATH` | `database/research_assistant.db` | SQLite file path |
| `MAX_UPLOAD_SIZE_MB` | `200` | Maximum PDF size |

---

## 🤖 Multi-Agent System

| Agent | Role | Temperature |
|---|---|---|
| **ResearchAgent** | Deep analysis, gap identification, follow-up questions, action items | 0.3 |
| **SummarizationAgent** | Structured summaries, abstracts, bullet-point digests | 0.1 |
| **QAAgent** | Grounded Q&A with page citations, FAQ generation | 0.05 |
| **CitationAgent** | Extract & reformat references (APA / MLA / Chicago) | 0.0 |

All agents use `openai/gpt-oss-120b` via the Groq API.

---

## 🔐 Security Notes

- Passwords hashed with **bcrypt** (12 rounds)
- All secrets loaded from **environment variables** — never hardcoded
- Per-user isolated vector stores and upload directories
- Input validated on both username and email before DB insertion
- SQL injection prevented by SQLAlchemy ORM parameterised queries

---

## 🧪 Running Tests

```bash
pip install pytest pytest-cov
pytest tests/ -v --cov=.
```

---

## 📄 License

No license specified. All rights reserved.

---

## 🙏 Tech Stack

| Layer | Technology |
|---|---|
| Frontend | [Streamlit](https://streamlit.io) |
| LLM | [Groq](https://groq.com) · openai/gpt-oss-120b |
| AI Framework | [LangChain](https://langchain.com) |
| Embeddings | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Vector DB | [FAISS](https://github.com/facebookresearch/faiss) |
| Database | SQLite via [SQLAlchemy](https://sqlalchemy.org) |
| PDF Export | [ReportLab](https://reportlab.com) |
| Auth | [bcrypt](https://pypi.org/project/bcrypt/) |
