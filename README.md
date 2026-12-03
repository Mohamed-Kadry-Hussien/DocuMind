# Computer Networks Study Assistant

## 1. Overview

**Computer Networks Study Assistant** is a local, AI-powered **Retrieval-Augmented Generation (RAG)** web application built to help students study Computer Networks directly from their course textbooks. Instead of relying on an LLM's unverified memory, the assistant retrieves relevant passages from indexed PDF textbooks and generates clear, grounded answers with book, section, and page citations.

### Key Features

- **Grounded Study Answers:** Retrieves relevant textbook passages via semantic search before generating an answer, minimizing hallucinations and refusing out-of-domain questions.
- **Book & Page Citations:** Groups cited sources cleanly by book so each textbook name appears once with all referenced pages and sections listed together.
- **100% Local & Private:** Runs completely offline using **Ollama** (`llama3.2`), **Sentence Transformers**, and a disk-persisted **ChromaDB** vector store.
- **Multi-Chat Web Interface:** Modern **Streamlit** UI with multiple independent chat sessions, topic filtering, one-click sample questions, live backend health status, and Markdown study-note export.
- **Extensible by Design:** Uses folder-based `topic` metadata (`data/raw/<topic>/`) so additional subjects (e.g., Operating Systems, Databases) can be added without modifying application code.

## 2. Architecture

```mermaid
flowchart TD
    U["User (Browser)"] -->|"Types question"| FE["Streamlit Frontend\n(Port 8501)"]
    FE -->|"HTTP GET /health & POST /query"| BE["FastAPI Backend\n(Port 8000)"]

    subgraph Services["Backend RAG Services"]
        BE --> RET["Retrieval Service\n(Sentence Transformers + ChromaDB)"]
        RET -->|"Top-K Relevant Chunks + Metadata"| GEN["Generation Service\n(Prompt Builder + Similarity Gate + Citation Formatter)"]
    end

    RET <-->|"Cosine Similarity Search"| DB[("ChromaDB Vector Store\nbackend/data/vector_store/")]
    GEN <-->|"Local LLM Inference (llama3.2)"| OLL["Ollama Server\n(Port 11434)"]
    GEN -->|"Grounded Answer + Grouped Sources"| BE
    BE -->|"JSON Response {answer, sources}"| FE
    FE -->|"Displays Answer & Sources"| U
```

**Request Lifecycle:**

1. The user asks a study question in the web interface.
2. The frontend sends the question to the backend API.
3. The backend searches the indexed textbooks to find the most relevant passages for the selected topic.
4. The retrieved passages and the user's question are combined into a grounded prompt and sent to the local LLM to generate a clear, cited answer.
5. The backend returns the generated answer and its source references to the frontend, where they are displayed in the chat.

## 3. Tech Stack

| Technology                       | Usage                                                            |
| :------------------------------- | :--------------------------------------------------------------- |
| **Python 3.10+**                 | Core programming language across notebook, backend, and frontend |
| **Streamlit**                    | Multi-chat frontend web interface                                |
| **FastAPI & Uvicorn**            | REST API backend with lifespan startup loading and CORS          |
| **Pydantic & pydantic-settings** | Request/response schema validation and `.env` configuration      |
| **ChromaDB**                     | Persistent local vector database (cosine similarity)             |
| **Sentence Transformers**        | Text embeddings (`all-MiniLM-L6-v2`)                             |
| **Ollama (`llama3.2`)**          | Local LLM inference server                                       |
| **PyPDF**                        | Direct PDF text extraction                                       |
| **Pandas & NumPy**               | Data inspection, chunk statistics, and evaluation tables         |
| **Pytest & HTTPX**               | Automated backend API unit testing (`TestClient`)                |
| **Git & Docker**                 | Version control and backend containerization                     |

## 4. Project Structure

```text
DocuMind/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       └── query.py             # GET /health and POST /query endpoints
│   │   ├── core/
│   │   │   └── config.py                # Environment settings loaded via pydantic-settings
│   │   ├── schemas/
│   │   │   └── query.py                 # QueryRequest and QueryResponse schemas
│   │   ├── services/
│   │   │   ├── retrieval.py             # Loads ChromaDB + embedder, performs top-k search
│   │   │   └── generation.py            # Calls Ollama, enforces grounding & formats citations
│   │   ├── utils/
│   │   │   └── logging_config.py        # Application logging configuration
│   │   └── main.py                      # FastAPI app, CORS middleware, lifespan loading
│   ├── data/
│   │   └── vector_store/                # Persisted ChromaDB index + config.json (gitignored)
│   │       └── .gitkeep
│   ├── tests/
│   │   └── test_query.py                # Automated tests (/health, happy path, 422 error)
│   ├── .env.example                     # Backend environment variable template
│   ├── Dockerfile                       # Docker image for FastAPI service
│   └── requirements.txt                 # Backend Python dependencies
│
├── frontend/
│   ├── app.py                           # Streamlit multi-chat Study Assistant UI
│   ├── api_client.py                    # HTTP wrapper reading API_BASE_URL from .env
│   ├── .env.example                     # Frontend environment variable template
│   └── requirements.txt                 # Frontend Python dependencies
│
├── data/
│   ├── raw/                             # Raw PDF textbooks organized by topic (gitignored)
│   │   └── computer_networks/
│   └── evaluation_results.csv           # Saved Phase 2.6 evaluation outputs
│
├── docs/
│   └── screenshots/                     # Screenshots of the running application
│
├── notebooks/
│   └── rag_pipeline.ipynb               # Data loading, cleaning, chunking, indexing & evaluation
│
├── requirements.txt
│
├── .gitignore
└── README.md
```

### Key Directory Responsibilities

- **`backend/`:** Serves the FastAPI REST API, loads the persisted ChromaDB store once at startup via FastAPI `lifespan`, and handles retrieval, grounding, and Ollama calls.
- **`frontend/`:** Provides the Streamlit multi-chat user interface and communicates with the backend exclusively through `API_BASE_URL`.
- **`data/raw/`:** Holds local source textbooks grouped into topic folders (e.g., `computer_networks/`). Excluded from Git due to file size and copyright.
- **`backend/data/vector_store/`:** Stores the persisted ChromaDB files and `config.json` generated by the notebook so FastAPI loads without rebuilding.
- **`notebooks/`:** Contains the reproducible top-to-bottom RAG pipeline and evaluation notebook (`Kernel → Restart & Run All`).

## 5. Domain and Data Description

### Domain

The project is a **topic-based Academic Study Assistant** designed to index textbooks and notes by subject. The initial topic implemented is **Computer Networks**,

### Dataset & Processing

- **Source Corpus (Initial Topic — `computer_networks`):** 2 digitally generated PDF textbooks (text-extractable directly with `pypdf` — **no OCR or Computer Vision** required):
  - `Computer Networks, Fourth Edition, by Andrew S. Tanenbaum, Prentice Hall, 2003.pdf` — **665 total pages** (661 kept, 4 low-text skipped, 0 failed)
  - `computer_network_introduction.pdf` — **285 total pages** (279 kept, 6 low-text skipped, 0 failed)
- **Total Volume:** **950 total pages** (**940 content pages** retained after filtering blank/cover pages under 50 characters).
- **Text Cleaning:** Rejoins line-break hyphenated words (`net-\nwork` → `network`), strips standalone page-number footers (e.g., `18`, `37`, `158`), and strips both alternating running-header formats (`468 CHAPTER 6 • THE LINK LAYER AND LANS` and `6.3 • MULTIPLE ACCESS LINKS AND PROTOCOLS 467`) while capturing chapter names as metadata.
- **Hybrid Chunking Strategy:** Detects Chapter and numbered Section headings across pages, splits large sections into **`1000`-character** chunks with **`150`-character** intra-section overlap (snapped to paragraph/sentence/word boundaries), and prepends `[Chapter: ... | Section: ...]` to preserve context.
- **Stored Metadata:** Each chunk stores `source`, `topic`, `chapter`, `section`, `page`, `page_end`, and `chunk_index`.
- **Embedding Model:** `all-MiniLM-L6-v2` (normalized cosine embeddings persisted in ChromaDB).

### Obtaining & Placing the Data

Because the textbooks are copyrighted and large, `data/raw/` is not committed to GitHub. To build the index locally:

1. Place your Computer Networks PDFs (or `.txt` lecture notes) inside `data/raw/computer_networks/` (or create additional topic folders under `data/raw/<topic_name>/`).
2. Run `notebooks/rag_pipeline.ipynb` top-to-bottom to generate `backend/data/vector_store/`.

## 6. Installation and Setup

### Prerequisites

- **Python 3.10+** (`python --version`)
- **Git** (`git --version`)
- **Ollama** installed locally (`ollama --version`)

### Clone Repository

```bash
git clone https://github.com/Mohamed-Kadry-Hussien/DocuMind.git
cd DocuMind
```

### Create Virtual Environment

Create and activate a single virtual environment at the project root:

```bash
python -m venv .venv
```

- **Windows (PowerShell / CMD):**
  ```bash
  .venv\Scripts\activate
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### Install Dependencies

Install backend and frontend dependencies into your activated `.venv`:

```bash
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

_(To also run the Phase 2 notebook to build `backend/data/vector_store/` from your PDFs, install notebook tools: `pip install jupyter pandas numpy pypdf` and run `notebooks/rag_pipeline.ipynb` with **Kernel → Restart & Run All**.)_

### Configure Environment Variables

Create your local `.env` files from the provided templates (never commit `.env` to GitHub):

- **Windows:**
  ```bash
  copy backend\.env.example backend\.env
  copy frontend\.env.example frontend\.env
  ```
- **macOS / Linux:**
  ```bash
  cp backend/.env.example backend/.env
  cp frontend/.env.example frontend/.env
  ```

### Setup Ollama

Pull the local LLM model and ensure the Ollama server is running:

```bash
ollama pull llama3.2
ollama list
```

_(If Ollama is not running in the background automatically, start it in a separate terminal with `ollama serve`.)_

### Run Backend

From the project root (with `.venv` activated and `backend/data/vector_store/` populated):

```bash
cd backend
pytest -v
uvicorn app.main:app --reload
```

The FastAPI server starts on `http://localhost:8000` (Swagger UI available at `http://localhost:8000/docs`).

### Run Frontend

Open a **second terminal** from the project root with `.venv` activated:

```bash
cd frontend
streamlit run app.py
```

Open `http://localhost:8501` in your browser and verify the sidebar shows **● API & LLM Online**.

## 7. Environment Variables

### Backend (`backend/.env`)

| Variable           | Description                                       | Default / Example                                                   |
| :----------------- | :------------------------------------------------ | :------------------------------------------------------------------ |
| `APP_NAME`         | FastAPI application display title                 | `Study Assistant RAG API`                                           |
| `VECTOR_STORE_DIR` | Path to persisted ChromaDB directory              | `data/vector_store`                                                 |
| `COLLECTION_NAME`  | ChromaDB collection name                          | `study_assistant`                                                   |
| `EMBEDDING_MODEL`  | Sentence Transformers model name                  | `all-MiniLM-L6-v2`                                                  |
| `OLLAMA_MODEL`     | Local Ollama model used for generation            | `llama3.2`                                                          |
| `OLLAMA_HOST`      | Local Ollama server base URL                      | `http://localhost:11434`                                            |
| `TOP_K`            | Number of chunks retrieved per query              | `5`                                                                 |
| `TEMPERATURE`      | LLM sampling temperature (kept low for grounding) | `0.1`                                                               |
| `CORS_ORIGINS`     | Comma-separated allowed frontend origins          | `http://localhost:8501,http://localhost:7860,http://localhost:3000` |
| `LOG_LEVEL`        | Console logging level                             | `INFO`                                                              |

### Frontend (`frontend/.env`)

| Variable                  | Description                                          | Default / Example       |
| :------------------------ | :--------------------------------------------------- | :---------------------- |
| `API_BASE_URL`            | FastAPI backend base URL (read strictly from `.env`) | `http://localhost:8000` |
| `REQUEST_TIMEOUT_SECONDS` | Request timeout waiting for local LLM inference      | `120`                   |

## 8. API Reference

| Method | Endpoint  | Description                                                  |
| :----- | :-------- | :----------------------------------------------------------- |
| `GET`  | `/health` | Check backend, vector store, and Ollama readiness            |
| `POST` | `/query`  | Submit a question and receive a grounded answer with sources |

### Health Check

```bash
curl http://localhost:8000/health
```

**Expected Response (`200 OK`):**

```json
{
  "status": "ok",
  "vector_store_loaded": true,
  "llm_ready": true
}
```

### Query Endpoint

Accepts a JSON body with `question` (required, non-blank string) and `topic` (optional string filter such as `"computer_networks"` or `null`). Returns `422 Unprocessable Entity` on missing/blank input and `503 Service Unavailable` if services are not initialized.

### Example Request

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the main difference between TCP and UDP?",
    "topic": "computer_networks"
  }'
```

**Example Response (`200 OK`):**

```json
{
  "answer": "TCP provides a reliable, connection-oriented transport service with congestion control and a 20-byte header, whereas UDP provides a faster, unreliable, connectionless service with an 8-byte header and no connection state.\n\n**Sources**\n- **computer_network_introduction.pdf** — p. 173 (3.1.2 Overview of the Transport Layer in the Internet), p. 182 (3.3 Connectionless Transport: UDP)",
  "sources": [
    "**computer_network_introduction.pdf** — p. 173 (3.1.2 Overview of the Transport Layer in the Internet), p. 182 (3.3 Connectionless Transport: UDP)"
  ]
}
```

## 9. Evaluation Results

The RAG pipeline was evaluated in Phase 2.6 (`notebooks/rag_pipeline.ipynb`) across **11 test questions**—10 core Computer Networks questions and 1 out-of-domain question—against four criteria:

1. **Retrieval Relevance:** Did top-k search return the right chapter/section?
2. **Factual Correctness:** Is the answer technically accurate according to the textbooks?
3. **Citation Grounding:** Is the answer supported by retrieved chunks rather than outside knowledge?
4. **Hallucination Refusal:** Does the assistant refuse cleanly when the topic is absent from the books?

|  #  | Question                                                               | Top Retrieved Source                                             | Top Cosine Sim |                                  Result                                  |
| :-: | :--------------------------------------------------------------------- | :--------------------------------------------------------------- | :------------: | :----------------------------------------------------------------------: |
|  1  | What are the seven layers of the OSI reference model?                  | Tanenbaum — _1.4.1 The OSI Reference Model_ (p. 37)              |     0.6969     | Partial _(design principles retrieved; full layer list spans next page)_ |
|  2  | How does the TCP three-way handshake establish a connection?           | Kurose & Ross — _3.5.6 TCP Connection Management_ (p. 237)       |     0.7184     |                                   PASS                                   |
|  3  | What is the main difference between TCP and UDP?                       | Kurose & Ross — _3.1.2 Overview of the Transport Layer_ (p. 173) |     0.6902     |                                   PASS                                   |
|  4  | What is the purpose of ARP in a local area network?                    | Tanenbaum — _5.6.3 Internet Control Protocols_ (p. 342)          |     0.6266     |                                   PASS                                   |
|  5  | How does DNS resolve a domain name to an IP address?                   | Tanenbaum — _7.1 DNS—The Domain Name System_ (p. 444)            |     0.7000     |                                   PASS                                   |
|  6  | What is the difference between circuit switching and packet switching? | Tanenbaum — _2.5.5 Switching_ (p. 113)                           |     0.7575     |                                   PASS                                   |
|  7  | How does CSMA/CD handle collisions in Ethernet?                        | Tanenbaum — _4.3.6 Switched Ethernet_ (p. 211)                   |     0.7105     |                                   PASS                                   |
|  8  | What is the role of the sliding window protocol in flow control?       | Tanenbaum — _3.4 Sliding Window Protocols_ (p. 158)              |     0.6788     |                                   PASS                                   |
|  9  | How does Dijkstra's shortest path routing algorithm work?              | Tanenbaum — _5.2.5 Link State Routing_ (p. 272)                  |     0.7073     |                                   PASS                                   |
| 10  | What are the main differences between IPv4 and IPv6?                   | Tanenbaum — _5.6.8 IPv6_ (p. 354)                                |     0.7513     |                                   PASS                                   |
| 11  | What is the best recipe for baking a chocolate cake? _(Out-of-domain)_ | Low-similarity chunks (properly refused)                         |     0.1629     |                             PASS _(Refused)_                             |

_(Full raw answers and retrieved sources are saved in `data/evaluation_results.csv`.)_

### Observed Failure Cases & Mitigations

- **Header/footer noise inside chunks:** Standalone page numbers (`18`, `37`, `158`) and alternating running headers initially appeared inside retrieved passages. _Mitigation:_ Added regex-based header and page-number stripping in Phase 2.1 while keeping chapter titles as metadata.
- **False chapter headings in preface prose:** Sentences such as _"Chapter 2 has been reorganized..."_ initially triggered chapter splits. _Mitigation:_ Tightened `CHAPTER_RE` to require explicit chapter punctuation (`Chapter N. Title`) or ALL-CAPS `CHAPTER N`.
- **Sources attached to out-of-domain refusals:** Vector search always returns nearest neighbors even at low similarity (`0.16`). _Mitigation:_ Added a `MIN_SIMILARITY = 0.30` gate and refusal check in `GenerationService` so out-of-domain questions return an immediate refusal with `sources = []`.

## 10. Screenshots

> **Note (TODO before final push):** Create `docs/screenshots/`, capture these 4 real screenshots while FastAPI (`:8000`) and Streamlit (`:8501`) are running, save them with the filenames below, and delete this note block.

### Main Interface (Welcome Screen & Sample Questions)

### Generated Answer with Grouped Book Sources

### API Documentation (FastAPI Swagger UI)

### Additional Features (Multi-Chat Sidebar, Topic Filter & Markdown Export)

## 11. Troubleshooting

- **`Cannot connect to the backend at http://localhost:8000`:** Ensure FastAPI is running (`cd backend && uvicorn app.main:app --reload`) and that `frontend/.env` has `API_BASE_URL=http://localhost:8000`.
- **Ollama connection error / timeout:** Confirm Ollama is running (`ollama list` or run `ollama serve` in a separate terminal) and that `OLLAMA_MODEL` in `backend/.env` matches a pulled model (`ollama pull llama3.2`).
- **`Vector store directory not found`:** Run `notebooks/rag_pipeline.ipynb` (**Kernel → Restart & Run All**) after placing your PDFs in `data/raw/computer_networks/` so `backend/data/vector_store/` is populated.
- **`PermissionError` on Windows when re-running the notebook:** Stop `uvicorn` (`Ctrl+C`) before re-running Section 2.3/2.7 so the ChromaDB SQLite/HNSW files are not locked by another process.

## 12. Future Improvements

- **Multi-Subject Expansion:** Add additional subject folders under `data/raw/` (e.g., Operating Systems, Algorithms, Databases) and expose them in the Streamlit topic selector.
- **Hybrid Search & Reranking:** Combine dense vector search with BM25 keyword retrieval and a cross-encoder reranker to improve multi-page recall (such as full list questions like Q1).
- **Persistent Chat History:** Store multi-chat sessions in SQLite or JSON so conversations persist across browser refreshes.
- **Streaming Responses:** Stream tokens from Ollama through FastAPI Server-Sent Events (SSE) into Streamlit for faster perceived response times.
- **In-App PDF Upload:** Allow students to upload new lecture slides or notes directly from the UI and index them incrementally into ChromaDB.
