# Student Study Assistant

## 1. Overview

**Student Study Assistant** is a local, AI-powered **Retrieval-Augmented Generation (RAG)** web application designed to help students study and learn from their own educational materials. It allows students to ask questions, explore different subjects, and receive clear, context-aware answers grounded in their provided study resources rather than relying solely on an LLM's general knowledge.

The application is designed to be **topic-independent and extensible**. While it initially uses Computer Networks as its primary study domain, users can add new topics—such as Operating Systems, Databases, or any other subject—and provide the corresponding study materials. The RAG pipeline processes and indexes these materials, enabling the assistant to retrieve relevant information and answer questions based on the newly added content.

### Key Features

- **Multi-Topic Study Assistant:** Supports multiple academic subjects through topic-based organization, allowing students to switch between subjects and study each one independently.
- **Custom Data Integration:** Users can add new topics and provide their own supported study materials. The system processes, chunks, embeds, and indexes the content to make it searchable.
- **Grounded Study Answers:** Retrieves relevant passages from the selected topic before generating answers, helping reduce hallucinations and keeping responses grounded in the provided materials.
- **Book & Page Citations:** Provides source references, including textbook names, sections, and page numbers, so students can trace answers back to the original study materials.
- **Local & Private Processing:** Uses **Ollama** (`llama3.2`), **Sentence Transformers**, and a persistent **ChromaDB** vector store to run the AI pipeline locally without relying on external LLM APIs.
- **Multi-Chat Web Interface:** Provides a **Streamlit** interface with multiple independent chat sessions, topic filtering, sample questions, backend health monitoring, and Markdown study-note export.
- **Extensible Architecture:** Organizes study materials using topic-based folders and metadata (e.g., `data/raw/<topic>/`), making it possible to expand the knowledge base with additional subjects without redesigning the core RAG architecture.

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

The project is a **topic-based Academic Study Assistant** designed to index textbooks and study notes by subject. The initial topic implemented is **Computer Networks**.

### Dataset & Processing

- **Source Corpus (Initial Topic — `computer_networks`):** 2 digitally generated PDF textbooks (text-extractable directly with `pypdf`, with **no OCR or Computer Vision** required):
  - `Computer Networks, Fourth Edition, by Andrew S. Tanenbaum, Prentice Hall, 2003.pdf` — **665 total pages**
  - `computer_network_introduction.pdf` — **285 total pages**
- **Total Volume:** **950 total pages**
- **Text Cleaning:** Normalizes whitespace, rejoins words split by line-break hyphenation, filters out empty or low-text pages, and removes recurring page-number footers and running page headers while retaining chapter titles as metadata.
- **Hybrid Chunking Strategy:** Detects chapter and section boundaries across pages, splits large sections into fixed-size chunks with intra-section overlap along natural text boundaries, and preserves structural chapter/section context with every chunk.
- **Stored Metadata:** Each chunk stores its source filename, topic, chapter, section, page range, and chunk index for accurate citations and topic-based filtering.
- **Embedding Model:** `all-MiniLM-L6-v2` (Sentence Transformers) generating normalized cosine embeddings persisted in **ChromaDB**.

### Obtaining & Placing the Data

The raw source documents are included directly in the **`data/raw/`** directory of this GitHub repository (under `data/raw/computer_networks/`).

1. After cloning the repository, the Computer Networks textbooks are already available in `data/raw/computer_networks/`.
2. To add a new study subject, create a new subfolder under `data/raw/<topic_name>/` and place your PDF or `.txt` files inside it.
3. Run `notebooks/rag_pipeline.ipynb` top-to-bottom to build and persist the vector store in `backend/data/vector_store/`.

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
pip install -r requirements.txt
```

_(To build the vector store from the PDFs, open `notebooks/rag_pipeline.ipynb`, select your `.venv` virtual environment as the kernel, and run all cells (**Run All** / **Kernel → Restart & Run All**). This will automatically generate the persisted ChromaDB database and `config.json` inside `backend/data/vector_store/`.)_\_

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

![Evaluation Results - Part 1](docs/screenshots/evaluation_1.png)

![Evaluation Results - Part 2](docs/screenshots/evaluation_2.png)

## 10. Screenshots of the Running App

### Main Interface (Welcome Screen & Sample Questions)

![Main Interface](docs/screenshots/main_interface.png)

### First Question

![First Question](docs/screenshots/first_question.png)

### Second Question

![Second Question](docs/screenshots/second_question.png)

### Unknown Question

![Unknown Question](docs/screenshots/unknown_question.png)
