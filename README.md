# Dynamic Multi-Document RAG Assistant

[![CI](https://github.com/Javiergs02/RAG_project/actions/workflows/ci.yml/badge.svg)](https://github.com/Javiergs02/RAG_project/actions/workflows/ci.yml)

A containerized **Retrieval-Augmented Generation (RAG)** system that allows users to upload one or more PDF documents, build a temporary semantic knowledge base, and interact with the documents through a conversational interface.

The system combines **semantic vector retrieval** with a locally hosted **Llama 3.2** model to generate responses grounded in the uploaded documentation. Retrieved sources are preserved at document and page level to improve answer traceability.

---

## Overview

Large Language Models can generate fluent answers, but they do not automatically have access to private or domain-specific documents.

This project addresses that problem by implementing a complete RAG pipeline:

```text
                    PDF DOCUMENTS
                          │
                          ▼
                  ┌───────────────┐
                  │   PyMuPDF     │
                  │ Text Extract  │
                  └───────┬───────┘
                          │
                          ▼
                  ┌───────────────┐
                  │    Chunking   │
                  └───────┬───────┘
                          │
                          ▼
                  ┌────────────────────┐
                  │ SentenceTransformers│
                  │  all-MiniLM-L6-v2  │
                  └─────────┬──────────┘
                            │
                       Embeddings
                            │
                            ▼
                     ┌────────────┐
                     │  ChromaDB  │
                     │ Vector DB  │
                     └─────┬──────┘
                           │
                    Semantic Retrieval
                           │
                           ▼
                    Relevant Chunks
                           │
                           ▼
                     ┌────────────┐
                     │  Llama 3.2 │
                     │   Ollama   │
                     └─────┬──────┘
                           │
                           ▼
                  Grounded Response
                    + Source Metadata
```

The embedding model and the language model serve different purposes:

* **Embedding model:** converts document chunks and user queries into vector representations used for semantic retrieval.
* **ChromaDB:** compares the query embedding with stored embeddings and retrieves the most relevant document chunks.
* **Llama 3.2:** receives the retrieved text together with the user's question and generates the final response.

---

## Key Features

### 📄 Dynamic PDF Ingestion

Users can upload one or multiple PDF documents directly through the Streamlit interface.

The system automatically:

1. Extracts text from the PDFs.
2. Splits the text into overlapping chunks.
3. Generates vector embeddings.
4. Stores the embeddings and metadata in ChromaDB.
5. Makes the documents immediately available for querying.

This removes the need to manually modify the source code when adding new documentation.

---

### 🔎 Semantic Retrieval

The system uses:

**`all-MiniLM-L6-v2`**

to generate embeddings for both documents and user queries.

Instead of relying exclusively on keyword matching, the vector database performs similarity-based retrieval to identify chunks that are semantically related to the question.

By default the system retrieves the **top 3 most relevant chunks** (configurable with `TOP_K`). Retrieval is **hybrid**: the semantic ranking from ChromaDB is fused with a BM25 keyword ranking using Reciprocal Rank Fusion (disable with `HYBRID_SEARCH=false`). On the 45 answerable evaluation questions this raised hit@3 from 77.8 % to 84.4 % and MRR from 0.678 to 0.757. An optional cross-encoder reranker (`RERANK=true`) lifts hit@1 from 64.4 % to 68.9 % but leaves hit@3 unchanged and adds about 2 s per question on a CPU, so it is off by default.

Questions the documents cannot answer are declined **before** calling the LLM: if the closest chunk has cosine similarity below `MIN_SIMILARITY`, the app replies that it found no relevant information and returns no sources. On the 45 answerable and 30 unanswerable questions of the evaluation set, the default 0.5 keeps 97.8 % of the answerable questions and declines 80 % of the unanswerable ones (`scripts/calibrate_threshold.py`). The value is tuned for `all-MiniLM-L6-v2` on the KiCad corpus and must be recalibrated if the embedding model changes. Near-domain questions ("How do I set up Git?") are the ones that still slip through.

---

### 🤖 Local LLM Inference

Response generation is handled by:

**Llama 3.2 + Ollama**

The LLM runs locally rather than relying on a hosted inference API.

This architecture is particularly useful for environments where documents may contain sensitive or proprietary information and local processing is preferred.

> Local inference reduces the need to transmit documents and queries to external model providers, although deployment security and infrastructure configuration must still be considered separately.

---

### 📚 Source Traceability

Each document chunk is stored together with metadata including:

```text
source → PDF filename
page   → PDF page number
```

Retrieved sources are returned alongside the generated answer as `(document, page)` pairs, allowing users to identify exactly which pages contributed to the response.

---

### 🔄 Session-Based Knowledge Base

Each document upload creates a new session knowledge base.

When a new set of PDFs is uploaded:

```text
Previous documents
       ↓
Vector collection reset
       ↓
New PDFs processed
       ↓
New embeddings generated
       ↓
New ChromaDB collection
```

This prevents documents from previous sessions from being unintentionally mixed with the current document set.

The current implementation is therefore designed around **single-session knowledge isolation**, rather than persistent multi-user document management.

---

### 👍 User Feedback and Interaction Logging

Users can provide positive or negative feedback on generated responses.

Interactions are appended to a JSONL log (`FEEDBACK_LOG_PATH`):

```json
{
  "timestamp": "2026-01-01T12:00:00+00:00",
  "question": "...",
  "answer": "...",
  "sources": [{"document": "document.pdf", "page": 12}],
  "rating": 1
}
```

This provides a foundation for analysing real interactions and identifying retrieval or generation failures.

---

### 📊 Evaluation

The repository includes 50 questions about the KiCad manuals (45 answerable, 5 unanswerable to test refusal) for offline evaluation (`evaluation/eval_dataset.json`). Each answerable question stores a ground-truth answer and the relevant `(document, page)` pairs with a literal evidence quote, so retrieval can be scored without an LLM. `PYTHONPATH=backend:. python scripts/validate_eval_dataset.py` verifies that every quote really appears on its page of the downloaded corpus.

The evaluation harness (planned, based on Ragas) is designed to measure aspects such as:

* **Faithfulness**
* **Answer Relevancy**
* **Context Precision**
* **Context Recall**

The evaluation dataset can be expanded as the system evolves, allowing different retrieval and chunking strategies to be compared quantitatively.

---

## Technology Stack

| Component        | Technology           | Purpose                                 |
| ---------------- | -------------------- | --------------------------------------- |
| Frontend         | Streamlit            | Document upload and conversational UI   |
| Backend          | FastAPI              | REST API and RAG orchestration          |
| PDF Processing   | PyMuPDF              | Text extraction                         |
| Embeddings       | SentenceTransformers | Semantic vector generation              |
| Embedding Model  | `all-MiniLM-L6-v2`   | Document/query embeddings               |
| Vector Database  | ChromaDB             | Vector storage and similarity retrieval |
| LLM              | Llama 3.2            | Response generation                     |
| Local Inference  | Ollama               | Local LLM serving                       |
| Containerization | Docker               | Reproducible deployment                 |
| Orchestration    | Docker Compose       | Multi-container application             |

---

## Architecture

The application follows a containerized client-server architecture:

```text
┌─────────────────────────────────────────────────────────┐
│                    User / Browser                       │
└─────────────────────────┬───────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                 Streamlit Frontend                      │
│                                                         │
│  • PDF upload                                           │
│  • Chat interface                                       │
│  • Source display                                       │
│  • User feedback                                        │
└─────────────────────────┬───────────────────────────────┘
                          │ HTTP
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Backend                      │
│                                                         │
│  /status                                                │
│  /upload                                                │
│  /query                                                 │
│  /feedback                                              │
└───────────────┬─────────────────────────┬───────────────┘
                │                         │
                ▼                         ▼
       ┌─────────────────┐       ┌─────────────────┐
       │    ChromaDB     │       │     Ollama      │
       │                 │       │                 │
       │ Vector Storage  │       │   Llama 3.2     │
       │ + Retrieval     │       │ Local Inference │
       └─────────────────┘       └─────────────────┘
```

### Query Pipeline

When a user asks a question:

```text
User Question
      │
      ▼
Embedding Model
      │
      ▼
Query Embedding
      │
      ▼
ChromaDB Similarity Search
      │
      ▼
Top-K Relevant Chunks
      │
      ▼
Prompt Construction
      │
      ▼
Llama 3.2
      │
      ▼
Answer + Retrieved Sources
```

The LLM does not directly search the vector database. The retrieval layer first identifies relevant document chunks, which are then provided to the LLM as contextual evidence.

---

## Project Structure

```text
RAG_project/
├── backend/                    FastAPI service
│   ├── app/
│   │   ├── main.py             HTTP endpoints and error mapping
│   │   ├── rag.py              RAG pipeline: index, retrieve, generate
│   │   ├── ingestion.py        PDF text extraction and fixed-size chunking
│   │   ├── chunking.py         Sentence- and token-aware chunking strategies
│   │   ├── lexical.py          BM25 keyword search and rank fusion (RRF)
│   │   ├── reranker.py         Cross-encoder reranking (optional)
│   │   ├── vector_store.py     ChromaDB storage and hybrid search
│   │   ├── generation.py       Prompt and Ollama client
│   │   ├── feedback.py         JSONL feedback log
│   │   ├── schemas.py          Request / response models
│   │   └── config.py           Settings from environment variables
│   ├── tests/                  pytest suite (ingestion, API)
│   ├── Dockerfile
│   ├── requirements.txt
│   └── requirements-dev.txt    Test and lint tools
│
├── frontend/                   Streamlit service
│   ├── streamlit_app.py        Chat UI
│   ├── api_client.py           HTTP client for the backend
│   ├── Dockerfile
│   └── requirements.txt
│
├── .github/workflows/ci.yml    Lint and tests on every push
├── corpus/SOURCES.md           Licences and sources of the documents
├── scripts/download_corpus.py  Downloads and verifies the corpus
├── scripts/analyze_chunking.py Compares chunking strategies on the corpus
├── scripts/calibrate_threshold.py Picks the minimum-similarity threshold
├── scripts/evaluate_retrieval.py Hit rate / MRR of each chunking strategy
├── scripts/validate_eval_dataset.py  Checks every evidence quote against the PDFs
├── evaluation/
│   ├── metrics.py              Hit rate and MRR (no LLM involved)
│   ├── out_of_scope.json       25 unanswerable questions to calibrate the threshold
│   ├── dataset.py              Typed loader with structural validation
│   ├── eval_dataset.json       50 questions with ground truth and evidence pages
│   └── tests/                  Dataset tests
│
├── docker-compose.yml
├── pyproject.toml              Ruff and pytest settings
└── README.md
```

### Main Components

#### Backend (`backend/app/`)

* **`main.py`** exposes the REST API (`/status`, `/upload`, `/query`, `/feedback`) and translates domain errors into HTTP responses. Interactive docs are served at `/docs`.
* **`rag.py`** orchestrates the pipeline. `RAGService` indexes uploaded documents and answers questions by retrieving the top-k chunks and passing them to the LLM.
* **`ingestion.py`** extracts the text of each PDF page with PyMuPDF and splits it into overlapping chunks tagged with file name and page number. PDFs are processed in memory; nothing is written to disk.
* **`chunking.py`** holds the alternative chunking strategies (whole sentences or words, budgeted in characters or tokens). They are compared with `scripts/analyze_chunking.py`; the production pipeline still uses the fixed-size chunker until the evaluation set decides.
* **`vector_store.py`** wraps ChromaDB: it replaces the session collection, embeds chunks with SentenceTransformers and runs the hybrid (semantic + BM25) search.
* **`generation.py`** builds the grounded prompt and calls Llama 3.2 through Ollama.
* **`feedback.py`** appends user ratings to a JSONL log.

#### Frontend (`frontend/`)

* **`streamlit_app.py`** handles PDF upload, session status, the chat interface, source display and feedback buttons.
* **`api_client.py`** isolates all HTTP calls to the backend and turns failures into user-readable errors.

---

## RAG Ingestion Pipeline

When PDFs are uploaded, the system processes them as follows:

```text
PDF
 │
 ▼
PyMuPDF
 │
 ▼
Extracted Text
 │
 ▼
Text Cleaning
 │
 ▼
1000-character chunks
with 200-character overlap
 │
 ▼
SentenceTransformer
 │
 ▼
Embeddings
 │
 ▼
ChromaDB
```

Each chunk is stored together with metadata:

```python
{"source": "document.pdf", "page": 12}
```

This metadata is later used to identify the source of retrieved information.

---

## Retrieval and Generation

For each user query:

1. The question is converted into an embedding.
2. ChromaDB performs similarity search against the stored document embeddings.
3. The `TOP_K` most relevant chunks (3 by default) are retrieved.
4. The retrieved text is inserted into the LLM prompt.
5. Llama 3.2 generates a response based on the supplied context.
6. The document and page of each retrieved chunk are returned to the frontend as sources.

The system prompt explicitly instructs the model to avoid using information outside the retrieved context and to acknowledge when the available context does not contain the requested information.

This is intended to **reduce unsupported generation**, rather than guarantee the complete elimination of hallucinations.

---

## Installation

### Requirements

* Docker
* Docker Compose V2
* Ollama
* Llama 3.2

Install Ollama and download the model:

```bash
ollama pull llama3.2
```

Verify that the model is available:

```bash
ollama run llama3.2
```

---

## Running the Application

Clone the repository:

```bash
git clone <repository-url>
cd RAG_project
```

Build and start the containers:

```bash
docker compose up -d --build
```

The application exposes:

```text
Streamlit → http://localhost:8501
FastAPI   → http://localhost:8000  (interactive API docs at /docs)
```

The first start downloads the embedding model, so the frontend waits until the backend reports healthy. The vector store, the feedback log and the model cache live in the `backend_data` Docker volume.

### Configuration

The backend reads its settings from environment variables:

| Variable            | Default                  | Description                              |
| ------------------- | ------------------------ | ---------------------------------------- |
| `OLLAMA_HOST`       | `http://localhost:11434` | Ollama server URL                        |
| `LLM_MODEL`         | `llama3.2`               | Ollama model used to answer              |
| `EMBEDDING_MODEL`   | `all-MiniLM-L6-v2`       | SentenceTransformers embedding model     |
| `CHUNK_SIZE`        | `1000`                   | Chunk length in characters               |
| `CHUNK_OVERLAP`     | `200`                    | Overlap between consecutive chunks       |
| `TOP_K`             | `3`                      | Chunks retrieved per question            |
| `MIN_SIMILARITY`    | `0.5`                    | Below this top similarity the app declines to answer (0 disables) |
| `HYBRID_SEARCH`     | `true`                   | Fuse semantic and BM25 keyword rankings  |
| `RERANK`            | `false`                  | Reorder the best candidates with a cross-encoder (`RERANK_MODEL`, `RERANK_CANDIDATES`) |
| `CHROMA_PATH`       | `data/chroma`            | ChromaDB persistence directory           |
| `FEEDBACK_LOG_PATH` | `data/feedback.jsonl`    | Feedback log file                        |

The frontend reads `API_URL` (default `http://localhost:8000`).

### Local Development (without Docker)

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app --reload

# Frontend (in another terminal)
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### Tests and Code Quality

```bash
pip install -r backend/requirements-dev.txt   # from the repository root
pytest                                        # unit and API tests
ruff check . && ruff format --check .         # lint and formatting
```

The tests need neither Ollama nor ChromaDB nor the embedding model: the API tests replace the RAG service with a fake one through FastAPI's dependency overrides, and the PDFs they need are generated in memory. The same checks run on every push and pull request in GitHub Actions (`.github/workflows/ci.yml`).

### Evaluation Scripts

The experiments run from the repository root, on any machine with Ollama. The corpus is not stored in git; download it first.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build on a GPU machine
pip install -r backend/requirements-eval.txt -r backend/requirements-dev.txt
python scripts/download_corpus.py                                    # KiCad manuals, SHA-256 verified
export PYTHONPATH=backend:.

python scripts/evaluate_retrieval.py          # hit rate / MRR: dense, BM25, hybrid, reranked (~6 min on a laptop CPU)
python scripts/calibrate_threshold.py         # similarity threshold for unanswerable questions

ollama pull llama3.2 && ollama pull qwen2.5:7b
python scripts/evaluate_ragas.py generate --limit 5            # answer questions with the pipeline
python scripts/evaluate_ragas.py judge --judge-model qwen2.5:7b  # score them with RAGAS
```

RAGAS asks the judge model for structured JSON. A 3B model (`llama3.2`) produced a valid score for only 7 of 25 metric calls in a pilot and took almost 25 minutes for 5 questions, so use a 7B+ judge, ideally on a GPU.

---

## Document Corpus

The system is developed and evaluated on open-licence documentation: the KiCad 10.0 manuals (about 750 pages, GPL v3+ / CC BY 3.0+) and a short Spanish guide from INTEF (CC BY-SA 4.0). The PDFs are not stored in the repository; one command downloads them and verifies their SHA-256:

```bash
python scripts/download_corpus.py     # saves them in data/corpus/
```

Sources, licences and attributions are listed in [`corpus/SOURCES.md`](corpus/SOURCES.md).

---

## Usage

### 1. Upload Documents

Use the document uploader to select one or multiple PDF files.

### 2. Build the Knowledge Base

The backend:

```text
Extracts → Chunks → Embeds → Stores
```

the uploaded documents in ChromaDB.

### 3. Ask Questions

Once indexing is complete, use the conversational interface to query the uploaded documentation.

### 4. Inspect Sources

The application displays the documents associated with the retrieved information.

### 5. Provide Feedback

Use the feedback controls to indicate whether the generated answer was useful.

---

## Design Decisions

### Why use embeddings?

Traditional keyword search can fail when the wording of the question differs significantly from the wording used in the documentation.

Embeddings provide a semantic representation that allows the system to retrieve conceptually related text even when exact keywords do not match.

### Why use a vector database?

Embedding every document chunk once and storing the resulting vectors avoids repeatedly processing the complete document collection for every query.

At query time, only the user question needs to be embedded before performing similarity search.

### Why use a separate embedding model and LLM?

The two models solve different problems:

```text
Embedding Model
      ↓
Semantic representation
      ↓
Information retrieval


LLM
      ↓
Context + Question
      ↓
Natural-language generation
```

Separating these responsibilities makes the architecture modular and allows the retrieval and generation components to be optimized independently.

### Why local inference?

Using Ollama and Llama 3.2 allows the system to perform inference locally without requiring a hosted LLM API.

This is useful for experimenting with RAG systems in privacy-sensitive scenarios and provides greater control over the inference environment.

---

## Current Limitations

The current implementation is intentionally focused on a simple, understandable RAG architecture.

Known limitations include:

* Chunking is currently based on fixed character length rather than document structure or semantic boundaries.
* Retrieval uses a single fixed `top_k` for every question.
* The similarity threshold was calibrated on a small set (75 questions) and only on English technical manuals.
* No reranking stage is currently implemented.
* The evaluation dataset is still relatively small and should be expanded for more robust benchmarking.
* The current session model replaces the previous document collection rather than providing persistent multi-user workspaces.
* OCR is not implemented for scanned/image-only PDFs.
* Authentication and authorization are outside the current scope.
* Production-grade monitoring and distributed deployment are not currently implemented.

These limitations also provide clear directions for future experimentation and optimization.

---

## Future Improvements

Planned improvements include:

### Retrieval

* Experiment with different chunk sizes and overlap strategies.
* Implement structure-aware or semantic chunking.
* Compare dense retrieval with hybrid keyword + semantic retrieval.
* Add a reranking stage.
* Experiment with different embedding models.
* Tune the number of retrieved chunks.

### Evaluation

Expand the evaluation dataset and systematically compare configurations using:

* Faithfulness
* Answer Relevancy
* Context Precision
* Context Recall

A future benchmark could compare:

```text
Baseline RAG
     vs
Improved Chunking
     vs
Hybrid Retrieval
     vs
Retrieval + Reranking
```

### Engineering

* Add structured application logging.
* Add authentication and user-specific workspaces.
* Improve observability and latency monitoring.
* Add continuous deployment (CD) to AWS.

---

## Project Goals

This project was built to explore the engineering challenges involved in developing an end-to-end RAG system rather than simply integrating an LLM API.

The main objectives are:

* Understand the complete RAG architecture.
* Implement semantic retrieval from first principles.
* Work with embeddings and vector databases.
* Deploy a local LLM.
* Separate frontend and backend responsibilities.
* Containerize the application.
* Track document provenance.
* Establish a foundation for quantitative RAG evaluation and experimentation.

---

## License

This project is intended for educational and portfolio purposes.
