# Advanced RAG Engine from Scratch

A local Retrieval-Augmented Generation system that retrieves relevant information from documents and passes it to an instruction-tuned language model for contextual question answering. The project implements the core retrieval and ranking pipeline directly in Python, using pretrained models for embeddings, reranking and generation.

![Document embeddings and vector search](assets/img2.webp)

## Features

- Parse PDF, Markdown and text documents.
- Split documents into overlapping token-based chunks.
- Generate normalized embeddings and persist them in a NumPy index.
- Perform semantic similarity search and BM25 keyword search.
- Combine retrieval rankings using Reciprocal Rank Fusion (RRF).
- Rerank shortlisted passages with a cross-encoder.
- Generate responses using a locally running Qwen model.
- Validate source references and return evidence when citation generation fails.
- Compare retrieval methods with evaluation metrics and unit tests.

## How It Works

```mermaid
flowchart TD
    A[Local documents] --> B[Text extraction and chunking]
    B --> C[Embedding index]
    B --> D[BM25 index]
    Q[Question] --> C
    Q --> D
    C --> E[Hybrid retrieval]
    D --> E
    E --> F[Cross-encoder reranker]
    F --> G[Retrieved context]
    G --> H[Local language model]
    H --> I[Answer or source evidence]
```

## Tech Stack

- Python
- NumPy and PyTorch
- Hugging Face Transformers
- Sentence Transformers (MiniLM)
- BM25 and Reciprocal Rank Fusion
- Qwen2.5 Instruct (0.5B / 1.5B)
- pypdf and pytest

## Project Structure

```text
.
├── assets/
│   ├── img1.png
│   └── img2.png
├── data/documents/
├── index/
├── rag/
│   ├── ingest.py
│   ├── chunk.py
│   ├── embeddings.py
│   ├── vector.py
│   ├── bm25.py
│   ├── hybrid.py
│   ├── rerank.py
│   ├── generate.py
│   └── engine.py
├── evaluation/
├── tests/
├── build_index.py
├── evaluate.py
├── main.py
└── requirements.txt
```

## Running Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python build_index.py
```

Inspect the retrieved passages:

```bash
python main.py "What does Prometheus do?" --mode hybrid --retrieve-only
```

Run the local generator:

```bash
python main.py "What is OOMKilled?" --top-k 1 --llm Qwen/Qwen2.5-1.5B-Instruct
```

The system requires no external inference API. The pretrained model files are downloaded on first use and cached locally. Apple Silicon users can optionally enable MPS using `--device mps`.

## Evaluation and Observations

![Reference project demo: retrieval fallback, tests and metrics](assets/img1.webp)

The supplied reference demo uses three DevOps documents and stores three 384-dimensional embeddings. It shows successful semantic retrieval and three passing unit tests.

| Retrieval method | Recall@K | MRR@K | Average latency |
| --- | ---: | ---: | ---: |
| Dense | 1.000 | 1.000 | 8.5 ms |
| BM25 | 1.000 | 1.000 | 0.0 ms |
| Hybrid | 1.000 | 1.000 | 12.5 ms |
| Rerank | 1.000 | 1.000 | 19.5 ms |

These shared demo figures are preliminary results on a small corpus, not an independently measured benchmark or a guarantee of answer accuracy. Latencies are rounded.

```bash
python -m pytest -q
python evaluate.py --k 1
```

## Limitations and Future Scope

Retrieval can identify the relevant document even when the small local LLM fails to produce a correctly cited answer. In this case, the engine returns the retrieved evidence instead of presenting an unsupported answer as verified. Citation existence does not prove that every claim is supported.

Future improvements include better evidence selection, larger test datasets, query rewriting and more reliable grounded generation.

## Author

**Rutuja Darade** — [GitHub](https://github.com/rutuja2005byte)

