<div align="center">
  <img src="assets/hero-banner.svg" alt="NASA Mission Archive RAG &amp; RAGAS Eval Engine" width="100%" />
  <br/><br/>
  <p>
    <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
    <a href="https://github.com/kenseiAmit/nasa-mission-rag-eval-engine/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/nasa-mission-rag-eval-engine/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/ChromaDB-8%2C046%20Cosine%20Vectors-0284C7?style=flat-square" alt="ChromaDB" />
    <img src="https://img.shields.io/badge/RAGAS%20v0.4.3-0.9861%20Precision%20%7C%200.9583%20Faithfulness-16A34A?style=flat-square" alt="RAGAS" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-475569?style=flat-square" alt="License" /></a>
  </p>
  <img src="assets/live-demo.svg" alt="Live Execution Trace" width="96%" />
</div>

---

End-to-end **Retrieval-Augmented Generation (RAG)** and **Real-Time Asynchronous LLM Evaluation** engine built over `6.23 MB` of primary-source NASA technical evaluation reports, flight plans, and air-to-ground transcripts from **Apollo 11**, **Apollo 13**, and **Challenger (`STS-51L`)**—achieving **`0.9861` mean Context Precision**, **`0.9583` mean Faithfulness**, and **`0.8923` mean Response Relevancy** across a 6-category golden RAGAS `v0.4.3` benchmark.

![NASA Mission Archive RAG Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

---

## 1. Architectural Highlights

![RAGAS Benchmark Results](docs/images/ragas_benchmark_scores.png)

- **Boundary-Aligned Idempotent Ingestion (`embedding_pipeline.py`)**: Splits 12 NASA archive files into **8,046 chunks** (`1,000` chars, `200` overlap) aligned on newline/sentence boundaries (`\n`, `. `, `? `, `! `), generates deterministic SHA-1 IDs (`{mission}_{source}_{sha1}_chunk_{idx:04d}`), and supports `skip` (`3.17s` zero-cost re-runs), `update` (with automatic stale-chunk pruning), and `replace` modes.
- **Query-Inferred Mission Metadata Routing & Deduplication (`rag_client.py`)**: Infers unambiguous single-mission ChromaDB `where` filters directly from user phrasing (`Apollo 11` / `AS-506`, `Apollo 13`, `Challenger` / `STS-51L`) while leaving cross-mission comparative queries unfiltered; over-fetches `2 × top_k` candidates, sorts by cosine distance, and deduplicates overlapping passages.
- **Epistemic Grounding & Prompt-Injection Isolation (`llm_client.py`)**: Enforces inline `[Source N: filename.txt]` citations over a bounded 10-turn sliding window (`temperature=0.2`), explicitly distinguishing verified transcript evidence from unconfirmed speculation while isolating untrusted archive text from system instructions.
- **Concurrent Async RAGAS `v0.4.3` Quality Harness (`ragas_evaluator.py`)**: Evaluates `AnswerRelevancy`, `Faithfulness`, `ContextPrecisionWithoutReference`, and `ContextRecall` concurrently via `asyncio.gather` + `AsyncOpenAI`, with automatic `IncompleteOutput` token-budget escalation (`8,192 → 16,384`) and thread-safe execution inside Streamlit's active event loop.

```mermaid
flowchart LR
    subgraph Corpus["NASA Primary Archives (6.23 MB · 12 Files)"]
        A11["Apollo 11 (6 files · 4,312 chunks)"]
        A13["Apollo 13 (3 files · 3,182 chunks)"]
        CHL["Challenger STS-51L (3 files · 552 chunks)"]
    end

    subgraph Ingestion["Idempotent Embedding Pipeline"]
        CHK["Sentence/Line Chunker\n(1,000 chars · 200 overlap)"]
        EMB["OpenAI Embeddings\n(text-embedding-3-small · 1536d)"]
        CDB[("ChromaDB Persistent Store\n8,046 Vectors · Cosine HNSW")]
    end

    subgraph Runtime["Grounded RAG Runtime"]
        Q["Mission Query"] --> ROUTE["Query Embedding +\nMission Metadata Router"]
        ROUTE <--> CDB
        ROUTE --> CTX["2k Over-Fetch + Distance Sort\n+ Source-Attributed Context"]
        CTX --> LLM["OpenAI Chat Completion\n(Epistemic Prompt · 10-Turn Window)"]
        LLM --> UI["Streamlit Workbench +\nExpandable Citations"]
    end

    subgraph Eval["Real-Time & Batch Quality Gate"]
        UI --> RAGAS["Concurrent Async RAGAS v0.4.3\nPrecision 0.9861 · Faithfulness 0.9583"]
    end

    Corpus --> CHK --> EMB --> CDB
```

---

## 2. Corpus Distribution & Verified RAGAS Telemetry

![Corpus Chunk Distribution](docs/images/corpus_chunk_distribution.png)

| Mission | Archive Files | Indexed Chunks | Store Share | Primary NASA Sources |
| :--- | :---: | :---: | :---: | :--- |
| **Apollo 11** | 6 | 4,312 | 53.6% | Saturn V `AS-506` Flight Evaluation (`19900066485`), NTRS Mission Report (`19710015566`), Flight Plan, PAO/TEC/CM Transcripts |
| **Apollo 13** | 3 | 3,182 | 39.5% | Air-to-Ground Technical (`TEC`), Public Affairs (`PAO`), Onboard Command Module (`CM`) Transcripts |
| **Challenger (`STS-51L`)** | 3 | 552 | 6.9% | Mission Audio Transcripts (`107-AAG`, `108-AAG`, `109-AAG`) |
| **Total** | **12** | **8,046** | **100%** | **0 ingestion errors · Deterministic SHA-1 chunk lineage ([`collection_statistics.json`](docs/metrics/collection_statistics.json))** |

### 6-Category Golden Evaluation Benchmark ([`docs/metrics/evaluation_results.json`](docs/metrics/evaluation_results.json))

| Category | Benchmark Question | Response Relevancy | Faithfulness | Context Precision | Context Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Timeline** | *When and where did Apollo 11 launch?* | `0.9731` | `1.0000` | `0.9167` | `1.0000` |
| **Mission Overview** | *What was Apollo 11's primary mission objective?* | `0.9592` | `1.0000` | `1.0000` | `1.0000` |
| **Crew** | *What did Armstrong report as he stepped onto the lunar surface?* | `0.8516` | `1.0000` | `1.0000` | `0.5000` |
| **Technical** | *In the Saturn V AS-506 flight evaluation report for Apollo 11, what launch azimuth and flight azimuth angles were used?* | `0.8380` | `1.0000` | `1.0000` | `1.0000` |
| **Emergency** | *What did Apollo 13's crew report after the bang?* | `0.8831` | `0.7500` | `1.0000` | `0.0000` |
| **Disaster Analysis** | *What do the Challenger transcripts establish about cold conditions and a possible booster-joint cause?* | `0.8491` | `1.0000` | `1.0000` | `0.6667` |
| **Mean Aggregate** | **6-Category Benchmark (`top_k = 4`)** | **`0.8923`** | **`0.9583`** | **`0.9861`** | **`0.6944`** |

---

## 3. Interactive Streamlit Workbench & Live Telemetry

| Apollo 11 Grounded Citations (`Faithfulness 1.000`) | Apollo 13 Multi-Turn Mission Filter (`MAIN BUS B`) | Challenger `STS-51L` Epistemic Humility (`Precision 1.000`) |
| :---: | :---: | :---: |
| ![Apollo 11](docs/images/01_apollo11_rag_chat_and_sources.png) | ![Apollo 13](docs/images/02_apollo13_multiturn_mission_filter.png) | ![Challenger](docs/images/03_challenger_grounded_analysis.png) |

---

## 4. Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # set OPENAI_API_KEY

# 1. Run offline deterministic unit & ChromaDB idempotency test suite
pytest tests/ -v

# 2. Index the 12 NASA mission archives into ChromaDB (8,046 chunks)
python embedding_pipeline.py --data-path ./data_text --chroma-dir ./chroma_db_openai --collection-name nasa_space_missions_text

# 3. Run batch RAGAS v0.4.3 golden evaluation
python ragas_evaluator.py --dataset evaluation_dataset.txt --chroma-dir ./chroma_db_openai --top-k 4 --output evaluation_results.json

# 4. Launch interactive Streamlit chat & live RAGAS workbench
streamlit run chat.py
```

## License

MIT License — see [LICENSE](LICENSE).
