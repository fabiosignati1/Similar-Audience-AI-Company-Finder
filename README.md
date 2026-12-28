# Similar Audience – AI Company Finder
### Semantic search engine to find the right companies across Europe, and explain why they match

*Progetto di team del Master AIDA (Università degli Studi di Milano-Bicocca): motore di ricerca semantica su circa 3.000 grandi aziende europee, con embedding multi-aspetto, re-ranking tramite LLM e interfaccia Streamlit.*

> **Before you run it:** the full version works on 2,975 real companies and needs [data files that are kept private by the team](#data-full-version-and-demo). The repository contains the complete code and a demo with 600 fictional companies.

## The Idea

The project started from one question: can we model how similar two companies are? A good answer is useful in two directions:

- **Growing the network:** finding new customers, partners and suppliers that resemble the ones a company already works well with.
- **Watching the competition:** seeing which companies do the same thing, for the same customers, in other countries.

B2B teams usually look for new customers or partners by filtering on industry codes. Those codes say how a company is *classified*, not what it does or whom it serves. This project treats the problem as **semantic search** instead: each company is represented by five vectors, and the user decides how much each aspect counts.

We started from an Orbis dataset, enriched it with the information we considered necessary within our time and budget, built a vector database on top of it, and put a web interface in front so that anyone can query it.

<p align="center"><img src="app/assets/branding/soundsgood-avatar.png" width="180" alt="Similar Audience mascot"></p>

---

## Two Ways to Search

| Mode | Input | What happens |
|---|---|---|
| **Lookalike** | A list of companies you already know (domain or name) | Finds the closest companies to each one, with a score per aspect and a written reason |
| **Discover** | A need written in plain language, e.g. *"logistics partner for food products in Germany"* | An LLM turns the need into the profile of the company to look for, then semantic and keyword search retrieve candidates and the LLM re-ranks them by fit (0–100) |

Discover results can be sent to Lookalike in one click, to go from an idea to a wider market. Lookalike results can be exported to CSV or Excel.

---

## System Architecture

**Offline (run once)**

1. **Technology data:** the technologies used by each company are added to the dataset (found for 1,635 companies out of 2,975).
2. **Enrichment:** an LLM reads each company's description and fills in target audience, customer segments, industries served, business model and revenue model. The output follows a strict JSON schema with a closed taxonomy, so that companies stay comparable.
3. **Quality check (optional):** a model from a different family than the one used for enrichment can review the records and correct the wrong ones. The index used by the team was built without this step.
4. **Embedding:** five text fields per company become five separate vectors with the pre-trained `qwen3-embedding-8b` model (4,096 dimensions), called through OpenRouter, and are loaded into the vector database.

**Online (at every search)**

5. **Retrieval:** the request is embedded with the same model through OpenRouter, then one exact cosine search per aspect in Qdrant. In Discover smart search, a TF-IDF index adds up to 40 keyword candidates.
6. **Filters:** country, NACE sector and technologies are hard constraints. Country and sector are applied in Qdrant and checked again in Python.
7. **Ranking and explanation:** weighted fusion of the five scores, plus LLM re-ranking in Discover smart search.

---

## Ranking Engine

The five vectors are kept separate and combined only at ranking time (*late fusion*):

```
score(company) = Σ w_aspect × cosine_aspect(query, company) / Σ w_aspect
```

| Aspect | Default weight |
|---|---|
| **Activity:** what the company does | 1.0 |
| **Industries served** | 0.6 |
| **Type of customers** | 0.3 |
| **Business model** | 0.3 |
| **Technologies used** | 0.3 |

- **Instant re-ranking:** moving a slider recomputes a weighted sum. No embedding is recalculated.
- **Exact search, no HNSW:** with about 3,000 companies an approximate index costs more to build than it saves, so the HNSW graph is disabled (`m=0`).
- **Group de-duplication:** in Lookalike, national subsidiaries of the seed company (same brand, different domain) are dropped from the results.
- **Role of the LLM:** in Lookalike it only writes the reasons, and the order comes from the vectors. In Discover smart search it also decides the order, and the vector score breaks ties.

---

## Choosing the Embedding Model

Three multilingual encoders were compared on a sample of 803 companies, by checking how many of the 10 nearest companies share the same NACE division:

| Model | P@10 | Documents per second |
|---|---|---|
| **qwen3-embedding-8b** (API) | **0.313** | 13.8 |
| gte-multilingual-base (local, T4 GPU) | 0.291 | 174.7 |
| bge-m3 (local, T4 GPU) | 0.280 | 27.7 |

These are the results of the team's own run of `03_benchmark_and_index.ipynb`. The margin is small, and no significance test was run: qwen3 came first, but a free local model is close behind.

---

## From the Course to the Code

The project was a chance to apply what we studied in the Master to a real problem:

| Topic | Where it is used |
|---|---|
| **Pre-trained Transformer encoders** | Multilingual embeddings of the five company aspects |
| **Vector databases and RAG** | Offline indexing and online retrieval; the LLM writes its reasons only from the retrieved company profiles |
| **TF-IDF** | Keyword index that adds candidates in Discover smart search |
| **LLMs and prompt design** | Data enrichment with a strict schema, intent reading, re-ranking and explanations |
| **Static embeddings (word2vec)** | Considered and discarded: one vector per word cannot tell apart *security* in cybersecurity, banknote printing and finance |

No model was trained from scratch: the system combines pre-trained models.

---

## Known Limits

- NACE agreement is only a **proxy** for relevance, and the margin between models is small. A test set judged by domain experts is the next step.
- Technology data is missing for about 45% of the companies, which is why that aspect has a low default weight. A missing field is still embedded and scored like any other.
- The Discover fit score comes from a generative model, so it can change slightly between runs.
- The corpus covers companies with at least 1,000 employees in 19 European countries. SMEs are not included.

---

## Repository Structure

```
app/                                Streamlit application
  app.py                            search engine and interface
  make_demo_data.py                 builds the demo with fictional companies
  config.json                       embedding model and fields
  nace_divisions.json               NACE division labels for the filters
  avvia_app.sh, avvia_appWindows.bat   launchers
notebooks/
  01_company_enrichment.ipynb       LLM enrichment with structured outputs
  02_data_prep_and_index.ipynb      quality check, benchmark of local models, embeddings, index
  03_benchmark_and_index.ipynb      benchmark including the API model, app artifacts
tests/
  test_app.py                       opens the app on the demo and searches in both modes
```

The tests run automatically on Windows and Linux.

The script that collected the technologies is not included.

---

## Data: Full Version and Demo

The company data comes from **Orbis** (Bureau van Dijk), a licensed source, so the dataset and the files built from it are not included. Notebook outputs were cleared for the same reason.

### Full version (2,975 real companies)

This is the version the team built and presented. It needs the files below in `app/`. They are kept private by the team and are not distributed:

| File | Content | In the repository |
|---|---|---|
| `payload.parquet` | Profiles of the 2,975 companies | No, licensed data |
| `embeddings.npz` | Five qwen3 vectors per company (about 114 MB) | No, built from licensed data |
| `embeddings.sig` | Checksum of `embeddings.npz`, verified at startup | No |
| `config.json` | Embedding model and fields | Yes |
| `.env` | OpenRouter API key (Firecrawl and Findymail keys optional) | No, only `.env.example` |

The Qdrant index (`qdrant_db/`) is built automatically at the first launch. The first three files are produced by `notebooks/03_benchmark_and_index.ipynb`, starting from an Excel file with the company data.

### Demo (600 fictional companies)

When those files are missing, the launcher builds a demo with `make_demo_data.py`: 600 invented companies, from 50 types of business in 10 countries. It shows how the search, the weights and the filters work. It does **not** show the quality of the full version, because the profiles are generated from templates and the vectors come from a smaller model (`multilingual-e5-base`).

### Notebooks

The notebooks were written for Google Colab and need the input dataset, so they cannot be run from this repository alone. Their code was checked on fictional data with simulated model calls.

---

## Technologies Used

- **Programming language:** Python (Pandas, NumPy, scikit-learn, Sentence Transformers)
- **Vector database:** Qdrant
- **Interface:** Streamlit

**External providers**

| Provider | What it is used for | Needed to run the app |
|---|---|---|
| **OpenRouter** | Pre-trained models: `qwen3-embedding-8b` for company and query vectors, GPT-6 Luna for enrichment, intent reading, re-ranking and reasons | Not for the demo. Yes with the qwen3 index and for smart search |
| **Firecrawl** | Website text, to profile a company that is not in the database | Only for companies outside the database |
| **Findymail** | Technologies of a company that is not in the database | No |

API keys are read from a local `.env` file and are never part of the repository.

---

## How to Run

You need Python 3.10 or later. No API key is required for the demo.

**Windows** (Command Prompt)

```bat
git clone https://github.com/fabiosignati1/Similar-Audience-AI-Company-Finder.git
cd Similar-Audience-AI-Company-Finder\app
avvia_appWindows.bat
```

**macOS and Linux**

```bash
git clone https://github.com/fabiosignati1/Similar-Audience-AI-Company-Finder.git
cd Similar-Audience-AI-Company-Finder/app
bash avvia_app.sh
```

Then open `http://localhost:8501`. The first launch installs the dependencies and downloads the demo embedding model (about 1 GB), so it takes a few minutes.

**What works without a key:** Lookalike and Discover semantic search, filters, weights and export. The reasons come from a simple template.

**Smart search and LLM-written reasons** need an OpenRouter key: copy `.env.example` to `.env` and add it there.

**Companies outside the database** can be used in Lookalike only with a Firecrawl key and the two optional packages listed in `requirements.txt`. Without them, they are skipped.

---

## Team

Team project for the Master in Artificial Intelligence & Data Analytics for Business (AIDA), Università degli Studi di Milano-Bicocca.
