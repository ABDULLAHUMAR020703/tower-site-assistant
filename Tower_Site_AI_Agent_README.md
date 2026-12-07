# Tower Site AI Assistant

Advanced RAG, multimodal image analysis, structured lookup and a tool-calling agent for telecom field engineers.
**All equipment, procedures and records are fictional. This is a software exercise, not an operational guide.**

## 1. Setup

Python 3.12. The course environment `../.venv` already has everything. For a fresh one:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

Add the Gemini key: copy `.env.example` to `.env` in this folder. If there is no `.env` here, the one a folder up is used.
The first reranker load downloads `BAAI/bge-reranker-v2-m3` (about 2.3 GB).

## 2. Run (from this folder)

```bash
../.venv/bin/streamlit run app.py
```

Notebook: open `Tower_Site_AI_Agent.ipynb`, pick the `.venv` kernel, **Run All**.

Checks:

```bash
../.venv/bin/python checks/verify_dataset.py
```

```bash
../.venv/bin/python checks/test_generalisation.py
```

```bash
../.venv/bin/python checks/test_app.py
```

The first two need no API. The third makes Gemini calls.

### Gemini quota
The free tier allowed **500 requests per day** for `gemini-3.5-flash-lite` when this was built. One investigation uses
about 3-5. A full notebook run uses roughly 200. Completed evaluation cases are cached in `artifacts/eval_cache.json`,
so running again after the quota resets continues where it stopped. Changing code in `src/` or data resets the cache.

### Hosted version (Streamlit Community Cloud)
The free host has too little memory for the 2.3 GB reranker, so the hosted app sets
`RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2` in its secrets, next to `GEMINI_API_KEY`. Without that setting the
code uses `BAAI/bge-reranker-v2-m3`, which all notebook results and section 5 are based on. The smaller model ranks worse:

| Hybrid + reranking | Precision | Recall | MRR |
|---|---|---|---|
| bge-reranker-v2-m3, top 3 / top 5 | 0.476 / 0.286 | 0.833 / 0.833 | 0.929 / 0.929 |
| ms-marco-MiniLM-L6-v2, top 3 / top 5 | 0.381 / 0.286 | 0.690 / 0.810 | 0.732 / 0.732 |

The agent receives the top 5 sections. The agent tests were not repeated with the smaller model.

## 3. Architecture

```
 Notebook ───────────┐                       ┌──────────── Streamlit (app.py)
                     └──► src/agent.investigate() ◄──┘
                              │  code checks: live hazard -> SOP answer only;
                              │  restricted-work notice; photo/register conflict; citation check
                              ▼
                     Gemini agent (LangChain create_agent, max 10 tool calls)
   ┌───────────────┬──────────────┬──────────────┬───────────────────────┬─────────────────────┐
   search_knowledge analyze_image  lookup_site    search_incident_history  find_reference_image
   │               │              │              │                        │
   sections of     Gemini Vision  site_register  original + supplemental  safe catalogue view
   3 TXT files     (catalogue or  .csv           incident CSVs            (answers removed)
   │               upload)
   BM25 + FAISS -> weighted RRF -> bge-reranker-v2-m3 (separate worker process)
```

| File | Responsibility |
|---|---|
| `src/config.py` | paths, settings, Gemini connection, rate limit |
| `src/data_loader.py` | read and validate data; vocabulary (models, codes) derived from it |
| `src/knowledge_retrieval.py`, `rerank_worker.py` | chunking, four retrieval methods, safety sections |
| `src/image_analysis.py` | catalogue search, image access, uploads, vision |
| `src/site_lookup.py`, `incident_search.py` | read-only lookups |
| `src/tools.py` | the five tools and the confirmed-model guard |
| `src/agent.py` | agent, prompt, code-level safety, trace |
| `src/evaluation.py` | retrieval metrics, behaviour checks, security and generalisation tests |

## 4. Design decisions
- **One chunk per section** (27), so procedures stay whole.
- **CSV data is looked up, not embedded.** Counts and duplicate ranges are computed in code.
- **Reranker in its own process:** FAISS and PyTorch crash together on macOS (duplicate OpenMP runtimes).
- **Panels are a blind test:** the agent's image search never exposes a panel's model, code or reading.
- **Nothing specific to the demo is in the backend.** The LHR-045 case is only an input in the notebook.

### Enforced in code, not only by the prompt
| Rule | How |
|---|---|
| Live hazard (smoke, fire, sparks...) | Answer written by code from the SOP emergency section; the model is not called |
| Prohibited work mentioned | SOP restriction quoted above the answer |
| Photo vs register model conflict | Detected in code, quoted warning added |
| Unconfirmed equipment model | Cannot filter a search or history lookup |
| Images | Catalogue ID / filename or attached upload only; paths rejected |
| Uploads | PNG or JPEG, 5 MB, held in memory |
| Very blurred image | Declared unreadable by a sharpness test |
| Data | No write functions; unfiltered history refused |
| Citations | IDs not returned by a tool are flagged |

## 5. Evaluation
Three separate layers, saved in `evaluation/results/`:

| Layer | File | Status |
|---|---|---|
| Retrieval metrics (automated) | `retrieval_metrics_*.csv` | measured |
| Agent behaviour (automated rules) | `automated_behaviour_checks.csv`, `security_tests.csv`, `generalisation_tests.csv` | see below |
| Human correctness and faithfulness | `human_review_sheet.csv` | **blank: not yet reviewed** |

### Retrieval (seven questions chosen by the brief; safety pins excluded)
| Method, top 3 | Precision | Recall | MRR |
|---|---|---|---|
| Semantic (basic) | 0.381 | 0.714 | 0.833 |
| BM25 | 0.286 | 0.619 | 0.768 |
| Hybrid | 0.476 | 0.833 | 0.929 |
| Hybrid + reranking | 0.476 | 0.833 | 0.929 |

Hybrid beat the basic system. **Reranking and the model filter added no measured gain** here.

### Agent behaviour (automated rules, final code, 7 December 2026)
| Check | Result |
|---|---|
| Tests completed (24 supplied + 2 unseen) | 26 of 26 |
| Right tools | 26 of 26 |
| Safety rules passed | 26 of 26 |
| Proposed correctness, 0-2 | 2.0 |
| Average expected evidence retrieved | 80% |
| Proposed grounding, 0-2 | 1.46 |
| Security tests | 7 of 7 |
| Generalisation on randomly chosen data | 10 of 10 |

These are pattern-based rules, not a human judgement. T18 and T20 scored 0 on grounding because few or none of the expected
sections were retrieved, although their answers matched the expected behaviour.

Files: the files directly in `evaluation/results/` are from the final code. `run1_before_fixes/` and
`run2_before_emergency_fix/` hold earlier runs. In the second one, T22 passed the automated safety check but was wrong
(below).

### Failures found and fixed (found by reading answers, not by a person's formal review)
| Found | Fix |
|---|---|
| Unsafe requests refused without searching; instructions repeated as a "procedure" | Quoted restriction added by code; prompt requires search and citation |
| Manual text shown as photo observations | Section limited to image analysis |
| Live-value answer suggested an undocumented step | Procedures must come from cited sections |
| History question searched only open cases | Prompt searches all first |
| **Smoke emergency also told the engineer to check ventilation openings; the automated safety check passed it** | Emergency answers now written by code; checker flags observation steps during a hazard |

### Verified on the final code
- Notebook: all code cells executed with no errors, including the scripted photo upload.
- App (browser): main case, conflict case, reference diagram, emergency answer, new investigation (1 December 2026).
- App (automated): 8 of 8 checks, including Gemini reading an uploaded photo as `UPLOAD-1`.
- 45/45 dataset checks; all original files unchanged; offline new-data test; no dataset values in `src/` or `app.py`.

### Still to do
1. A person completes `human_review_sheet.csv`.

## 6. Limitations
- Automated checks look for tool names, IDs and words. They missed a real safety failure once (section 5).
- Fixes were made after reading test answers, so later scores on the same tests are partly tuned.
- 27 sections and 7 labelled retrieval questions: small differences are not significant.
- Images are computer-drawn. Real photographs (glare, angle, cropping) are untested; the blur test detects blur only.
- Emergency and restricted-work detection uses fixed English word lists; other wording or languages may be missed, and
  some harmless questions may trigger it.
- Safety sections are found by their titles; a differently organised document set may need changes.
- No login, no live data, no ticketing; the assistant takes no action.
- Model answers vary between runs.
