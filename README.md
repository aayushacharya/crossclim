# CrossClim

CrossClim answers questions that span three climate resources in one conversation:

- **ClimatePub4KG**, a knowledge graph of 10,910 climate papers and the models, experiments, variables, regional
  models (RCMs) and places they mention;
- the **NASA GES-DISC knowledge graph** of Earth observation datasets and the publications that use them;
- **ESGF**, the archive of climate model simulations (CMIP6, CORDEX), searched live.

A planner splits a question into sub-tasks for three source agents. The agents call fixed-shape tools that return
typed tables with canonical key columns. A merger joins those tables in code, and a writer answers citing each table
as `[T<id>]`. Both graphs are reached through the public Proto-OKN MCP server (FRINK federation), so no local
database is needed.

This repository holds the code, the benchmark, the gold queries, every system run and the scoring used in the
NAACL 2027 demo paper *CrossClim: Connecting Climate Models, Literature, and NASA Earth Observations through
Cross-Graph Retrieval*.

- Live demo: <https://nasaclimate.templeuni.com/>
- Screencast: <https://youtu.be/PCeo4UtpcDM>

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
cp .env.example .env          # then set GOOGLE_API_KEY (only needed to run the system or re-judge answers)
```

Every script resolves its paths from its own location. Run the evaluation scripts from `eval/` and the crosswalk
builder from `crosswalk/`.

## Reproduce the paper's numbers (free, no API key)

All runs behind the paper are stored in `eval/output/runs/table2/`, so the tables can be recomputed without calling
any model:

```bash
cd eval
python paper_numbers.py             # crosswalk, region and e2e sections
python paper_numbers.py e2e         # Table 2, bootstrap CIs, per-template F1 (Table 6), abstention
python paper_numbers.py crosswalk   # NVS agreement and the 165-mapping annotation (Section 4.1, Table 5)
python paper_numbers.py region      # region-aware CORDEX selection (Section 4.1); queries FRINK, needs network
```

To re-score one run from its raw transcript (also free: the extracted answer sets are cached in `<run>.extract.json`):

```bash
python score.py output/runs/table2/full_gemini-2-5-flash_r1.jsonl --items output/template_dataset.jsonl
python compare.py output/runs/table2/single_qwen3-8-27b_r1.scores.json output/runs/table2/full_qwen3-8-27b_r1.scores.json
```

## Run the systems again

Each Table 2 configuration is one variant in `eval/variants.py`: `full` (CrossClim), `single`, `only_climate`,
`only_nasa`, `only_esgf`, `generic_mcp`, `notools`, plus `nocrosswalk`, which was run but is not reported in the paper.

**Gemini 2.5 Flash** (paid API; about $0.02 per question for CrossClim, about $13 for all eight variants on 90 questions):

```bash
cd eval
bash run_table2_gemini.sh gemini-2.5-flash             # all variants
bash run_table2_gemini.sh gemini-2.5-flash full single # some variants
```

**Qwen3.8 27B** via a local Ollama server (no API cost; about 2 minutes per CrossClim question on one A100 80 GB):

```bash
ollama pull qwen3.8:27b
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_HOST=127.0.0.1:11535 ollama serve &
cd eval && bash run_table2.sh qwen3.8:27b
```

The local backend (`eval/local_backend.py`) mimics the google-genai client, so the same agents run unchanged. It needs
a 96k-token context (`OLLAMA_NUM_CTX`, default 98304), since the ontology alone is about 33k tokens. Run one question
at a time: parallel requests at this context crashed our Ollama server.

Both scripts write to `eval/output/runs/table2_rerun/` (set `OUT_DIR` to change it), rerun once any question that
ended in an error, and score each variant when it finishes. `run_system.py` resumes into an existing file, which is
why the scripts do not write into `table2/`. Scoring calls Gemini 2.5 Flash once per answer to extract the asserted
entity set, and `judge_abstention.py output/runs/table2_rerun` judges the five unanswerable answers with Gemini 2.5 Pro.

Answers will differ from ours: the models are sampled, and the graphs and ESGF change over time.

## The benchmark

`eval/output/template_dataset.jsonl` has the 90 questions (85 answerable, 5 unanswerable T18), one per line, with the
template, slot values, hand-written question, gold set, answer key and the query that produced the gold. Gold depends
only on the slot values and comes from hand-written SPARQL over FRINK and esg-search queries (`eval/common.py`,
`eval/build_template_gold.py`), never from the system's tools. Query results are cached in `eval/cache/`, so the
build runs offline. Delete the cache to re-query the live sources.

Build order (`cd eval`):

| step | script | output |
|---|---|---|
| 1 | `build_pools.py` | `output/pools.json`: every valid anchor per family |
| 2 | `build_template_fills.py` | `output/template_fills.json`: seeded slot values (needs a local ClimatePub4KG Neo4j; the output is included) |
| 3 | `build_template_gold.py --select-replacements` | `output/template_replacements.json`: swaps items whose gold is empty or over 30 |
| 4 | `build_template_dataset.py` | joins fills with the wordings in `template_wordings.json`, checks them |
| 5 | `build_template_gold.py` | fills gold into `output/template_dataset.jsonl` |
| 6 | `build_vocab.py` | `output/vocab.json`: name lists that precision is charged against |

Human annotation:

- `output/template_eval_annotated.xlsx`: template clarity and usefulness ratings (Table 6). Usefulness decides how many
  questions a template gets (10 for a rating of 5, otherwise 5).
- `output/crosswalk_eval_part{1,2,3}_annotated.xlsx`: one annotator per part labelled each sampled crosswalk mapping
  Exact, Broader (acceptable) or Wrong (`build_crosswalk_sheet.py` drew the sample).

## The CF to GCMD crosswalk

`crosswalk/output/` holds the released crosswalk from CF standard names (and CMIP variables without a valid one) to
GCMD Science Keywords and GES-DISC keywords: `cf_gcmd_crosswalk.json`, `.ttl` and `variable_gcmd_crosswalk.csv`.
Mappings come from NVS P07 to P64 where they exist and from Gemini 2.5 Pro over the full GCMD vocabulary otherwise.
To rebuild:

```bash
cd crosswalk && python build_cf_gcmd_crosswalk.py
```

The inputs are cached in `crosswalk/data/` and the LLM mappings in `crosswalk/data/llm_mappings.jsonl`, so a rebuild
only calls the model for missing items.

## Run the demo

```bash
uvicorn server:app --port 8010      # then open http://localhost:8010
```

`/api/chat` streams every plan, tool call, table and the final answer as NDJSON. The public-demo limits in
`limits.py` (rate limits, concurrency and a daily/monthly spend cap) are set in `.env`; see `.env.example`.

## Repository map

| path | contents |
|---|---|
| `agents.py` | planner, source agents, replanning, writer |
| `tools.py` | the 16 fixed-shape tools (SPARQL over FRINK, ESGF, crosswalk) |
| `merge.py` | deterministic key joins between tables |
| `esgf.py`, `okn_client.py` | esg-search and Proto-OKN MCP clients |
| `ontology_cache.py` | puts the ClimatePub4KG ontology in Gemini context caches |
| `server.py`, `limits.py`, `static/` | web demo |
| `data/` | `ontology.ttl` (fallback copy) and `cordex_domains.csv` (WGS84 bounds of CORDEX domains) |
| `crosswalk/` | crosswalk builder, inputs and outputs |
| `eval/` | benchmark build, system runs, scoring, `paper_numbers.py` |
| `eval/output/runs/table2/` | every run in Table 2: `<variant>_<model>_r1.jsonl` (question, answer, every event and table, usage, latency), `.scores.json` (per question), `.score.txt` (summary), `.extract.json` (asserted sets), `abstention_llm_judge.json` |
| `eval/output/runs/dev/` | the three repeated pilot runs on the development benchmark (Appendix A.5) |
| `eval/DEV_BENCHMARK.md` | the 55-question development benchmark (`benchmark_draft.jsonl`) used while building the system |

## License

Code: MIT (`LICENSE`). Data (benchmark, gold, runs, annotations and crosswalk): CC BY 4.0.
