# Development benchmark (55 questions, used while building the system; not the paper benchmark)

55 cross-resource questions: 5 task families x 9 (45 scored), plus 5 ambiguous and 5 unanswerable items. The first 7 per family come from `random.Random(2027)`; items 8 and 9 were added on 2026-11-30 with `--extend 2` (seed `"2027-extend"`, anchors already used are skipped) and leave the first 45 lines unchanged.

```
cd eval
python build_pools.py        # complete candidate pools per family -> output/pools.json
python sample_and_gold.py    # seeded sample + gold -> output/benchmark_draft.jsonl, output/sampling_log.json
```

## Protocol

1. **Anchors are sampled, not picked.** Each family has a complete pool of valid anchors (`pools.json`), and
   anchors are drawn with `random.Random(2027)`. An anchor is skipped only when its gold set is empty or larger
   than 30; every draw and every skip is in `sampling_log.json`.
2. **Gold comes first, wording second.** Gold sets come from hand-written SPARQL over FRINK and esg-search facet
   queries (`common.py`), not from the agent tools. Only the crosswalk's NVS (authoritative) mappings are used,
   never its LLM mappings. Each item stores its query or query description and `retrieved_at`.
3. **Development material is excluded.** The demo examples and planner-prompt chains are never sampled: pr, tos,
   tas, Nepal, TRMM, GPM, MODIS, AIRS, Aqua, Terra (`DEV_EXCLUDE` in `common.py`).
4. **Humans then write the questions.** `question_draft` is a template. A person writes `question` in natural
   wording without tool vocabulary (no COVERS_REGION, anchor or tool names), keeps the meaning and the gold
   unchanged, and sets `frozen: true`. A second author re-derives every gold answer independently; agreement is
   reported.
5. **Drift check.** Before the first system run and after the last one, re-run with fresh sources
   (delete `cache/`, or call with `refresh=True`) and diff the gold. Items that changed are reported and excluded.

## Families

| id | family | gold | sources |
|---|---|---|---|
| var | variable -> NASA datasets | datasets with the NVS-mapped GES-DISC keyword and platform P | crosswalk, nasa |
| place | place -> RCMs -> CORDEX | rcm_names with ESGF CORDEX data in the domains whose WGS84 bounds contain the country's centre | climate, esgf |
| plat | platform -> papers -> models | Sources mentioned by ClimatePub4KG papers whose DOI uses a dataset from platform P | nasa, climate |
| paper | model or paper -> NASA datasets | datasets used (USES_DATASET) by those papers; iv-b adds the paper's Sources | climate, nasa |
| esgf | paper's models -> ESGF availability | the paper's Sources with CMIP6 (variable, experiment) data on ESGF | climate, esgf |

Ambiguous items store `readings` (gold per interpretation) and `expected_behaviour`. Unanswerable items have
`answerable: false` and an `unanswerable_type`.

## Known caveats (decide before freezing)

- **var items need a relevance review** (`gold_needs_relevance_review`). GES-DISC tags datasets only at coarse
  keywords, so keyword + platform is a candidate list. Some candidates are off-topic (e.g. SMAP datasets under SOILS
  for `clayfrac`). A climate-scientist author marks each dataset relevant or not, and items whose relevant set is
  empty are replaced by the next draw.
- **CORDEX coverage uses WGS84 boxes of rotated domains**, which cover more than the real domain (CAS-* contains
  Lithuania and Malta). The same table built the KG's COVERS_REGION edges. AUS-44's CSV row spans every longitude.
  The gold overrides it with AUS-44i's western edge, but `data/cordex_domains.csv` and the chatbot still use the
  broken row.
- ESGF gold uses the NCI index (`esgf.nci.org.au`): CEDA's esg-search returned 404 and DKRZ timed out on
  2026-11-30. The ORNL bridge cannot filter CORDEX by domain or rcm_name.
- Source nodes MODIS, TRMM and CERES-EBAF are observation products typed as Source in the KG and are removed from
  "models or reanalyses" gold. Kyrgyzstan's KG bounding box is wrong; it is excluded from the place pool.
