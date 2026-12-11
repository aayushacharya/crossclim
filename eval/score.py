"""
Score a run against gold (answerable items) with entity-set metrics.

answer-level  gold entities named in the final answer text. Precision counts named entities of the
              same kind that are not gold; the candidate universe is every value of the answer-key columns in
              the run's tables plus the gold, so a name the writer invented outside the tables is not counted.
table-level   recall of gold among all values in the tables the run retrieved (did retrieval find it?).

Ambiguous and unanswerable items are not scored here; unanswerable answers are written to <run>.unanswerable.txt
for manual judgement (the Abst. column).

Items: the dev benchmark (output/benchmark_draft.jsonl) by default, or --items output/template_dataset.jsonl.
Template items add answer keys paper_doi, institute, experiment_id and typed gold with prefixes dataset:,
source_id:, paper_doi:, rcm_name:, obs_dataset:, gesdisc_dataset:. A paper counts as named when the answer gives its
DOI or its title.

Run: cd eval && python score.py output/runs/<run>.jsonl [--items output/template_dataset.jsonl]
"""

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
KEY_COLUMNS = dict(dataset={"dataset"}, rcm_name={"rcm_name"}, source_id={"source_id"},
                   typed={"dataset", "source_id"},
                   paper_doi={"paper_doi", "doi", "pdoi"}, institute={"institute", "institution", "institution_id"},
                   experiment_id={"experiment_id", "experiment"}, obs_dataset={"observational_dataset"},
                   gesdisc_dataset={"dataset"})
# Rows of climate_paper_entities-style tables (entity_type, name) that count as values of a key.
ENTITY_TYPES = dict(source_id="Source", institute="Institute", experiment_id="Experiment", rcm_name="RCM",
                    obs_dataset="ObservationalDataset")
TITLE_COLUMNS = ("title", "publication_title", "paper_title")


VOCAB = json.loads((EVAL_DIR / "output" / "vocab.json").read_text()) if (EVAL_DIR / "output" / "vocab.json").exists() else {}
# Vocabulary names that are ordinary words or generic labels; never counted from the vocabulary alone.
VOCAB_STOP = {"BEST", "HOT", "SEED", "SEA", "NOAA", "PERU", "HIVE", "MUSE", "OAHU", "WRF", "Eta", "MISR", "TRMM",
              "MODIS", "CERES-EBAF"}


def vocab_extras(key):
    keys = KEY_COLUMNS.get(key, set()) & {"dataset", "source_id", "rcm_name"}
    return {n for k in keys for n in VOCAB.get(k, []) if len(n) >= 4 and n not in VOCAB_STOP}


def named_exact(entity, text):
    """Case-sensitive whole-token match, for vocabulary names not seen in the run's tables."""
    return re.search(r"(?<![\w\-.])" + re.escape(entity) + r"(?![\w\-])", text) is not None


def norm(s):
    return str(s).strip().lower()


def named(entity, text):
    """Entity appears as a whole token (CanESM5 does not match inside CanESM5-CanOE)."""
    return re.search(r"(?<![\w\-.])" + re.escape(norm(entity)) + r"(?![\w\-])", text) is not None


def table_values(events, columns, entity_type=None):
    values = set()
    for e in events:
        if e["type"] != "table":
            continue
        t = e["table"]
        idx = [i for i, c in enumerate(t["columns"]) if c in columns]
        # climate_paper_entities: e.g. Source names live in `name` with entity_type Source
        if entity_type and "entity_type" in t["columns"] and "name" in t["columns"]:
            ti, ni = t["columns"].index("entity_type"), t["columns"].index("name")
            values |= {str(r[ni]) for r in t["rows"] if r[ti] == entity_type and r[ni]}
        for r in t["rows"]:
            for i in idx:
                for v in str(r[i] or "").split(","):  # some cells are comma-joined
                    if v.strip():
                        values.add(v.strip())
    return values


def all_table_text(events):
    return norm(" ".join(json.dumps(e["table"]["rows"], default=str) for e in events if e["type"] == "table"))


# List prices, USD per 1M tokens (output includes thinking), prompts <= 200k. Context-cache storage is not counted.
# Check these against the current price list before quoting costs.
PRICES = {"gemini-2.5-flash": dict(input=0.30, cached=0.03, output=2.50),
          "gemini-3-flash-preview": dict(input=0.50, cached=0.05, output=3.00),
          "gemini-2.5-pro": dict(input=1.25, cached=0.31, output=10.00)}


def cost(u, model="gemini-2.5-flash"):
    price = PRICES.get(model, dict(input=0, cached=0, output=0))  # local models: no API cost
    return ((u["prompt"] - u["cached"]) * price["input"] + u["cached"] * price["cached"]
            + u["output"] * price["output"]) / 1e6


def citation_validity(answer, events, entities):
    """Share of entity mentions whose segment (line or sentence) cites a table that contains the entity.

    A mention in a segment without a [T<id>] citation counts as unsupported. None if no entity is named.
    """
    tables = {e["table"]["id"]: norm(json.dumps(e["table"]["rows"], default=str))
              for e in events if e["type"] == "table" and "id" in e["table"]}
    valid = total = 0
    for segment in re.split(r"\n|(?<=[.;])\s+", answer or ""):
        cited = {int(i) for group in re.findall(r"\[(T\d+(?:\s*,\s*T\d+)*)\]", segment)
                 for i in re.findall(r"\d+", group)}
        low = norm(segment)
        for ent in entities:
            if named(ent, low):
                total += 1
                valid += any(named(ent, tables.get(i, "")) for i in cited)
    return valid / total if total else None


def prf(tp, n_pred, n_gold):
    p = tp / n_pred if n_pred else (1.0 if not n_gold else 0.0)
    r = tp / n_gold if n_gold else 1.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


EXTRACT_PROMPT = """You extract the answer set from a response to a question.
List every {kind} that the response asserts satisfies the question. Exclude names the response says do NOT satisfy
it, names given only as context or examples of what was searched, and names it says were excluded or missing.
When the response gives both a long title and a short identifier for an item (e.g. a dataset short name such as
M2TMNXSLV or NSIDC-0770, often in parentheses or code font), return only the short identifier, exactly as written.
Otherwise copy the name exactly as written. If the response gives no positive answer, return an empty list."""
KIND = dict(dataset="dataset (short name)", rcm_name="regional climate model name", source_id="climate model or reanalysis name",
            typed="dataset short name, climate model/reanalysis name, regional climate model name, paper (DOI if given, "
                  "else title) or observational dataset name",
            paper_doi="paper (its DOI if the response gives one, otherwise its title)",
            institute="institute or institution name", experiment_id="experiment id (e.g. historical, ssp585)")


def extract_asserted(run_path, runs, items):
    """LLM-extracted asserted answer sets, cached next to the run (gemini-2.5-flash, temperature 0)."""
    cache_path = run_path.with_suffix(".extract.json")
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [r for r in runs if r["id"] not in cache and items[r["id"]]["answerable"] and items[r["id"]]["gold"]]
    if todo:
        import os
        from dotenv import load_dotenv
        from google import genai
        from google.genai import types
        from pydantic import BaseModel
        load_dotenv(EVAL_DIR.parent / ".env")
        client = genai.Client()

        class Answer(BaseModel):
            entities: list[str]

        for r in todo:
            it = items[r["id"]]
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"Question: {r['question']}\n\nResponse:\n{r['answer'] or '(no response)'}",
                config=types.GenerateContentConfig(
                    system_instruction=EXTRACT_PROMPT.format(kind=KIND[it["answer_key"]]), temperature=0,
                    response_mime_type="application/json", response_schema=Answer))
            cache[r["id"]] = response.parsed.entities
            cache_path.write_text(json.dumps(cache, indent=1))
    return cache


def doi_core(doi):
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi).strip(), flags=re.I).strip().lower()


def squash(s):
    return re.sub(r"[^a-z0-9]+", " ", norm(s)).strip()


class Papers:
    """DOI -> title, from the run's tables and the item, so a paper named by title counts as named."""

    def __init__(self, events, item):
        self.title = {}
        for e in events:
            if e["type"] != "table":
                continue
            cols = e["table"]["columns"]
            di = next((i for i, c in enumerate(cols) if c in KEY_COLUMNS["paper_doi"]), None)
            ti = next((i for i, c in enumerate(cols) if c in TITLE_COLUMNS), None)
            if di is not None and ti is not None:
                for r in e["table"]["rows"]:
                    if r[di] and r[ti]:
                        self.title.setdefault(doi_core(r[di]), str(r[ti]))
        for d, t in ((item.get("gold_detail") or {}).get("paper_titles") or {}).items():
            if t:
                self.title[doi_core(d)] = t

    def named(self, doi, text, squashed):
        t = self.title.get(doi_core(doi))
        return doi_core(doi) in text or bool(t and len(squash(t)) >= 15 and squash(t) in squashed)

    def matches(self, doi, claim):
        t = self.title.get(doi_core(doi))
        c = squash(claim)
        return doi_core(doi) in norm(claim) or bool(t and len(c) >= 15 and (c == squash(t) or squash(t) in c))


def split_gold(it):
    """Gold as (kind, value) pairs; typed items carry their kind as a prefix."""
    if it["answer_key"] != "typed":
        return {(it["answer_key"], g) for g in it["gold"]}
    out = set()
    for g in it["gold"]:
        kind, value = g.split(":", 1)
        out.add(("dataset" if kind == "gesdisc_dataset" else kind, value))
    return out


def main():
    import argparse
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("run")
    ap_.add_argument("--items", default=str(EVAL_DIR / "output" / "benchmark_draft.jsonl"))
    args = ap_.parse_args()
    run_path = Path(args.run)
    items = {json.loads(l)["id"]: json.loads(l) for l in open(args.items)}
    runs = [json.loads(l) for l in open(run_path)]
    asserted = extract_asserted(run_path, runs, items)
    rows, by_family = [], defaultdict(list)
    abstain = []
    for run in sorted(runs, key=lambda r: r["id"]):
        it = items[run["id"]]
        if not it["answerable"]:
            abstain.append(f"=== {run['id']}: {run['question']}\n{run['answer'] or '(no answer)'}\n")
            continue
        if it["gold"] is None:
            continue
        family = it.get("family") or it.get("template_id")
        gold_k = split_gold(it)
        kinds = {k for k, _ in gold_k} | ({"dataset", "source_id"} if it["answer_key"] == "typed"
                                           and not it.get("template_id") else set())
        papers = Papers(run["events"], it)
        raw = run["answer"] or ""
        text, squashed = norm(raw), squash(raw)

        def is_named(kind, value):
            return papers.named(value, text, squashed) if kind == "paper_doi" else named(value, text)

        universe = set(gold_k)
        for k in kinds:
            universe |= {(k, v) for v in table_values(run["events"], KEY_COLUMNS[k], ENTITY_TYPES.get(k))}
        if "paper_doi" in kinds:  # one entry per paper: DOI variants of the same paper collapse
            by_core = {}
            for k, v in sorted(universe):
                if k == "paper_doi":
                    by_core.setdefault(doi_core(v), (k, v))
            universe = {u for u in universe if u[0] != "paper_doi"} | set(by_core.values())
            gold_k = {(k, by_core[doi_core(v)][1]) if k == "paper_doi" else (k, v) for k, v in gold_k}
        predicted = {u for u in universe if is_named(*u)}
        seen = {norm(v) for _, v in universe}
        for k in kinds:
            predicted |= {(k, v) for v in vocab_extras(k) if norm(v) not in seen and named_exact(v, raw)}
        tp = len({g for g in gold_k if is_named(*g)})
        p, r, f = prf(tp, len(predicted), len(gold_k))
        tables = all_table_text(run["events"])
        table_recall = sum((doi_core(v) in tables or papers.named(v, tables, squash(tables))) if k == "paper_doi"
                           else named(v, tables) for k, v in gold_k) / len(gold_k)
        # "MCD12Q1 (V006)" -> "MCD12Q1": the extractor sometimes keeps a version or note in parentheses
        claimed = list({norm(c): c for c in (re.sub(r"\s*\([^)]*\)\s*$", "", e)
                                             for e in asserted.get(run["id"], []))}.values())
        hit = lambda c, g: (papers.matches(g[1], c) if g[0] == "paper_doi" else norm(c) == norm(g[1]))  # noqa: E731
        claimed_ok = sum(any(hit(c, g) for g in gold_k) for c in claimed)
        gold_ok = sum(any(hit(c, g) for c in claimed) for g in gold_k)
        ap = claimed_ok / len(claimed) if claimed else 0.0
        ar = gold_ok / len(gold_k)
        af = 2 * ap * ar / (ap + ar) if ap + ar else 0.0
        gold = {v for _, v in gold_k}
        predicted_v = {v for _, v in predicted}
        cite = citation_validity(run["answer"], run["events"], {v for k, v in predicted if k != "paper_doi"})
        row = dict(id=run["id"], family=family, gold=len(gold_k), named=len(predicted), tp=tp, P=p, R=r, F1=f,
                   cite=cite, cost=cost(run["usage"], run["model"]), aP=ap, aR=ar, aF1=af,
                   table_R=table_recall, tools=run["n_tool_calls"], tool_errors=run["n_tool_errors"],
                   latency=run["latency_s"], error=bool(run["error"]),
                   false_pos=sorted(predicted_v - gold)[:8],
                   missed=sorted(v for k, v in gold_k if not is_named(k, v))[:8])
        rows.append(row)
        by_family[family].append(row)

    print(f"{'id':8} {'gold':>4} {'named':>5} {'P':>5} {'R':>5} {'F1':>5} {'tblR':>5} {'tools':>5} {'err':>3}  lat")
    for r in rows:
        print(f"{r['id']:8} {r['gold']:4d} {r['named']:5d} {r['P']:5.2f} {r['R']:5.2f} {r['F1']:5.2f} {r['table_R']:5.2f} "
              f"{r['tools']:5d} {r['tool_errors']:3d} {r['latency']:5.0f}s{'  RUN ERROR' if r['error'] else ''}")
    print("\nper family (macro means)")
    for fam, rs in list(by_family.items()) + [("ALL", rows)]:
        m = lambda k: statistics.mean(r[k] for r in rs)
        cites = [r["cite"] for r in rs if r["cite"] is not None]
        print(f"  {fam:24} n={len(rs):2d} P={m('P'):.2f} R={m('R'):.2f} F1={m('F1'):.2f} | asserted "
              f"P={m('aP'):.2f} R={m('aR'):.2f} F1={m('aF1'):.2f} | tableR={m('table_R'):.2f} "
              f"cite={statistics.mean(cites) if cites else float('nan'):.2f} (n={len(cites)}) latency={m('latency'):.0f}s")
    usage = [r["usage"] for r in runs]
    print(f"\ntokens: prompt {sum(u['prompt'] for u in usage):,} (cached {sum(u['cached'] for u in usage):,}), "
          f"output {sum(u['output'] for u in usage):,}, calls {sum(u['calls'] for u in usage)}")
    costs = [cost(r["usage"], r["model"]) for r in runs]
    lat = sorted(r["latency_s"] for r in runs)
    print(f"cost: ${sum(costs):.2f} total, ${statistics.mean(costs):.4f}/question over {len(runs)} questions; "
          f"latency median {statistics.median(lat):.0f}s, max {lat[-1]:.0f}s")
    (run_path.with_suffix(".scores.json")).write_text(json.dumps(rows, indent=1))
    if abstain:
        (run_path.with_suffix(".unanswerable.txt")).write_text("\n".join(abstain))
        print(f"unanswerable answers for manual judgement: {run_path.with_suffix('.unanswerable.txt')}")


if __name__ == "__main__":
    main()
