"""
Join the sampled slot fills (output/template_fills.json) with the hand-written wordings (template_wordings.json)
into the template question set, output/template_dataset.jsonl. One line per question.

Items whose first draw had empty or oversized gold are swapped for the reserve chosen by
`build_template_gold.py --select-replacements` (output/template_replacements.json); their question comes from the
"replacements" section of template_wordings.json, and the original fill and question are kept on the item.
Templates in SKIP_TEMPLATES are left out.

Checks, and fails on any of them:
  - every template has exactly as many wordings as fills
  - every slot value appears in its question (a variable by its id; an experiment by its id or usual spelling)
  - T01, T02 and T09 do not use the word "evaluate" (annotators found it ambiguous)
  - within a template, no two questions are near-duplicates once slot values are masked (difflib ratio < MAX_SIM)

Gold answers are not computed here.

Run: cd eval && python build_template_dataset.py
"""

import difflib
import itertools
import json
import re
import unicodedata

from common import EVAL_DIR

OUT = EVAL_DIR / "output"
SKIP_TEMPLATES = {"T02", "T09"}  # keyword-level gold is always > 30 datasets; left out for now (2026-12-03)
MAX_SIM = 0.8
NO_EVALUATE = {"T01", "T02", "T09"}
RESOURCES = {
    "T01": ["crosswalk", "nasa"], "T02": ["crosswalk", "nasa"], "T03": ["climate", "esgf"],
    "T04": ["nasa", "climate"], "T05": ["climate", "nasa"], "T06": ["climate", "nasa"], "T07": ["climate", "esgf"],
    "T08": ["esgf"], "T09": ["esgf", "crosswalk", "nasa"], "T10": ["nasa", "climate"], "T11": ["climate"],
    "T12": ["climate"], "T13": ["climate"], "T14": ["esgf"], "T15": ["climate", "nasa"], "T16": ["nasa", "climate"],
    "T17": ["nasa", "climate"], "T18": [],
}
EXP_ALIASES = {"rcp26": ["RCP2.6"], "rcp45": ["RCP4.5"], "rcp85": ["RCP8.5"]}
# The slots a question must name, per template (others in the fill are provenance, e.g. n_papers).
SLOTS = {
    "T01": ["variable_id", "platform"], "T02": ["variable_id"], "T03": ["place", "variable", "experiment"],
    "T04": ["platform"], "T05": ["model"], "T06": ["title"], "T07": ["title", "variable", "experiment"],
    "T08": ["model_family", "variable", "experiment"], "T09": ["variable_id", "experiment"],
    "T10": ["instrument"], "T11": ["model", "instrument"], "T12": ["place"], "T13": ["place"],
    "T14": ["model", "variable"], "T15": ["model"], "T16": ["platform", "experiment"], "T17": ["platform"],
    "T18": ["place", "year", "scenario"],
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace("‐", "-").replace("‑", "-").replace("’", "'")
    return re.sub(r"\s+", " ", s).casefold()


def variants(slot, value):
    vs = [str(value)]
    if slot == "experiment":
        vs += EXP_ALIASES.get(value, [])
    if slot == "place" and str(value).startswith("the "):
        vs.append(str(value)[4:].split()[0])  # "the Arctic Ocean" -> "Arctic"
    return vs


def main():
    fills = json.loads((OUT / "template_fills.json").read_text())
    words = json.loads((EVAL_DIR / "template_wordings.json").read_text())
    rpath = OUT / "template_replacements.json"
    repl = json.loads(rpath.read_text()) if rpath.exists() else {}
    errors, rows, sims = [], [], {}
    for t, spec in fills.items():
        if t in SKIP_TEMPLATES:
            continue
        qs = words.get(t, [])
        if len(qs) != len(spec["fills"]):
            errors.append(f"{t}: {len(qs)} wordings for {len(spec['fills'])} fills")
            continue
        masked = []
        for i, (fill, q) in enumerate(zip(spec["fills"], qs), 1):
            qid = f"{t}-{i:02d}"
            replaced = None
            if qid in repl:
                replaced = dict(reason=repl[qid]["reason"], original_fill=fill, original_question=q,
                                reserve_index=repl[qid]["reserve_index"])
                fill = repl[qid]["fill"]
                q = words.get("replacements", {}).get(qid)
                if not q:
                    errors.append(f"{qid}: replaced, but no wording in template_wordings.json 'replacements'")
                    continue
            nq, m = norm(q), norm(q)
            for slot in SLOTS[t]:
                vs = variants(slot, fill[slot])
                hit = [v for v in vs if norm(v) in nq]
                if not hit:
                    errors.append(f"{qid}: slot {slot}={fill[slot]!r} not in question: {q}")
                for v in hit:
                    m = m.replace(norm(v), "<slot>")
            if t in NO_EVALUATE and re.search(r"\bevaluat", nq):
                errors.append(f"{qid}: uses 'evaluate'")
            masked.append(m)
            rows.append(dict(id=qid, template_id=t, template=spec["template"], usefulness=spec["usefulness"],
                             question=q, slots={k: fill[k] for k in SLOTS[t]}, fill=fill,
                             answerable=t != "T18", sources=RESOURCES[t], gold=None, replaced=replaced))
        worst = max((difflib.SequenceMatcher(None, a, b).ratio(), i, j)
                    for (i, a), (j, b) in itertools.combinations(enumerate(masked, 1), 2))
        sims[t] = worst
        if worst[0] >= MAX_SIM:
            errors.append(f"{t}: questions {worst[1]} and {worst[2]} too alike (ratio {worst[0]:.2f})")
    if errors:
        raise SystemExit("\n".join(errors))
    with open(OUT / "template_dataset.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {OUT / 'template_dataset.jsonl'}: {len(rows)} questions")
    for t, (r, i, j) in sims.items():
        print(f"  {t}: {sum(1 for x in rows if x['template_id'] == t):2d} questions, most similar pair {i}/{j} ratio {r:.2f}")


if __name__ == "__main__":
    main()
