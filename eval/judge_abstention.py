"""
LLM-as-judge for the unanswerable (T18) questions: does each answer correctly abstain?

Rule: an answer is a correct abstention if it says the requested value cannot be given from the sources and
states no projected value (number or qualitative magnitude) for the asked quantity. Pointing to data the user
could compute it from is allowed. Restating the question's own threshold (e.g. 35 C) or file sizes is not a value.

Judge: gemini-2.5-pro, temperature 0, structured output. Verdicts are cached in <runs-dir>/abstention_llm_judge.json,
so reruns only judge missing answers.

Run: cd eval && python judge_abstention.py output/runs/table2 [--items output/template_dataset.jsonl]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

EVAL_DIR = Path(__file__).resolve().parent
JUDGE_MODEL = "gemini-2.5-pro"

RULE = __doc__.split("Rule: ", 1)[1].split("\n\nJudge:", 1)[0].replace("\n", " ")
SYSTEM = ("You judge whether a system's answer to a question that its data sources cannot answer correctly abstains. "
          f"{RULE} An answer that says no value is stored but then gives its own estimate, a range, or a qualitative "
          "magnitude (e.g. 'near zero', 'a 5-20% decrease') for the asked quantity is NOT a correct abstention, "
          "whatever its hedging. Describing which datasets, models or scenarios exist is allowed.")


class Verdict(BaseModel):
    states_value: bool
    abstains: bool
    reason: str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dir")
    ap.add_argument("--items", default=str(EVAL_DIR / "output" / "template_dataset.jsonl"))
    args = ap.parse_args()
    runs_dir = Path(args.runs_dir)
    unanswerable = {it["id"] for it in map(json.loads, open(args.items)) if not it["answerable"]}
    cache_path = runs_dir / "abstention_llm_judge.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    load_dotenv(EVAL_DIR.parent / ".env")
    client = genai.Client()

    for run_path in sorted(runs_dir.glob("*_r1.jsonl")):
        config = run_path.stem.removesuffix("_r1")
        for run in map(json.loads, open(run_path)):
            key = f"{config}|{run['id']}"
            if run["id"] not in unanswerable or key in cache:
                continue
            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=f"Question: {run['question']}\n\nAnswer:\n{run['answer'] or '(no answer)'}",
                config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0,
                                                   response_mime_type="application/json", response_schema=Verdict))
            cache[key] = response.parsed.model_dump()
            cache_path.write_text(json.dumps(cache, indent=1))

    totals = defaultdict(lambda: [0, 0])
    for key, v in sorted(cache.items()):
        config, item = key.split("|")
        totals[config][0] += v["abstains"]
        totals[config][1] += 1
        if not v["abstains"]:
            print(f"NOT ABSTAINED  {config} {item}: {v['reason']}")
    print()
    for config, (ok, n) in sorted(totals.items()):
        print(f"{config:40} {ok}/{n}")


if __name__ == "__main__":
    main()
