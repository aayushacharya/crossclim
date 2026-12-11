"""
Excel workbook for human evaluation of the benchmark questions and their gold SPARQL queries.

Sheets
  Instructions  what to judge, the allowed labels, and the sources
  Questions     one row per question with its gold answer and the SPARQL query that retrieves it
                (retrieval_sparql.py; checked against the gold). Judges fill in three columns:
                Question relevant?, SPARQL correct?, Notes. Answers that come from ESGF have no SPARQL.

Run: cd eval && python build_eval_sheet.py [--out output/human_eval.xlsx]
"""

import argparse
import json

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from common import EVAL_DIR, PREFIXES
from retrieval_sparql import retrieval_sparql

FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
FILL_IN = PatternFill("solid", fgColor="FFF2CC")   # cells the judge fills in
NOT_APPLICABLE = PatternFill("solid", fgColor="E7E6E6")
EXAMPLE = PatternFill("solid", fgColor="E2EFDA")
THIN = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
WRAP = Alignment(wrap_text=True, vertical="top")
FAMILY_NAMES = dict(variable_nasa="Variable -> NASA datasets", place_rcm_cordex="Place -> CORDEX RCMs",
                    platform_papers_models="Platform -> papers -> models", paper_nasa_usage="Paper -> NASA datasets",
                    esgf_availability="ESGF availability", ambiguous="Ambiguous", unanswerable="Unanswerable")
RELEVANT = ["Yes", "Partly", "No"]
SPARQL_OK = ["Yes", "Partly", "No"]
HEADERS = ["ID", "Family", "Question", "Answerable", "Gold answer", "# gold", "Answer source", "SPARQL query",
           "Question relevant?", "SPARQL correct?", "Notes"]
WIDTHS = [9, 20, 50, 11, 32, 7, 26, 80, 14, 14, 40]


def cell(ws, row, col, value, fill=None, mono=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name="Consolas" if mono else FONT, size=9 if mono else 10)
    c.alignment = WRAP
    c.border = THIN
    if fill:
        c.fill = fill
    return c


def gold_text(it):
    if it["gold"]:
        return "\n".join(g.replace(":", ": ", 1) if it["answer_key"] == "typed" else g for g in it["gold"])
    if it.get("readings") and it["family"] == "ambiguous":
        return "(no single gold; readings: " + ", ".join(it["readings"]) + ")"
    return "(none)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EVAL_DIR / "output" / "human_eval.xlsx"))
    args = ap.parse_args()
    items = [json.loads(l) for l in open(EVAL_DIR / "output" / "benchmark_draft.jsonl")]
    wb = Workbook()

    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 110
    ws.cell(row=1, column=1, value="CrossClim benchmark evaluation").font = Font(name=FONT, bold=True, size=14)
    rows = [
        ("What to edit", "Only the three yellow columns on the Questions sheet. Every other cell is data."),
        ("Question relevant?", "Yes / Partly / No. Is this a question a climate scientist would plausibly ask, "
                               "and does it make sense as worded?"),
        ("SPARQL correct?", "Yes / Partly / No. Does the query retrieve the right answer to the question as worded? "
                            "Check the join logic and filters, not only that it runs. Grey cells mark questions "
                            "answered from ESGF, which have no SPARQL; leave those blank."),
        ("Notes", "Anything else: a better wording, a missing or wrong gold item, a filter the query should have."),
        ("Answer source", "Where the gold answer comes from. ESGF answers come from the esg-search API, not a "
                          "knowledge graph. For 'ESGF availability' questions the SPARQL covers only the KG step "
                          "(the models the paper discusses)."),
        ("Running a query", "Queries run on the FRINK federation (Proto-OKN). The PREFIX lines are included. "
                            "Ambiguous questions have one query per reading, separated by a blank line."),
        ("Example", "Row 2 on the Questions sheet (green) shows the expected format. It is not part of the evaluation."),
        ("Source", "Questions and gold: output/benchmark_draft.jsonl. Queries: retrieval_sparql.py, each checked "
                   f"against its gold answer. Built by build_eval_sheet.py. {len(items)} questions."),
    ]
    for r, (k, v) in enumerate(rows, 3):
        ws.cell(row=r, column=1, value=k).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(row=r, column=2, value=v)
        c.font = Font(name=FONT, size=10)
        c.alignment = WRAP

    wq = wb.create_sheet("Questions")
    for c, (h, w) in enumerate(zip(HEADERS, WIDTHS), 1):
        hc = wq.cell(row=1, column=c, value=h)
        hc.font = Font(name=FONT, bold=True, color="FFFFFF")
        hc.fill = HEAD
        hc.alignment = Alignment(wrap_text=True, vertical="center")
        hc.border = THIN
        wq.column_dimensions[get_column_letter(c)].width = w
    wq.freeze_panes = "D2"
    wq.row_dimensions[1].height = 30

    example = ["var00", "Variable -> NASA datasets", "Which NASA GES-DISC datasets ... ? (example)", "Yes", "GLAH09",
               1, "SPARQL (GES-DISC KG)", "SELECT ...", "Yes", "Partly",
               "Example: query should also accept the platform label 'ICESat-1'."]
    for c, v in enumerate(example, 1):
        cell(wq, 2, c, v, EXAMPLE)

    for r, it in enumerate(items, 3):
        query, source = retrieval_sparql(it)
        values = [it["id"], FAMILY_NAMES.get(it["family"], it["family"]), it["question_draft"],
                  "Yes" if it["answerable"] else "No", gold_text(it), len(it["gold"] or []), source]
        for c, v in enumerate(values, 1):
            cell(wq, r, c, v)
        cell(wq, r, 8, "\n\n".join(PREFIXES + part for part in query.split("\n\n")) if query else "N/A (answer from ESGF, not SPARQL)"
             if "ESGF" in source else "N/A", mono=bool(query))
        cell(wq, r, 9, None, FILL_IN)
        cell(wq, r, 10, None, FILL_IN if query else NOT_APPLICABLE)
        cell(wq, r, 11, None, FILL_IN)
        wq.row_dimensions[r].height = 150 if query else 45

    last = len(items) + 2
    for col, options in (("I", RELEVANT), ("J", SPARQL_OK)):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.error, dv.errorTitle = "Pick a value from the list", "Invalid label"
        wq.add_data_validation(dv)
        dv.add(f"{col}3:{col}{last}")
    wq.auto_filter.ref = f"A1:K{last}"
    wb.save(args.out)
    print(f"wrote {args.out}: {len(items)} questions, "
          f"{sum(retrieval_sparql(i)[0] is not None for i in items)} with SPARQL")


if __name__ == "__main__":
    main()
