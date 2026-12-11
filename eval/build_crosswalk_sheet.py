"""
Excel workbook for human evaluation of the CF -> GCMD -> GES-DISC crosswalk (crosswalk/output/cf_gcmd_crosswalk.json).

The crosswalk has 2,594 items, too many to judge, so a seeded stratified sample is drawn from items whose variables
at least one ClimatePub4KG paper mentions (the ones questions can reach):
  NVS + LLM     items with an authoritative NVS P07->P64 mapping (the LLM also ran on them)
  LLM, CF name  valid CF standard name, LLM mapping only
  LLM, no CF    variable whose CF name is missing or invalid, LLM mapping only
Each mapping (item x GCMD keyword) is one row with four columns: CF standard name, variable long name, GCMD keyword
and the judge's label (Exact / Broader, acceptable / Wrong). A hidden column keeps the stratum for the Summary.
The Summary sheet counts the labels per stratum with formulas.

Run: cd eval && python build_crosswalk_sheet.py [--out output/crosswalk_eval.xlsx] [--parts 3]
     Writes the full workbook plus --parts disjoint ones (<out>_part1.xlsx, ...) to split the work between judges.
"""

import argparse
import json
import random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from common import EVAL_DIR
from sample_and_gold import variable_mentions

CROSSWALK = EVAL_DIR.parent / "crosswalk" / "output" / "cf_gcmd_crosswalk.json"
SEED = "crosswalk-eval-2027"
STRATA = {"NVS + LLM": 30, "LLM, CF name": 40, "LLM, no CF name": 30}
FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
FILL_IN = PatternFill("solid", fgColor="FFF2CC")
EXAMPLE = PatternFill("solid", fgColor="E2EFDA")
BAND = PatternFill("solid", fgColor="F2F2F2")
THIN = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
WRAP = Alignment(wrap_text=True, vertical="top")
LABELS = ["Exact", "Broader, acceptable", "Wrong"]
HEADERS = ["CF standard name", "Variable long name", "GCMD keyword", "GCMD keyword correct?"]
WIDTHS = [40, 34, 70, 22]


def stratum(item):
    sources = {s["source"] for m in item["mappings"] for s in m["sources"]}
    if not sources:
        return "Unmapped"
    if "nvs" in sources:
        return "NVS + LLM"
    return "LLM, CF name" if item["kind"] == "cf" else "LLM, no CF name"


def write(ws, row, col, value, fill=None, bold=False, color=None):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name=FONT, size=10, bold=bold, color=color)
    c.alignment = WRAP
    c.border = THIN
    if fill:
        c.fill = fill
    return c


def sample(items, mentions):
    rng = random.Random(SEED)
    picked = []
    for name, n in STRATA.items():
        pool = [i for i in items if stratum(i) == name]
        mentioned = [i for i in pool if max([mentions.get(v["name"], 0) for v in i["variables"]] or [0]) >= 1]
        rest = [i for i in pool if i not in mentioned]
        rng.shuffle(mentioned)
        rng.shuffle(rest)
        picked += [(name, i) for i in (mentioned + rest)[:n]]
    return picked


def split(picked, parts):
    """Disjoint parts, balanced per stratum and by mapping rows; each variable's rows stay together."""
    out = [[] for _ in range(parts)]
    rows = [0] * parts
    for name in STRATA:
        for st, it in [p for p in picked if p[0] == name]:
            k = min(range(parts), key=lambda j: (sum(q[0] == name for q in out[j]), rows[j]))
            out[k].append((st, it))
            rows[k] += len(it["mappings"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EVAL_DIR / "output" / "crosswalk_eval.xlsx"))
    ap.add_argument("--parts", type=int, default=3, help="also write this many disjoint workbooks, one per annotator")
    args = ap.parse_args()
    items = json.loads(CROSSWALK.read_text())
    picked = sample(items, variable_mentions())
    build(picked, len(items), args.out, "")
    if args.parts > 1:
        stem = args.out.removesuffix(".xlsx")
        for k, part in enumerate(split(picked, args.parts), 1):
            build(part, len(items), f"{stem}_part{k}.xlsx", f" (part {k} of {args.parts}: {len(part)} variables)")


def build(picked, n_items, out, part_note):
    wb = Workbook()

    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 110
    ws.cell(row=1, column=1, value="CF -> GCMD crosswalk evaluation" + part_note).font = Font(name=FONT, bold=True, size=14)
    notes = [
        ("What it is", "The crosswalk maps each climate-model variable (by CF standard name, or by the variable when "
                       "it has no valid CF name) to GCMD Science Keywords, which is how NASA GES-DISC tags its "
                       "datasets. It lets a question about CMIP 'pr' reach GES-DISC PRECIPITATION datasets."),
        ("What to judge", "Each row on the Mappings sheet is one mapping: a variable (CF standard name and long name) "
                          "to one GCMD keyword. A variable can have several rows, one per keyword."),
        ("What to edit", "Only the yellow column, GCMD keyword correct?"),
        ("GCMD keyword correct?", "Exact: the keyword is this quantity. Broader, acceptable: a parent category that "
                                  "would still find relevant datasets (e.g. PRECIPITATION for convective "
                                  "precipitation). Wrong: unrelated, or too far from the quantity to be useful."),
        ("Sample", f"{len(picked)} of {n_items} crosswalk items, seeded random sample ({SEED}): "
                   + ", ".join(f"{sum(p[0] == k for p in picked)} {k}" for k in STRATA)
                   + " (NVS: the NERC Vocabulary Server's published mapping; LLM: gemini-2.5-pro). Only variables "
                     "that at least one ClimatePub4KG paper mentions. Built by build_crosswalk_sheet.py."),
        ("Example", "Row 2 (green) on the Mappings sheet shows the expected format. It is not part of the evaluation."),
    ]
    for r, (k, v) in enumerate(notes, 3):
        ws.cell(row=r, column=1, value=k).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(row=r, column=2, value=v)
        c.font = Font(name=FONT, size=10)
        c.alignment = WRAP

    wm = wb.create_sheet("Mappings")
    for c, (h, w) in enumerate(zip(HEADERS, WIDTHS), 1):
        write(wm, 1, c, h, HEAD, bold=True, color="FFFFFF")
        wm.column_dimensions[get_column_letter(c)].width = w
    write(wm, 1, 5, "Stratum (for Summary)")
    wm.column_dimensions["E"].hidden = True   # judges see only the four columns
    wm.freeze_panes = "A2"
    for c, v in enumerate(["convective_precipitation_flux", "Convective Precipitation",
                           "EARTH SCIENCE > ATMOSPHERE > PRECIPITATION > PRECIPITATION AMOUNT",
                           "Broader, acceptable"], 1):
        write(wm, 2, c, v, EXAMPLE)

    row = 3
    for n, (name, it) in enumerate(picked, 1):
        band = BAND if n % 2 == 0 else None
        cf = it["cf_standard_name"] or (f"(none; given as {it['cf_raw']})" if it["cf_raw"] else "(none)")
        mappings = sorted(it["mappings"], key=lambda m: min(s.get("rank", 99) for s in m["sources"]))
        for m in mappings:
            for c, v in enumerate([cf, "; ".join(it["long_names"]), m["gcmd_path"]], 1):
                write(wm, row, c, v, band)
            write(wm, row, 4, None, FILL_IN)
            write(wm, row, 5, name)
            row += 1
    last = row - 1
    dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True)
    dv.error, dv.errorTitle = "Pick a value from the list", "Invalid label"
    wm.add_data_validation(dv)
    dv.add(f"D3:D{last}")
    wm.auto_filter.ref = f"A1:D{last}"

    su = wb.create_sheet("Summary", 1)
    su.column_dimensions["A"].width = 30
    cols = list(STRATA) + ["All"]
    for c, h in enumerate(["Label"] + cols, 1):
        write(su, 1, c, h, HEAD, bold=True, color="FFFFFF")
        if c > 1:
            su.column_dimensions[get_column_letter(c)].width = 16
    lab_rng, str_rng = f"Mappings!$D$3:$D${last}", f"Mappings!$E$3:$E${last}"
    for r, lab in enumerate(LABELS + ["Judged"], 2):
        write(su, r, 1, lab)
        crit = '"<>"' if lab == "Judged" else f'"{lab}"'
        for c, s in enumerate(cols, 2):
            strat = "" if s == "All" else f',{str_rng},"{s}"'
            write(su, r, c, f"=COUNTIFS({lab_rng},{crit}{strat})")
    r = len(LABELS) + 3
    write(su, r, 1, "Acceptable share (Exact + Broader)", bold=True)
    for c in range(2, len(cols) + 2):
        col = get_column_letter(c)
        cell = write(su, r, c, f'=IF({col}{r - 1}=0,"",({col}2+{col}3)/{col}{r - 1})')
        cell.number_format = "0%"
    wb.save(out)
    print(f"wrote {out}: {len(picked)} items, {last - 2} mapping rows")


if __name__ == "__main__":
    main()
