"""
Excel workbook for human evaluation of question templates (not individual questions).

Each row is one template with {slots}, two example questions, the resources it needs, and whether it is already a
benchmark family. Judges fill in: Question clear? (Yes / Partly / No), Usefulness (1-5), Notes.

Run: cd eval && python build_template_sheet.py [--out output/template_eval.xlsx]
"""

import argparse

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from common import EVAL_DIR

FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
FILL_IN = PatternFill("solid", fgColor="FFF2CC")
EXAMPLE = PatternFill("solid", fgColor="E2EFDA")
SECTION = PatternFill("solid", fgColor="D9E1F2")
THIN = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
WRAP = Alignment(wrap_text=True, vertical="top")

PUB, NASA, ESGF, XW = "ClimatePub4KG", "NASA GES-DISC KG", "ESGF", "CF-GCMD crosswalk"

# (template, [example questions], resources, benchmark family or "New")
CURRENT = [
    ("Which NASA GES-DISC datasets from the {platform} platform could be used to evaluate climate-model {variable}?",
     ["Which NASA GES-DISC datasets from the ICESat platform could be used to evaluate climate-model cloud optical depth (cod)?",
      "Which NASA GES-DISC datasets from the SMAP platform could be used to evaluate climate-model soil moisture (mrsos)?"],
     [XW, NASA], "Variable -> NASA datasets (var)"),
    ("Which NASA GES-DISC datasets could be used to evaluate climate-model {variable}?",
     ["Which NASA GES-DISC datasets could be used to evaluate climate-model mixed layer thickness (zmlo)?",
      "Which NASA GES-DISC datasets could be used to evaluate climate-model sea ice thickness (sithick)?"],
     [XW, NASA], "Ambiguous (amb01-02)"),
    ("Which regional climate models have {experiment} CORDEX simulations of {variable} covering {place} available on ESGF?",
     ["Which regional climate models have rcp85 CORDEX simulations of pr covering Ethiopia available on ESGF?",
      "Which regional climate models have rcp45 CORDEX simulations of tasmax covering Georgia available on ESGF?"],
     [PUB, ESGF], "Place -> CORDEX RCMs (place); amb03"),
    ("Which climate models or reanalyses are discussed in papers that used NASA GES-DISC data from the {platform} platform?",
     ["Which climate models or reanalyses are discussed in papers that used NASA GES-DISC data from the NOAA-7 platform?",
      "Which climate models or reanalyses are discussed in papers that used NASA GES-DISC data from the Aqua platform?"],
     [NASA, PUB], "Platform -> papers -> models (plat)"),
    ("Which NASA GES-DISC datasets were used by climate papers that discuss {model}?",
     ["Which NASA GES-DISC datasets were used by climate papers that discuss MIROC6?",
      "Which NASA GES-DISC datasets were used by climate papers that discuss GFDL-CM4?"],
     [PUB, NASA], "Paper -> NASA datasets (paper01-04, 08)"),
    ("Which NASA GES-DISC datasets did the paper \"{title}\" use, and which climate models or reanalyses does it discuss?",
     ["Which NASA GES-DISC datasets did the paper \"Diverging Trends in Rain-On-Snow Over High Mountain Asia\" use, "
      "and which climate models or reanalyses does it discuss?",
      "Which NASA GES-DISC datasets did the paper \"Global vegetation resilience linked to water availability and "
      "variability\" use, and which climate models or reanalyses does it discuss?"],
     [PUB, NASA], "Paper -> NASA datasets (paper05-07, 09); unans02"),
    ("Which of the climate models discussed in \"{title}\" have {variable} output for the {experiment} experiment on "
     "ESGF? Give a download link for one of the datasets.",
     ["Which of the climate models discussed in \"Poleward Shift in the Southern Hemisphere Westerly Winds Synchronous "
      "With the Deglacial Rise in CO2\" have siextentn output for the piControl experiment on ESGF? Give a download "
      "link for one of the datasets.",
      "Which of the climate models discussed in \"Global fully coupled climate-aerosol CMA-CPSv4: aerosol simulation "
      "performance\" have cdnc output for the historical experiment on ESGF?"],
     [PUB, ESGF], "ESGF availability (esgf)"),
    ("Is there {experiment} {variable} output from {model or model family} on ESGF?",
     ["Is there ssp585 tasmax output from MPI-ESM on ESGF?",
      "Is there ssp585 tas output from EC-EARTH on ESGF?"],
     [ESGF], "Ambiguous (amb04-05); unans01"),
]
NEW = [
    ("Which climate models provide {variable} for the {experiment} experiment on ESGF, and which NASA GES-DISC "
     "datasets could be used to evaluate them?",
     ["Which climate models provide pr for the historical experiment on ESGF, and which NASA GES-DISC datasets could "
      "be used to evaluate them?",
      "Which climate models provide clt for the amip experiment on ESGF, and which NASA GES-DISC datasets could be "
      "used to evaluate them?"],
     [ESGF, XW, NASA], "New"),
    ("Which NASA GES-DISC datasets come from the {instrument} instrument, and which climate papers mention {instrument}?",
     ["Which NASA GES-DISC datasets come from the AIRS instrument, and which climate papers mention AIRS?",
      "Which NASA GES-DISC datasets come from the OMI instrument, and which climate papers mention OMI?"],
     [NASA, PUB], "New"),
    ("Which climate papers discuss both {model} and the {instrument} instrument?",
     ["Which climate papers discuss both CESM2 and the MODIS instrument?",
      "Which climate papers discuss both ERA5 and the GPM instrument?"],
     [PUB], "New"),
    ("Which climate models are discussed in papers about {place}?",
     ["Which climate models are discussed in papers about Ethiopia?",
      "Which climate models are discussed in papers about the Tibetan Plateau?"],
     [PUB], "New"),
    ("Which regional climate models cover {place}, and which papers discuss them?",
     ["Which regional climate models cover Bangladesh, and which papers discuss them?",
      "Which regional climate models cover Chile, and which papers discuss them?"],
     [PUB], "New"),
    ("Which CMIP6 experiments of {model} include {variable} output on ESGF?",
     ["Which CMIP6 experiments of CESM2 include siconc output on ESGF?",
      "Which CMIP6 experiments of UKESM1-0-LL include pr output on ESGF?"],
     [ESGF], "New"),
    ("Which observational datasets are used alongside {model} in climate papers, and which of them come from NASA "
     "GES-DISC?",
     ["Which observational datasets are used alongside MIROC6 in climate papers, and which of them come from NASA "
      "GES-DISC?",
      "Which observational datasets are used alongside E3SM-1-0 in climate papers, and which of them come from NASA "
      "GES-DISC?"],
     [PUB, NASA], "New"),
    ("Which climate papers used NASA GES-DISC data from the {platform} platform and discuss {experiment} simulations?",
     ["Which climate papers used NASA GES-DISC data from the Aura platform and discuss historical simulations?",
      "Which climate papers used NASA GES-DISC data from the TRMM platform and discuss ssp585 simulations?"],
     [NASA, PUB], "New"),
    ("Which institutes developed the climate models discussed in papers that used NASA GES-DISC data from the "
     "{platform} platform?",
     ["Which institutes developed the climate models discussed in papers that used NASA GES-DISC data from the Aqua "
      "platform?",
      "Which institutes developed the climate models discussed in papers that used NASA GES-DISC data from the "
      "Terra platform?"],
     [NASA, PUB], "New"),
    ("What will the {statistic} of {variable} in {place} be in {year} under {scenario}?",
     ["What will the mean July maximum temperature in Lagos be in 2060 under SSP5-8.5?",
      "How much will annual rainfall in Nairobi change by 2050 under SSP2-4.5?"],
     ["None (out of scope)"], "Unanswerable (unans04): tests that the system declines"),
]

HEADERS = ["ID", "Template", "Example questions", "Resources needed", "In current benchmark",
           "Question clear?", "Usefulness (1-5)", "Notes"]
WIDTHS = [7, 50, 70, 26, 26, 13, 13, 40]


def write(ws, row, col, value, fill=None, bold=False):
    c = ws.cell(row=row, column=col, value=value)
    c.font = Font(name=FONT, size=10, bold=bold)
    c.alignment = WRAP
    c.border = THIN
    if fill:
        c.fill = fill
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EVAL_DIR / "output" / "template_eval.xlsx"))
    args = ap.parse_args()
    wb = Workbook()

    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 110
    ws.cell(row=1, column=1, value="CrossClim question templates").font = Font(name=FONT, bold=True, size=14)
    notes = [
        ("What to judge", "Each row is a question template. Words in {braces} are filled in from the graphs. "
                          "Judge the template, using the example questions to see how it reads once filled in."),
        ("What to edit", "Only the three yellow columns on the Templates sheet."),
        ("Question clear?", "Yes / Partly / No. Would a climate scientist understand exactly what is being asked?"),
        ("Usefulness (1-5)", "How useful is an answer to this kind of question for real research? "
                             "1 = not useful, 3 = occasionally useful, 5 = something you would ask often."),
        ("Notes", "Better wording, a missing slot (e.g. time period, frequency), or a related template you would want."),
        ("Resources", f"{PUB}: our paper knowledge graph. {NASA}: NASA's dataset and publication graph. "
                      f"{ESGF}: the climate-model data archive. {XW}: our mapping from CMIP variables to NASA keywords."),
        ("Sections", f"Rows T01-T{len(CURRENT):02d} are the templates in the current benchmark. "
                     f"The rest are candidate new templates."),
        ("Example", "Row 2 (green) shows the expected format. It is not part of the evaluation."),
    ]
    for r, (k, v) in enumerate(notes, 3):
        ws.cell(row=r, column=1, value=k).font = Font(name=FONT, bold=True, size=10)
        c = ws.cell(row=r, column=2, value=v)
        c.font = Font(name=FONT, size=10)
        c.alignment = WRAP

    wt = wb.create_sheet("Templates")
    for c, (h, w) in enumerate(zip(HEADERS, WIDTHS), 1):
        hc = write(wt, 1, c, h, HEAD, bold=True)
        hc.font = Font(name=FONT, bold=True, color="FFFFFF")
        hc.alignment = Alignment(wrap_text=True, vertical="center")
        wt.column_dimensions[get_column_letter(c)].width = w
    wt.freeze_panes = "C2"
    for c, v in enumerate(["T00", "Which {thing} ... ? (example)", "1. Which ... ?\n2. Which ... ?", PUB, "New",
                           "Partly", 3, "Example: say which time period is meant."], 1):
        write(wt, 2, c, v, EXAMPLE)

    row, n = 3, 0
    for title, block in (("Templates in the current benchmark", CURRENT), ("Candidate new templates", NEW)):
        wt.merge_cells(start_row=row, start_column=1, end_row=row, end_column=len(HEADERS))
        write(wt, row, 1, title, SECTION, bold=True)
        row += 1
        for template, examples, resources, family in block:
            n += 1
            values = [f"T{n:02d}", template, "\n".join(f"{i}. {q}" for i, q in enumerate(examples, 1)),
                      "\n".join(resources), family]
            for c, v in enumerate(values, 1):
                write(wt, row, c, v)
            for c in (6, 7, 8):
                write(wt, row, c, None, FILL_IN)
            row += 1
    assert n <= 20, n
    for col, options in (("F", ["Yes", "Partly", "No"]), ("G", ["1", "2", "3", "4", "5"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        dv.error, dv.errorTitle = "Pick a value from the list", "Invalid value"
        wt.add_data_validation(dv)
        dv.add(f"{col}3:{col}{row - 1}")
    wb.save(args.out)
    print(f"wrote {args.out}: {n} templates ({len(CURRENT)} current, {len(NEW)} new)")


if __name__ == "__main__":
    main()
