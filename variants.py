"""Cyst fluid variant summaries from the two published supplementary workbooks."""

import argparse
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
import pandas as pd
from scipy.stats import fisher_exact, false_discovery_control
from statsmodels.stats.proportion import confint_proportions_2indep

FOUR = ("IPMN", "MCN", "SCN", "SPN")
GENES = ("KRAS", "GNAS", "VHL", "CTNNB1")
GC_TYPES = {
    "IPMN-associated PDAC": "IPMN", "IPMN with LGD": "IPMN", "IPMN with HGD": "IPMN",
    "MCN-associated PDAC": "MCN", "MCN with LGD": "MCN", "MCN with HGD": "MCN",
    "Serous cystadenoma": "SCN", "Solid-pseudopapillary neoplasm": "SPN",
}


def gc_data(path):
    book = load_workbook(path, read_only=True, data_only=True)
    sheet = book["Supplementary Table 1"]
    if (sheet["J3"].value, sheet["P3"].value, sheet["S3"].value) != (
            "Viscosity", "PancreaSeq GC", "Diagnosis"):
        raise ValueError("Unexpected GC workbook layout.")
    rows = []
    for row in sheet.values:
        if type(row[1]) is not int:
            continue
        report, dx = row[15], row[18]
        if not isinstance(report, str) or report.strip().upper() in (
                "", "N/A", "NA", "QNS", "INSUFFICIENT", "FAILED"):
            raise ValueError("Missing sequencing report.")

        def calls(gene):
            pattern = rf"\b{gene}\s+(p\.[A-Za-z0-9_.*]+)((?:,\s*(?:p\.)?[A-Z][0-9]+[A-Za-z0-9_.*]+)*)"
            return " ".join(a + b for a, b in re.findall(pattern, report))

        markers = {g: bool(calls(g)) for g in GENES}
        markers["GNAS"] = bool(re.search(r"R201[A-Z]", calls("GNAS")))
        markers["Q227"] = "Q227" in calls("GNAS")
        rows.append(dict(dx=GC_TYPES.get(dx, "Other"), source="EUS",
                         invasive="associated PDAC" in str(dx), viscosity=row[9], **markers))
    book.close()
    return pd.DataFrame(rows)


def comp_data(path):
    book = load_workbook(path, read_only=True, data_only=True)

    def lookup(sheet, key, pattern):
        iterator = iter(book[sheet].values)
        cols = [str(x).strip() for x in next(iterator)]
        records = {}
        for line in iterator:
            row = dict(zip(cols, line))
            match = re.fullmatch(pattern, str(row[key]).strip())
            if match:
                if match[1] in records:
                    raise ValueError("Duplicate workbook key.")
                records[match[1]] = row
        return records

    first = lookup("Supplemental Table 1", "Patient_ID", r"(\d+)")
    third = lookup("Supplemental Table 3", "Patient", r"(\d+)\.event_1")
    book.close()
    if not first or first.keys() != third.keys():
        raise ValueError("Unmatched CompCyst records.")
    rows = []
    for key, x in first.items():
        raw = str(x["Pathologic diagnosis"]).strip()
        dx = {"Serous cystic neoplasm": "SCN", "Pancreatic adenocarcinoma": "Adenocarcinoma"}.get(
            raw, raw if raw in FOUR else "Other")
        suspected = str(third[key]["Pre-operative cyst type diagnosis"]).strip() == "Mucin producing cyst"
        unclear = str(x["Communication with main pancreatic duct"]).strip() == "Not clear"
        mutations = {}
        for gene in GENES:
            call = str(x[gene + " Gene Mutation"]).strip()
            if call != "WT" and not call.startswith(gene + " p."):
                raise ValueError("Unexpected mutation field.")
            mutations[gene] = call != "WT" if gene != "GNAS" else bool(
                re.match(r"GNAS p\.R201[A-Z*]", call))
        rows.append(dict(dx=dx, source=str(x["Source of cyst fluid"]).strip(),
                         unclear=suspected and unclear, **mutations))
    return pd.DataFrame(rows)


def summarize(comp, gc):
    groups = []
    for name, frame in [("CompCyst", comp), ("PancreaSeq GC", gc)]:
        selected = frame.loc[frame.dx.isin(FOUR)]
        for source, part in selected.groupby("source"):
            for dx in FOUR:
                subset = part.loc[part.dx == dx]
                groups.append(dict(dataset=name, source=source, diagnosis=dx, n=len(subset),
                                   **subset[list(GENES)].sum().to_dict()))
    unclear = comp.loc[comp.unclear].copy()
    unclear["stratum"] = np.select(
        [unclear.GNAS, unclear.KRAS, unclear.VHL, unclear.CTNNB1],
        ["R201", "KRAS without R201", "VHL", "CTNNB1"], default="none")
    strata = unclear.groupby(["stratum", "source", "dx"]).size().reset_index(name="n")

    nonviscous = gc.loc[gc.viscosity == "Nonviscous"].copy()
    nonviscous["GNAS"] |= nonviscous.Q227
    four = nonviscous.loc[nonviscous.dx.isin(FOUR)]
    counts = four.groupby([*GENES, "dx"]).size().reset_index(name="n")
    effects = []
    for group, part in [("all", four), ("noninvasive", four[~four.invasive]),
                        ("invasive", four[four.invasive])]:
        table = []
        for name in FOUR[:2]:
            dx = part[part.dx == name]
            k = int((dx.KRAS | dx.GNAS).sum())
            table.append((k, len(dx) - k))
        (a, b), (c, d) = table
        ci = confint_proportions_2indep(a, a+b, c, c+d, method="newcomb", compare="diff")
        effects.append(dict(group=group, ipmn_n=a, ipmn_N=a+b, mcn_n=c, mcn_N=c+d,
                            pp=100*(a/(a+b)-c/(c+d)), lo=100*ci[0], hi=100*ci[1],
                            p=fisher_exact(table).pvalue))
    effects = pd.DataFrame(effects)
    effects["q"] = false_discovery_control(effects.p)
    populations = []
    for group, part in [("GC four", four), ("GC all", nonviscous), ("CompCyst", unclear)]:
        negative = ~part[list(GENES)].any(axis=1)
        populations.append(dict(group=group, n=len(part), MCN=int((part.dx == "MCN").sum()),
                                negative=int(negative.sum()),
                                negative_MCN=int(((part.dx == "MCN") & negative).sum())))
    return dict(frequency=pd.DataFrame(groups), communication=strata, nonviscous=counts,
                invasion=effects, populations=pd.DataFrame(populations))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("compcyst")
    cli.add_argument("gc")
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    tables = summarize(comp_data(args.compcyst), gc_data(args.gc))
    args.output.mkdir(parents=True, exist_ok=False)
    for key, table in tables.items():
        table.to_csv(args.output / (key + ".csv"), index=False)
