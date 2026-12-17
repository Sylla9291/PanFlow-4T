"""Join the four generated feature tables to the investigator's eligibility manifest."""

import argparse
from pathlib import Path

import pandas as pd

from feature_sets import SCORE_FEATURES
from panflow import DIAGNOSES, check_ids

COHORTS = {"train": "train", "val": "validation",
           "test1": "external_test_1", "test2": "external_test_2"}


def assemble(manifest, root):
    ref = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    ref = ref[["case_id", "cohort", "image_key", "dx"]].copy()
    check_ids(ref)
    if (not ref.cohort.isin(COHORTS).all() or not ref.dx.isin(DIAGNOSES).all()
            or ref.image_key.str.strip().eq("").any()
            or ref.duplicated(["cohort", "image_key"]).any()):
        raise ValueError("Invalid manifest. Verify cohort labels, image keys and reference types.")
    columns = sorted(set().union(*SCORE_FEATURES.values()))
    tables = []
    for cohort, subset in ref.groupby("cohort", sort=False):
        path = root / COHORTS[cohort] / "radiomics_av" / "habitat_radiomics_AV_wide.csv"
        features = pd.read_csv(path, dtype={"case_id": str}, float_precision="round_trip",
                               usecols=lambda c: c == "case_id" or c in columns)
        check_ids(features)
        if not set(subset.image_key).issubset(features.case_id):
            raise ValueError("Some manifest images have no corresponding extracted features.")
        if not set(columns).issubset(features.columns):
            raise ValueError("Missing feature columns. Check the extraction log and settings.")
        features = features.rename(columns={"case_id": "image_key"})
        tables.append(subset.merge(features, on="image_key", validate="one_to_one"))
    result = pd.concat(tables, ignore_index=True).set_index("case_id").loc[ref.case_id].reset_index()
    return result[["case_id", "cohort", "dx", *columns]]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    assemble(args.manifest, args.root).to_csv(args.output, mode="x", index=False)
