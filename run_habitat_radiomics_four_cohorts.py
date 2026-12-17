#!/usr/bin/env python3
"""Run A/V habitat radiomics for four cohorts.

The expected input root contains these four cohort directories by default:

    train/
    val/
    test1/
    test2/

Each cohort is scanned recursively for case folders containing paired A and V
children. K-Means habitat models are fitted on the training cohort only, then
the frozen models are applied to the validation and external-test cohorts.
Finally, PyRadiomics features are extracted for every cohort.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import joblib

import habitat_extract_radiomics_av as radiomics_av
import habitat_pipeline_av as pipeline_av


LOGGER = logging.getLogger("run_habitat_radiomics_four_cohorts")

DEFAULT_COHORTS = (
    ("train", "train"),
    ("validation", "val"),
    ("external_test_1", "test1"),
    ("external_test_2", "test2"),
)


def format_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {sec}s"
    if minutes:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def status_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    return counts


def log_stage(title: str) -> None:
    LOGGER.info("=" * 88)
    LOGGER.info(title)
    LOGGER.info("=" * 88)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit A/V habitat models on the training cohort, apply them to "
            "validation/external-test cohorts, and extract PyRadiomics features."
        )
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Parent directory containing the four cohort folders.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Directory where habitat maps, models, QC, and features are written.",
    )
    parser.add_argument("--train-folder", default="train")
    parser.add_argument("--validation-folder", default="val")
    parser.add_argument("--external-test1-folder", default="test1")
    parser.add_argument("--external-test2-folder", default="test2")
    parser.add_argument("--a-dir-name", default="A")
    parser.add_argument("--v-dir-name", default="V")
    parser.add_argument("--mask-pattern", default="*.nii*")
    parser.add_argument("--series-policy", choices=("largest", "error"), default="largest")
    parser.add_argument(
        "--mask-alignment", choices=("physical", "index", "auto"), default="auto"
    )
    parser.add_argument("--registration", choices=("rigid", "none"), default="rigid")
    parser.add_argument("--registration-sampling", type=float, default=0.10)
    parser.add_argument("--registration-iterations", type=int, default=200)
    parser.add_argument(
        "--k",
        default="5",
        help="Number of habitats, or 'auto' to select k by elbow method on training samples.",
    )
    parser.add_argument("--k-min", type=int, default=2, help="Minimum k when --k auto.")
    parser.add_argument("--k-max", type=int, default=8, help="Maximum k when --k auto.")
    parser.add_argument(
        "--elbow-sample-limit",
        type=int,
        default=100000,
        help="Maximum sampled voxels per region for elbow-method k selection.",
    )
    parser.add_argument("--peri-mm", type=float, default=3.0)
    parser.add_argument("--samples-per-case", type=int, default=20000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--algorithm", choices=("minibatch", "kmeans"), default="minibatch")
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--peri-min-hu", type=float, default=None)
    parser.add_argument("--peri-max-hu", type=float, default=None)
    parser.add_argument("--minimum-voxels", type=int, default=10)
    parser.add_argument(
        "--radiomics-workers",
        type=int,
        default=1,
        help="Number of worker processes for PyRadiomics extraction.",
    )
    parser.add_argument("--skip-radiomics", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_root / "four_cohorts_habitat.log", encoding="utf-8"),
        ],
        force=True,
    )


def pipeline_args(args: argparse.Namespace, cohort_root: Path, cohort_output: Path) -> SimpleNamespace:
    return SimpleNamespace(
        train_root=cohort_root.resolve(),
        output_root=cohort_output.resolve(),
        a_dir_name=args.a_dir_name,
        v_dir_name=args.v_dir_name,
        mask_pattern=args.mask_pattern,
        series_policy=args.series_policy,
        mask_alignment=args.mask_alignment,
        registration=args.registration,
        registration_sampling=args.registration_sampling,
        registration_iterations=args.registration_iterations,
        k=args.k,
        k_min=args.k_min,
        k_max=args.k_max,
        elbow_sample_limit=args.elbow_sample_limit,
        peri_mm=args.peri_mm,
        samples_per_case=args.samples_per_case,
        random_state=args.random_state,
        algorithm=args.algorithm,
        n_init=args.n_init,
        batch_size=args.batch_size,
        peri_min_hu=args.peri_min_hu,
        peri_max_hu=args.peri_max_hu,
        overwrite=args.overwrite,
    )


def metadata_parameters(args: argparse.Namespace, cohort_root: Path, cohort_output: Path) -> dict[str, Any]:
    parameters = vars(pipeline_args(args, cohort_root, cohort_output)).copy()
    parameters.update({"train_root": str(cohort_root), "output_root": str(cohort_output)})
    return parameters


def validate_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise RuntimeError(f"Output directory is not empty: {path}; use --overwrite")
    path.mkdir(parents=True, exist_ok=True)


def cohort_roots(args: argparse.Namespace) -> list[tuple[str, str, Path]]:
    names = (
        ("train", args.train_folder),
        ("validation", args.validation_folder),
        ("external_test_1", args.external_test1_folder),
        ("external_test_2", args.external_test2_folder),
    )
    return [(key, folder, (args.data_root / folder).resolve()) for key, folder in names]


def write_inventory(output_root: Path, cases: list[pipeline_av.AVCase], rejected: list[dict[str, str]]) -> None:
    rows = [
        {**asdict(case), "a_dicom_files": list(case.a_dicom_files), "v_dicom_files": list(case.v_dicom_files)}
        for case in cases
    ]
    with (output_root / "case_inventory_av.json").open("w", encoding="utf-8") as handle:
        json.dump({"cases": rows, "rejected": rejected}, handle, ensure_ascii=False, indent=2)
    LOGGER.info(
        "Case inventory written: %s | accepted=%d rejected=%d",
        output_root / "case_inventory_av.json",
        len(cases),
        len(rejected),
    )


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def radiomics_metadata(
    args: argparse.Namespace,
    k: int,
    n_cases: int,
    case_summary: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "pipeline": "A/V habitat PyRadiomics feature extraction",
        "feature_classes": "all",
        "image_types": list(radiomics_av.IMAGE_TYPES),
        "parameters": {
            "bin_width": 25,
            "sigma": [3, 5],
            "interpolator": "sitkBSpline",
            "resampled_spacing_xyz_mm": [1, 1, 1],
            "voxel_array_shift": 1000,
            "normalize": True,
            "normalize_scale": 100,
            "geometry_tolerance": 1e-4,
            "minimum_voxels": args.minimum_voxels,
            "workers": args.radiomics_workers,
        },
        "n_cases": n_cases,
        "habitat_count": k,
        "n_success": sum(item.get("status") == "ok" for item in case_summary),
        "cases": case_summary,
    }


def write_radiomics_checkpoint(
    args: argparse.Namespace,
    radiomics_output: Path,
    rows: list[dict[str, Any]],
    qc_rows: list[dict[str, Any]],
    case_summary: list[dict[str, Any]],
    k: int,
    n_cases: int,
) -> None:
    radiomics_av.write_csv(radiomics_output / "habitat_radiomics_AV_wide.csv", rows, ["case_id"])
    radiomics_av.write_csv(
        radiomics_output / "habitat_radiomics_AV_qc.csv",
        qc_rows,
        ["case_id", "region", "habitat", "phase", "status", "voxels", "feature_count", "error"],
    )
    metadata = radiomics_metadata(args, k, n_cases, case_summary)
    with (radiomics_output / "radiomics_AV_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


def training_model_paths(output_root: Path) -> tuple[Path, Path]:
    models = output_root / "models"
    return models / "intratumoral_AV_kmeans.joblib", models / "peritumoral_AV_kmeans.joblib"


def exported_case_reports(output_root: Path) -> list[dict[str, Any]]:
    cases_root = output_root / "cases"
    reports: list[dict[str, Any]] = []
    for qc_path in sorted(cases_root.rglob("quality_control_av.json")):
        try:
            report = read_json(qc_path)
        except Exception as exc:
            report = {"case_id": qc_path.parent.relative_to(cases_root).as_posix(), "status": "error", "error": str(exc)}
        report.setdefault("case_id", qc_path.parent.relative_to(cases_root).as_posix())
        reports.append(report)
    return reports


def load_inventory(output_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    inventory_path = output_root / "case_inventory_av.json"
    if not inventory_path.is_file():
        return [], []
    inventory = read_json(inventory_path)
    return list(inventory.get("cases", [])), list(inventory.get("rejected", []))


def av_cases_from_inventory(rows: list[dict[str, Any]]) -> list[pipeline_av.AVCase]:
    cases: list[pipeline_av.AVCase] = []
    for row in rows:
        try:
            cases.append(
                pipeline_av.AVCase(
                    case_id=str(row["case_id"]),
                    case_dir=str(row["case_dir"]),
                    a_dir=str(row["a_dir"]),
                    v_dir=str(row["v_dir"]),
                    a_series_id=str(row["a_series_id"]),
                    v_series_id=str(row["v_series_id"]),
                    a_dicom_files=tuple(str(item) for item in row["a_dicom_files"]),
                    v_dicom_files=tuple(str(item) for item in row["v_dicom_files"]),
                    v_mask_path=str(row["v_mask_path"]),
                )
            )
        except KeyError as exc:
            raise RuntimeError(f"Invalid case_inventory_av.json row, missing {exc}: {row}") from exc
    return cases


def load_existing_apply_outputs(
    cohort_key: str, output_root: Path
) -> Optional[dict[str, Any]]:
    exports = exported_case_reports(output_root)
    ok_exports = [item for item in exports if item.get("status") == "ok"]
    metadata_path = output_root / "run_metadata_av.json"
    if not ok_exports or not metadata_path.is_file():
        return None
    cases, rejected = load_inventory(output_root)
    LOGGER.info(
        "[%s] Existing habitat maps detected: exported_cases=%d. Skipping scan/prepare/export.",
        cohort_key,
        len(ok_exports),
    )
    return {"cases": cases or exports, "rejected": rejected, "exports": exports}


def save_resumed_training_metadata(
    args: argparse.Namespace,
    cohort_root: Path,
    output_root: Path,
    cases: list[dict[str, Any]],
    rejected: list[dict[str, str]],
    exports: list[dict[str, Any]],
    intra_bundle: dict[str, Any],
    peri_bundle: dict[str, Any],
) -> None:
    metadata = {
        "pipeline": "paired arterial-venous CT voxel habitat clustering",
        "cohort": "train",
        "model_role": "fit_on_this_cohort",
        "resume_note": "Loaded existing training models and exported habitat maps; expensive preparation was skipped.",
        "reference_phase": "V",
        "feature_order": ["HU_A_registered", "HU_V"],
        "parameters": metadata_parameters(args, cohort_root, output_root),
        "discovered_cases": len(cases) if cases else len(exports),
        "usable_cases": sum(item.get("status") == "ok" for item in exports),
        "rejected": rejected,
        "preparation_report": [],
        "export_report": exports,
        "intratumoral_model": pipeline_av.bundle_metadata(intra_bundle),
        "peritumoral_model": pipeline_av.bundle_metadata(peri_bundle),
    }
    with (output_root / "run_metadata_av.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)


def load_existing_training_outputs(
    args: argparse.Namespace, cohort_root: Path, output_root: Path
) -> Optional[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
    intra_model, peri_model = training_model_paths(output_root)
    if not intra_model.is_file() or not peri_model.is_file():
        return None
    exports = exported_case_reports(output_root)
    ok_exports = [item for item in exports if item.get("status") == "ok"]
    if not ok_exports:
        return None
    LOGGER.info(
        "[train] Existing training outputs detected: models=%s, exported_cases=%d. Skipping training preparation/export.",
        intra_model.parent,
        len(ok_exports),
    )
    intra_bundle = joblib.load(intra_model)
    peri_bundle = joblib.load(peri_model)
    args.k = int(len(intra_bundle["raw_to_habitat_label"]))
    LOGGER.info("[train] Resumed habitat count k=%d from saved model", args.k)
    cases, rejected = load_inventory(output_root)
    save_resumed_training_metadata(
        args, cohort_root, output_root, cases, rejected, exports, intra_bundle, peri_bundle
    )
    LOGGER.info("[train] Resumed metadata written: %s", output_root / "run_metadata_av.json")
    return intra_bundle, peri_bundle, {"cases": cases or exports, "rejected": rejected, "exports": exports}


def save_training_metadata(
    args: argparse.Namespace,
    cohort_key: str,
    cohort_root: Path,
    output_root: Path,
    cases: list[pipeline_av.AVCase],
    rejected: list[dict[str, str]],
    prepared: list[pipeline_av.PreparedCase],
    preparation: list[dict[str, Any]],
    exports: list[dict[str, Any]],
    intra_bundle: dict[str, Any],
    peri_bundle: dict[str, Any],
    k_selection: dict[str, Any] | None = None,
) -> None:
    metadata = {
        "pipeline": "paired arterial-venous CT voxel habitat clustering",
        "cohort": cohort_key,
        "model_role": "fit_on_this_cohort",
        "reference_phase": "V",
        "feature_order": ["HU_A_registered", "HU_V"],
        "parameters": metadata_parameters(args, cohort_root, output_root),
        "k_selection": k_selection,
        "discovered_cases": len(cases),
        "usable_cases": len(prepared),
        "rejected": rejected,
        "preparation_report": preparation,
        "export_report": exports,
        "intratumoral_model": pipeline_av.bundle_metadata(intra_bundle),
        "peritumoral_model": pipeline_av.bundle_metadata(peri_bundle),
    }
    with (output_root / "run_metadata_av.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)


def save_apply_metadata(
    args: argparse.Namespace,
    cohort_key: str,
    cohort_root: Path,
    output_root: Path,
    train_output: Path,
    cases: list[pipeline_av.AVCase],
    rejected: list[dict[str, str]],
    prepared: list[pipeline_av.PreparedCase],
    preparation: list[dict[str, Any]],
    exports: list[dict[str, Any]],
    intra_bundle: dict[str, Any],
    peri_bundle: dict[str, Any],
) -> None:
    metadata = {
        "pipeline": "paired arterial-venous CT voxel habitat clustering",
        "cohort": cohort_key,
        "model_role": "applied_from_training_cohort",
        "training_results_root": str(train_output),
        "reference_phase": "V",
        "feature_order": ["HU_A_registered", "HU_V"],
        "parameters": metadata_parameters(args, cohort_root, output_root),
        "discovered_cases": len(cases),
        "usable_cases": len(prepared),
        "rejected": rejected,
        "preparation_report": preparation,
        "export_report": exports,
        "intratumoral_model": pipeline_av.bundle_metadata(intra_bundle),
        "peritumoral_model": pipeline_av.bundle_metadata(peri_bundle),
    }
    with (output_root / "run_metadata_av.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)


def fit_training_cohort(
    args: argparse.Namespace, cohort_root: Path, output_root: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    log_stage(f"[train] Fit habitat models from training cohort")
    LOGGER.info("[train] Input root: %s", cohort_root)
    LOGGER.info("[train] Output root: %s", output_root)
    cohort_args = pipeline_args(args, cohort_root, output_root)
    resumed = load_existing_training_outputs(args, cohort_root, output_root)
    if resumed is not None:
        LOGGER.info("[train] Resume finished in %s", format_duration(time.perf_counter() - started))
        return resumed
    LOGGER.info("[train] Scanning paired A/V cases recursively...")
    cases, rejected = pipeline_av.discover_cases(cohort_root, cohort_args)
    if not cases:
        raise RuntimeError(f"No paired A/V cases found in training cohort: {cohort_root}")
    LOGGER.info("Training cohort: discovered %d cases; rejected %d", len(cases), len(rejected))
    write_inventory(output_root, cases, rejected)
    LOGGER.info("[train] Preparing cases: DICOM read, A-to-V registration, mask alignment, ROI sampling...")
    prepared, intra_samples, peri_samples, preparation = pipeline_av.prepare_cases(cases, cohort_args)
    LOGGER.info(
        "[train] Prepared %d/%d cases | preparation status=%s",
        len(prepared),
        len(cases),
        status_counts(preparation),
    )
    LOGGER.info(
        "[train] K-Means samples: intratumoral=%d voxels, peritumoral=%d voxels, features=2",
        int(intra_samples.shape[0]),
        int(peri_samples.shape[0]),
    )
    k_selection = pipeline_av.resolve_k_from_samples(intra_samples, peri_samples, cohort_args)
    args.k = cohort_args.k
    LOGGER.info("[train] Resolved habitat count k=%s", args.k)
    LOGGER.info("[train] Fitting intratumoral K-Means model with k=%d...", args.k)
    intra_bundle = pipeline_av.fit_model(intra_samples, cohort_args, "intratumoral_AV")
    LOGGER.info("[train] Fitting peritumoral K-Means model with k=%d...", args.k)
    peri_bundle = pipeline_av.fit_model(peri_samples, cohort_args, "peritumoral_AV")
    models = output_root / "models"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(intra_bundle, models / "intratumoral_AV_kmeans.joblib")
    joblib.dump(peri_bundle, models / "peritumoral_AV_kmeans.joblib")
    LOGGER.info("[train] Saved trained models to: %s", models)
    LOGGER.info("[train] Exporting habitat maps for prepared training cases...")
    exports = pipeline_av.export_maps(prepared, intra_bundle, peri_bundle, args.k)
    LOGGER.info("[train] Export status=%s", status_counts(exports))
    save_training_metadata(
        args, "train", cohort_root, output_root, cases, rejected, prepared,
        preparation, exports, intra_bundle, peri_bundle, k_selection
    )
    LOGGER.info("[train] Metadata written: %s", output_root / "run_metadata_av.json")
    LOGGER.info("[train] Finished in %s", format_duration(time.perf_counter() - started))
    return intra_bundle, peri_bundle, {"cases": cases, "rejected": rejected, "exports": exports}


def apply_models_to_cohort(
    args: argparse.Namespace,
    cohort_key: str,
    cohort_root: Path,
    output_root: Path,
    train_output: Path,
    intra_bundle: dict[str, Any],
    peri_bundle: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    log_stage(f"[{cohort_key}] Apply trained habitat models")
    LOGGER.info("[%s] Input root: %s", cohort_key, cohort_root)
    LOGGER.info("[%s] Output root: %s", cohort_key, output_root)
    cohort_args = pipeline_args(args, cohort_root, output_root)
    existing = load_existing_apply_outputs(cohort_key, output_root)
    if existing is not None:
        LOGGER.info("[%s] Resume finished in %s", cohort_key, format_duration(time.perf_counter() - started))
        return existing
    inventory_rows, rejected = load_inventory(output_root)
    if inventory_rows:
        LOGGER.info(
            "[%s] Reusing existing case inventory: %s",
            cohort_key,
            output_root / "case_inventory_av.json",
        )
        cases = av_cases_from_inventory(inventory_rows)
    else:
        LOGGER.info("[%s] Scanning paired A/V cases recursively...", cohort_key)
        cases, rejected = pipeline_av.discover_cases(cohort_root, cohort_args)
    if not cases:
        LOGGER.warning("No paired A/V cases found in %s: %s", cohort_key, cohort_root)
        write_inventory(output_root, cases, rejected)
        return {"cases": cases, "rejected": rejected, "exports": []}
    LOGGER.info("%s: discovered %d cases; rejected %d", cohort_key, len(cases), len(rejected))
    if not inventory_rows:
        write_inventory(output_root, cases, rejected)
    LOGGER.info(
        "[%s] Preparing cases with frozen training model settings: registration, mask alignment, ROI sampling...",
        cohort_key,
    )
    prepared, _intra_samples, _peri_samples, preparation = pipeline_av.prepare_cases(cases, cohort_args)
    LOGGER.info(
        "[%s] Prepared %d/%d cases | preparation status=%s",
        cohort_key,
        len(prepared),
        len(cases),
        status_counts(preparation),
    )
    LOGGER.info("[%s] Exporting habitat maps using training K-Means models...", cohort_key)
    exports = pipeline_av.export_maps(prepared, intra_bundle, peri_bundle, args.k)
    LOGGER.info("[%s] Export status=%s", cohort_key, status_counts(exports))
    save_apply_metadata(
        args, cohort_key, cohort_root, output_root, train_output, cases, rejected,
        prepared, preparation, exports, intra_bundle, peri_bundle
    )
    LOGGER.info("[%s] Metadata written: %s", cohort_key, output_root / "run_metadata_av.json")
    LOGGER.info("[%s] Finished in %s", cohort_key, format_duration(time.perf_counter() - started))
    return {"cases": cases, "rejected": rejected, "exports": exports}


def extract_radiomics_for_cohort(args: argparse.Namespace, habitat_root: Path) -> int:
    started = time.perf_counter()
    cohort_key = habitat_root.name
    log_stage(f"[{cohort_key}] Extract PyRadiomics habitat features")
    radiomics_output = habitat_root / "radiomics_av"
    if radiomics_output.exists() and args.overwrite:
        LOGGER.info(
            "[%s] Existing radiomics output will be reused for checkpoint/resume: %s",
            cohort_key,
            radiomics_output,
        )
    radiomics_args = SimpleNamespace(
        results_root=habitat_root.resolve(),
        output_root=radiomics_output.resolve(),
        minimum_voxels=args.minimum_voxels,
        case_contains=None,
        workers=args.radiomics_workers,
        overwrite=args.overwrite,
    )
    radiomics_output.mkdir(parents=True, exist_ok=True)
    LOGGER.info("[%s] Radiomics output root: %s", cohort_key, radiomics_output)
    extractor = None
    if args.radiomics_workers == 1:
        LOGGER.info("[%s] Initializing PyRadiomics extractor...", cohort_key)
        extractor = radiomics_av.make_extractor(radiomics_args)
    metadata_path = habitat_root / "run_metadata_av.json"
    if not metadata_path.is_file():
        LOGGER.warning("Skipping radiomics because metadata is missing: %s", metadata_path)
        return 1
    with metadata_path.open(encoding="utf-8") as handle:
        clustering_metadata = json.load(handle)
    k = int(clustering_metadata["parameters"]["k"])
    LOGGER.info("[%s] Habitat count from metadata: k=%d", cohort_key, k)
    cases_root = habitat_root / "cases"
    case_dirs = sorted(path.parent for path in cases_root.rglob("quality_control_av.json"))
    if not case_dirs:
        LOGGER.warning("Skipping radiomics because no exported cases were found: %s", cases_root)
        return 1
    LOGGER.info("[%s] Found %d exported cases for radiomics extraction", cohort_key, len(case_dirs))

    wide_path = radiomics_output / "habitat_radiomics_AV_wide.csv"
    qc_path = radiomics_output / "habitat_radiomics_AV_qc.csv"
    radiomics_metadata_path = radiomics_output / "radiomics_AV_metadata.json"
    rows = read_csv_rows(wide_path)
    qc_rows = read_csv_rows(qc_path)
    if radiomics_metadata_path.is_file():
        try:
            case_summary = list(read_json(radiomics_metadata_path).get("cases", []))
        except Exception as exc:
            LOGGER.warning("[%s] Failed to read existing radiomics metadata; rebuilding summary: %s", cohort_key, exc)
            case_summary = []
    else:
        case_summary = []
    processed_case_ids = {str(row.get("case_id")) for row in rows if row.get("case_id")}
    if processed_case_ids:
        LOGGER.info(
            "[%s] Resuming radiomics: %d cases already saved in %s",
            cohort_key,
            len(processed_case_ids),
            wide_path,
        )

    pending = [
        (index, case_dir, case_dir.relative_to(cases_root).as_posix())
        for index, case_dir in enumerate(case_dirs, start=1)
        if case_dir.relative_to(cases_root).as_posix() not in processed_case_ids
    ]
    skipped = len(case_dirs) - len(pending)
    if skipped:
        LOGGER.info("[%s] Skipping %d already saved radiomics cases", cohort_key, skipped)

    if args.radiomics_workers == 1:
        assert extractor is not None
        for index, case_dir, case_id in pending:
            case_started = time.perf_counter()
            LOGGER.info(
                "[%s] Extracting radiomics case %d/%d: %s",
                cohort_key,
                index,
                len(case_dirs),
                case_id,
            )
            try:
                row, qc = radiomics_av.extract_case(case_dir, case_id, extractor, args.minimum_voxels, k)
                rows.append(row)
                qc_rows.extend(qc)
                case_summary.append({"case_id": case_id, "status": "ok"})
                LOGGER.info(
                    "[%s] Case %s done in %s | feature columns=%d | region-phase QC=%s",
                    cohort_key,
                    case_id,
                    format_duration(time.perf_counter() - case_started),
                    max(0, len(row) - 1),
                    status_counts(qc),
                )
            except Exception as exc:
                LOGGER.exception("Radiomics failed for %s: %s", case_id, exc)
                rows.append({"case_id": case_id})
                case_summary.append({"case_id": case_id, "status": "error", "error": str(exc)})
            processed_case_ids.add(case_id)
            write_radiomics_checkpoint(args, radiomics_output, rows, qc_rows, case_summary, k, len(case_dirs))
            LOGGER.info(
                "[%s] Checkpoint saved after case %s | saved_cases=%d/%d",
                cohort_key,
                case_id,
                len(processed_case_ids),
                len(case_dirs),
            )
    elif pending:
        max_workers = min(args.radiomics_workers, len(pending))
        LOGGER.info(
            "[%s] Extracting %d pending cases with %d worker processes",
            cohort_key,
            len(pending),
            max_workers,
        )
        payloads = [(str(case_dir), case_id) for _index, case_dir, case_id in pending]
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=radiomics_av.init_worker,
            initargs=(args.minimum_voxels, k),
        ) as executor:
            futures = {
                executor.submit(radiomics_av.extract_case_worker, payload): case_id
                for payload, (_index, _case_dir, case_id) in zip(payloads, pending)
            }
            for done_index, future in enumerate(as_completed(futures), start=1):
                case_id = futures[future]
                try:
                    _case_id, row, qc, summary = future.result()
                    rows.append(row)
                    qc_rows.extend(qc)
                    case_summary.append(summary)
                    LOGGER.info(
                        "[%s] Finished parallel radiomics case %d/%d: %s status=%s",
                        cohort_key,
                        done_index,
                        len(pending),
                        case_id,
                        summary.get("status"),
                    )
                except Exception as exc:
                    LOGGER.exception("Radiomics worker failed for %s: %s", case_id, exc)
                    rows.append({"case_id": case_id})
                    case_summary.append({"case_id": case_id, "status": "error", "error": str(exc)})
                processed_case_ids.add(case_id)
                write_radiomics_checkpoint(args, radiomics_output, rows, qc_rows, case_summary, k, len(case_dirs))
                LOGGER.info(
                    "[%s] Checkpoint saved after case %s | saved_cases=%d/%d",
                    cohort_key,
                    case_id,
                    len(processed_case_ids),
                    len(case_dirs),
                )

    if rows or qc_rows or case_summary:
        write_radiomics_checkpoint(args, radiomics_output, rows, qc_rows, case_summary, k, len(case_dirs))
    failures = sum(item.get("status") == "error" for item in case_summary)
    LOGGER.info(
        "[%s] Radiomics complete in %s | cases=%d success=%d failures=%d",
        cohort_key,
        format_duration(time.perf_counter() - started),
        len(case_dirs),
        len(case_dirs) - failures,
        failures,
    )
    LOGGER.info("[%s] Wide feature table: %s", cohort_key, radiomics_output / "habitat_radiomics_AV_wide.csv")
    LOGGER.info("[%s] QC table: %s", cohort_key, radiomics_output / "habitat_radiomics_AV_qc.csv")
    return 0 if failures == 0 else 2


def main() -> int:
    total_started = time.perf_counter()
    args = parse_args()
    args.k = pipeline_av.parse_k_value(args.k)
    args.data_root = args.data_root.resolve()
    args.output_root = args.output_root.resolve()
    if not args.data_root.is_dir():
        raise RuntimeError(f"Data root does not exist: {args.data_root}")
    validate_output_dir(args.output_root, args.overwrite)
    setup_logging(args.output_root)
    log_stage("A/V habitat radiomics pipeline started")
    LOGGER.info("Data root: %s", args.data_root)
    LOGGER.info("Output root: %s", args.output_root)
    LOGGER.info(
        "Parameters: k=%s, peri_mm=%g, samples_per_case=%d, registration=%s, mask_alignment=%s, mask_pattern=%s",
        args.k,
        args.peri_mm,
        args.samples_per_case,
        args.registration,
        args.mask_alignment,
        args.mask_pattern,
    )
    LOGGER.info("Radiomics extraction: %s", "disabled" if args.skip_radiomics else "enabled")
    if args.peri_mm <= 0 or args.samples_per_case <= 0:
        raise RuntimeError("peri-mm and samples-per-case must be positive")
    if args.k_min < 2 or args.k_max < args.k_min:
        raise RuntimeError("--k-min must be >=2 and --k-max must be >= --k-min")
    if args.elbow_sample_limit <= 0:
        raise RuntimeError("--elbow-sample-limit must be positive")
    if args.minimum_voxels <= 0:
        raise RuntimeError("minimum-voxels must be positive")
    if args.radiomics_workers <= 0:
        raise RuntimeError("--radiomics-workers must be positive")
    if not 0 < args.registration_sampling <= 1:
        raise RuntimeError("--registration-sampling must be in (0,1]")

    roots = cohort_roots(args)
    missing = [(folder, root) for _key, folder, root in roots if not root.is_dir()]
    if missing:
        details = "; ".join(f"{folder}: {root}" for folder, root in missing)
        raise RuntimeError(f"Missing cohort folder(s): {details}")
    for cohort_key, folder, root in roots:
        LOGGER.info("Cohort configured: %s | folder=%s | root=%s", cohort_key, folder, root)

    outputs = {key: args.output_root / key for key, _folder, _root in roots}
    for path in outputs.values():
        validate_output_dir(path, args.overwrite)
        LOGGER.info("Cohort output directory ready: %s", path)

    train_root = roots[0][2]
    train_output = outputs["train"]
    intra_bundle, peri_bundle, summary = fit_training_cohort(args, train_root, train_output)
    all_summary: dict[str, Any] = {"train": summary}

    for cohort_key, _folder, cohort_root in roots[1:]:
        all_summary[cohort_key] = apply_models_to_cohort(
            args,
            cohort_key,
            cohort_root,
            outputs[cohort_key],
            train_output,
            intra_bundle,
            peri_bundle,
        )

    radiomics_status: dict[str, int] = {}
    if not args.skip_radiomics:
        for cohort_key, _folder, _cohort_root in roots:
            LOGGER.info("Starting radiomics extraction for %s", cohort_key)
            radiomics_status[cohort_key] = extract_radiomics_for_cohort(args, outputs[cohort_key])

    manifest = {
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "cohorts": {
            key: {
                "input_folder": folder,
                "input_root": str(root),
                "habitat_output": str(outputs[key]),
                "radiomics_output": str(outputs[key] / "radiomics_av"),
            }
            for key, folder, root in roots
        },
        "radiomics_status": radiomics_status,
        "summary": {
            key: {
                "discovered_cases": len(value["cases"]),
                "rejected_cases": len(value["rejected"]),
                "export_failures": sum(item.get("status") == "error" for item in value["exports"]),
            }
            for key, value in all_summary.items()
        },
    }
    with (args.output_root / "four_cohorts_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2, default=str)
    LOGGER.info("Manifest written: %s", args.output_root / "four_cohorts_manifest.json")
    for cohort_key, summary_row in manifest["summary"].items():
        LOGGER.info(
            "Summary [%s]: discovered=%d rejected=%d export_failures=%d radiomics_status=%s",
            cohort_key,
            summary_row["discovered_cases"],
            summary_row["rejected_cases"],
            summary_row["export_failures"],
            radiomics_status.get(cohort_key, "skipped"),
        )

    failures = sum(item["export_failures"] for item in manifest["summary"].values())
    radiomics_failures = sum(status != 0 for status in radiomics_status.values())
    LOGGER.info(
        "Complete in %s: %d export failures, %d radiomics cohorts with failures",
        format_duration(time.perf_counter() - total_started),
        failures,
        radiomics_failures,
    )
    return 0 if failures == 0 and radiomics_failures == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        logging.exception("Fatal error: %s", error)
        raise SystemExit(1)
