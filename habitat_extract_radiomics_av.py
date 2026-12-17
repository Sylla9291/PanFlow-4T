#!/usr/bin/env python3
"""Extract patient-level PyRadiomics features from fused A/V habitats.

The input is the output directory produced by ``habitat_pipeline_av.py``.
For every case, features are extracted from every intratumoral and
peritumoral habitat on both the registered arterial image and venous image.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor


LOGGER = logging.getLogger("habitat_extract_radiomics_av")
WORKER_EXTRACTOR: featureextractor.RadiomicsFeatureExtractor | None = None
WORKER_MINIMUM_VOXELS = 10
WORKER_K = 0
REGIONS = {
    "intra": "intratumoral_AV_habitat_map.nii.gz",
    "peri": "peritumoral_AV_habitat_map.nii.gz",
}
PHASES = {"A": "A_registered_to_V.nii.gz", "V": "V_image.nii.gz"}
IMAGE_TYPES = ("Original", "LoG", "Wavelet", "Square", "Exponential", "Gradient", "SquareRoot", "LBP2D")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract radiomics from A/V habitat maps.")
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--minimum-voxels", type=int, default=10)
    parser.add_argument("--case-contains", default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for case-level parallel extraction.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_root / "radiomics_av.log", encoding="utf-8"),
        ],
    )


def geometry_matches(a: sitk.Image, b: sitk.Image, atol: float = 1e-5) -> bool:
    return (
        a.GetDimension() == b.GetDimension()
        and a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=atol, rtol=0)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=atol, rtol=0)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=atol, rtol=0)
    )


def make_extractor(args: argparse.Namespace) -> featureextractor.RadiomicsFeatureExtractor:
    settings: dict[str, Any] = {
        "binWidth": 25,
        "sigma": [3, 5],
        # PyRadiomics' parameter name is case-sensitive and must be lowercase.
        "interpolator": sitk.sitkBSpline,
        "resampledPixelSpacing": [1, 1, 1],
        "voxelArrayShift": 1000,
        "normalize": True,
        "normalizeScale": 100,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(
        **settings, geometryTolerance=1e-4
    )
    print("Extraction parameters:\n\t", extractor.settings)
    LOGGER.info("Extraction parameters: %s", extractor.settings)
    for image_type in IMAGE_TYPES[1:]:  # Original is enabled by default.
        extractor.enableImageTypeByName(image_type)
    extractor.enableAllFeatures()
    extractor.enableFeaturesByName(
        firstorder=[
            "Energy", "TotalEnergy", "Entropy", "Minimum", "10Percentile",
            "90Percentile", "Maximum", "Mean", "Median", "InterquartileRange",
            "Range", "MeanAbsoluteDeviation", "RobustMeanAbsoluteDeviation",
            "RootMeanSquared", "StandardDeviation", "Skewness", "Kurtosis",
            "Variance", "Uniformity",
        ],
        shape=[
            "VoxelVolume", "MeshVolume", "SurfaceArea", "SurfaceVolumeRatio",
            "Compactness1", "Compactness2", "Sphericity",
            "SphericalDisproportion", "Maximum3DDiameter",
            "Maximum2DDiameterSlice", "Maximum2DDiameterColumn",
            "Maximum2DDiameterRow", "MajorAxisLength", "MinorAxisLength",
            "LeastAxisLength", "Elongation", "Flatness",
        ],
    )
    return extractor


def init_worker(minimum_voxels: int, k: int) -> None:
    """Initialize a PyRadiomics extractor inside each worker process."""
    global WORKER_EXTRACTOR, WORKER_MINIMUM_VOXELS, WORKER_K
    logging.basicConfig(level=logging.WARNING)
    WORKER_MINIMUM_VOXELS = minimum_voxels
    WORKER_K = k
    WORKER_EXTRACTOR = make_extractor(argparse.Namespace())


def extract_case_worker(
    payload: tuple[str, str],
) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Process-pool wrapper for one case.

    The extractor is intentionally created in ``init_worker`` because
    RadiomicsFeatureExtractor/SimpleITK objects are not reliable to pickle on
    Windows.
    """
    case_dir_text, case_id = payload
    if WORKER_EXTRACTOR is None:
        raise RuntimeError("Worker extractor was not initialized")
    try:
        row, qc = extract_case(
            Path(case_dir_text),
            case_id,
            WORKER_EXTRACTOR,
            WORKER_MINIMUM_VOXELS,
            WORKER_K,
        )
        return case_id, row, qc, {"case_id": case_id, "status": "ok", "pid": os.getpid()}
    except Exception as exc:
        return (
            case_id,
            {"case_id": case_id},
            [],
            {"case_id": case_id, "status": "error", "error": str(exc), "pid": os.getpid()},
        )


def scalar(value: Any) -> float | int | str | None:
    if isinstance(value, np.ndarray):
        if value.size != 1:
            return None
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float, str)):
        return value
    return None


def write_csv(path: Path, rows: list[dict[str, Any]], first_columns: list[str]) -> None:
    other = sorted({key for row in rows for key in row if key not in first_columns})
    fields = first_columns + other
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_case(
    case_dir: Path,
    case_id: str,
    extractor: featureextractor.RadiomicsFeatureExtractor,
    minimum_voxels: int,
    k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    images = {phase: sitk.ReadImage(str(case_dir / name), sitk.sitkFloat32) for phase, name in PHASES.items()}
    maps = {region: sitk.ReadImage(str(case_dir / name), sitk.sitkUInt16) for region, name in REGIONS.items()}
    reference = images["V"]
    for name, image in {**images, **maps}.items():
        if not geometry_matches(image, reference):
            raise RuntimeError(f"Geometry mismatch between V and {name}")

    row: dict[str, Any] = {"case_id": case_id}
    qc: list[dict[str, Any]] = []
    voxel_volume = float(np.prod(reference.GetSpacing()))
    for region, label_image in maps.items():
        labels = sitk.GetArrayFromImage(label_image)
        positive = labels > 0
        region_voxels = int(np.count_nonzero(positive))
        unexpected = sorted(int(item) for item in np.unique(labels) if item < 0 or item > k)
        if unexpected:
            raise RuntimeError(f"{region} map contains labels outside 0..{k}: {unexpected}")
        for label in range(1, k + 1):
            habitat = f"h{label}"
            mask_array = labels == label
            voxels = int(np.count_nonzero(mask_array))
            prefix = f"{region}_{habitat}"
            row[f"{prefix}_burden_voxel_count"] = voxels
            row[f"{prefix}_burden_volume_mm3"] = voxels * voxel_volume
            row[f"{prefix}_burden_fraction"] = voxels / region_voxels if region_voxels else math.nan
            mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
            mask.CopyInformation(reference)
            for phase, image in images.items():
                item = {"case_id": case_id, "region": region, "habitat": habitat, "phase": phase, "voxels": voxels}
                if voxels < minimum_voxels:
                    item.update(status="skipped", error=f"fewer than {minimum_voxels} voxels")
                    qc.append(item)
                    continue
                try:
                    result = extractor.execute(image, mask, label=1)
                    count = 0
                    for key, value in result.items():
                        if key.startswith("diagnostics_"):
                            continue
                        converted = scalar(value)
                        if converted is not None:
                            row[f"{prefix}_{phase}_{key}"] = converted
                            count += 1
                    item.update(status="ok", feature_count=count)
                except Exception as exc:
                    LOGGER.warning("%s %s %s %s failed: %s", case_id, region, habitat, phase, exc)
                    item.update(status="error", error=str(exc))
                qc.append(item)
    return row, qc


def main() -> int:
    args = parse_args()
    args.results_root = args.results_root.resolve()
    args.output_root = (args.output_root or args.results_root / "radiomics_av").resolve()
    if args.minimum_voxels <= 0:
        raise RuntimeError("Minimum voxels must be positive")
    if args.workers <= 0:
        raise RuntimeError("--workers must be positive")
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output directory is not empty: {args.output_root}; use --overwrite")
    setup_logging(args.output_root)
    extractor = make_extractor(args) if args.workers == 1 else None
    metadata_path = args.results_root / "run_metadata_av.json"
    if not metadata_path.is_file():
        raise RuntimeError(f"Missing clustering metadata: {metadata_path}")
    with metadata_path.open(encoding="utf-8") as handle:
        clustering_metadata = json.load(handle)
    k = int(clustering_metadata["parameters"]["k"])
    if k < 1:
        raise RuntimeError(f"Invalid habitat count in metadata: {k}")
    cases_root = args.results_root / "cases"
    case_dirs = sorted(path.parent for path in cases_root.rglob("quality_control_av.json"))
    if args.case_contains:
        needle = args.case_contains.casefold()
        case_dirs = [path for path in case_dirs if needle in path.relative_to(cases_root).as_posix().casefold()]
    if not case_dirs:
        raise RuntimeError(f"No A/V habitat cases found under {cases_root}")

    rows_by_case: dict[str, dict[str, Any]] = {}
    qc_by_case: dict[str, list[dict[str, Any]]] = {}
    summary_by_case: dict[str, dict[str, Any]] = {}
    case_tasks = [
        (case_dir, case_dir.relative_to(cases_root).as_posix())
        for case_dir in case_dirs
    ]
    if args.workers == 1:
        assert extractor is not None
        for index, (case_dir, case_id) in enumerate(case_tasks, start=1):
            LOGGER.info("Extracting case %d/%d: %s", index, len(case_tasks), case_id)
            try:
                row, qc = extract_case(case_dir, case_id, extractor, args.minimum_voxels, k)
                rows_by_case[case_id] = row
                qc_by_case[case_id] = qc
                summary_by_case[case_id] = {"case_id": case_id, "status": "ok"}
            except Exception as exc:
                LOGGER.exception("Case %s failed: %s", case_id, exc)
                rows_by_case[case_id] = {"case_id": case_id}
                qc_by_case[case_id] = []
                summary_by_case[case_id] = {"case_id": case_id, "status": "error", "error": str(exc)}
    else:
        max_workers = min(args.workers, len(case_tasks))
        LOGGER.info("Extracting %d cases with %d worker processes", len(case_tasks), max_workers)
        payloads = [(str(case_dir), case_id) for case_dir, case_id in case_tasks]
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=init_worker,
            initargs=(args.minimum_voxels, k),
        ) as executor:
            futures = {executor.submit(extract_case_worker, payload): payload[1] for payload in payloads}
            for index, future in enumerate(as_completed(futures), start=1):
                case_id = futures[future]
                try:
                    _case_id, row, qc, summary = future.result()
                    rows_by_case[case_id] = row
                    qc_by_case[case_id] = qc
                    summary_by_case[case_id] = summary
                    LOGGER.info(
                        "Finished case %d/%d: %s status=%s",
                        index,
                        len(case_tasks),
                        case_id,
                        summary.get("status"),
                    )
                except Exception as exc:
                    LOGGER.exception("Case %s failed in worker: %s", case_id, exc)
                    rows_by_case[case_id] = {"case_id": case_id}
                    qc_by_case[case_id] = []
                    summary_by_case[case_id] = {"case_id": case_id, "status": "error", "error": str(exc)}

    ordered_case_ids = [case_id for _case_dir, case_id in case_tasks]
    rows = [rows_by_case[case_id] for case_id in ordered_case_ids]
    qc_rows = [item for case_id in ordered_case_ids for item in qc_by_case.get(case_id, [])]
    case_summary = [summary_by_case[case_id] for case_id in ordered_case_ids]

    write_csv(args.output_root / "habitat_radiomics_AV_wide.csv", rows, ["case_id"])
    write_csv(
        args.output_root / "habitat_radiomics_AV_qc.csv",
        qc_rows,
        ["case_id", "region", "habitat", "phase", "status", "voxels", "feature_count", "error"],
    )
    metadata = {
        "pipeline": "A/V habitat PyRadiomics feature extraction",
        "feature_classes": "all",
        "image_types": list(IMAGE_TYPES),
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
            "workers": args.workers,
        },
        "n_cases": len(case_dirs),
        "habitat_count": k,
        "n_success": sum(item["status"] == "ok" for item in case_summary),
        "cases": case_summary,
    }
    with (args.output_root / "radiomics_AV_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    failures = sum(item["status"] == "error" for item in case_summary)
    LOGGER.info("Complete: %d cases, %d case failures", len(case_dirs), failures)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        logging.exception("Fatal error: %s", error)
        raise SystemExit(1)
