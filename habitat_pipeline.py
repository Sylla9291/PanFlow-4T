#!/usr/bin/env python3
"""Train CT K-Means habitat models and export patient-level habitat maps.

Expected case layout: a directory contains one DICOM series and one NIfTI
mask (.nii or .nii.gz). Case directories are discovered recursively.

The script fits two independent models using training cases only:
  1. intratumoral CT intensity habitats;
  2. external peritumoral shell CT intensity habitats.

It then applies the frozen scaler/model/label mapping to every training case
and writes maps in the original DICOM physical space.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import SimpleITK as sitk
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import calinski_harabasz_score
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger("habitat_pipeline")


@dataclass(frozen=True)
class Case:
    case_id: str
    case_dir: str
    mask_path: str
    series_id: str
    dicom_files: tuple[str, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit intratumoral/peritumoral CT habitat models and export maps."
    )
    parser.add_argument("--train-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--k", type=int, default=5, help="Number of habitats.")
    parser.add_argument("--peri-mm", type=float, default=3.0)
    parser.add_argument(
        "--mask-pattern",
        default="*.nii*",
        help="Mask glob inside each case directory (default: *.nii*).",
    )
    parser.add_argument(
        "--case-dir-name",
        default=None,
        help=(
            "Optional exact case-directory basename filter, e.g. V. Matching is "
            "case-insensitive. Use this to avoid mixing arterial and venous series."
        ),
    )
    parser.add_argument(
        "--series-policy",
        choices=("error", "largest"),
        default="largest",
        help="How to handle multiple DICOM series in one case directory.",
    )
    parser.add_argument(
        "--mask-alignment",
        choices=("physical", "index", "auto"),
        default="physical",
        help=(
            "Mask alignment strategy: physical uses NIfTI/DICOM geometry; "
            "index ignores NIfTI geometry and requires identical voxel-grid size; "
            "auto falls back to index only when physical alignment is empty."
        ),
    )
    parser.add_argument(
        "--samples-per-case",
        type=int,
        default=20000,
        help="Maximum sampled voxels per case and region for model fitting.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--algorithm",
        choices=("minibatch", "kmeans"),
        default="minibatch",
    )
    parser.add_argument("--n-init", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument(
        "--peri-min-hu",
        type=float,
        default=None,
        help="Optional lower HU threshold for the peritumoral shell.",
    )
    parser.add_argument(
        "--peri-max-hu",
        type=float,
        default=None,
        help="Optional upper HU threshold for the peritumoral shell.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into a non-empty output directory.",
    )
    return parser.parse_args()


def setup_logging(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    handlers.append(logging.FileHandler(output_root / "habitat_pipeline.log", encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=handlers,
    )


def validate_output_directory(output_root: Path, overwrite: bool) -> None:
    if output_root.exists() and any(output_root.iterdir()) and not overwrite:
        raise RuntimeError(
            f"Output directory is not empty: {output_root}. Use --overwrite to continue."
        )


def mask_candidates(case_dir: Path, pattern: str) -> list[Path]:
    return sorted(
        p for p in case_dir.glob(pattern) if p.is_file() and p.name.lower().endswith((".nii", ".nii.gz"))
    )


def choose_series(
    case_dir: Path, series_ids: Iterable[str], policy: str
) -> tuple[str, tuple[str, ...]]:
    series: list[tuple[str, tuple[str, ...]]] = []
    for series_id in series_ids:
        files = tuple(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(case_dir), series_id))
        if files:
            series.append((series_id, files))
    if not series:
        raise RuntimeError("No readable DICOM series")
    if len(series) > 1 and policy == "error":
        details = ", ".join(f"{uid} ({len(files)} slices)" for uid, files in series)
        raise RuntimeError(f"Multiple DICOM series found: {details}")
    series.sort(key=lambda item: (-len(item[1]), item[0]))
    if len(series) > 1:
        LOGGER.warning(
            "%s contains %d series; selecting largest series %s (%d files)",
            case_dir,
            len(series),
            series[0][0],
            len(series[0][1]),
        )
    return series[0]


def discover_cases(
    train_root: Path,
    mask_pattern: str,
    series_policy: str,
    case_dir_name: str | None,
) -> tuple[list[Case], list[dict[str, str]]]:
    cases: list[Case] = []
    rejected: list[dict[str, str]] = []
    for current, dirs, _files in os.walk(train_root):
        dirs.sort()
        case_dir = Path(current)
        if case_dir_name is not None and case_dir.name.casefold() != case_dir_name.casefold():
            continue
        masks = mask_candidates(case_dir, mask_pattern)
        if not masks:
            continue
        relative = case_dir.relative_to(train_root)
        case_id = relative.as_posix() if relative.parts else case_dir.name
        try:
            if len(masks) != 1:
                raise RuntimeError(f"Expected exactly one mask, found {len(masks)}: {masks}")
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(case_dir)) or ()
            series_id, files = choose_series(case_dir, series_ids, series_policy)
            cases.append(
                Case(
                    case_id=case_id,
                    case_dir=str(case_dir.resolve()),
                    mask_path=str(masks[0].resolve()),
                    series_id=series_id,
                    dicom_files=files,
                )
            )
        except Exception as exc:  # keep inventorying other cases
            rejected.append({"case_id": case_id, "case_dir": str(case_dir), "reason": str(exc)})
    cases.sort(key=lambda case: case.case_id)
    return cases, rejected


def read_dicom(case: Case) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(list(case.dicom_files))
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    image = reader.Execute()
    if image.GetDimension() != 3:
        raise RuntimeError(f"DICOM image is not 3D: dimension={image.GetDimension()}")
    return sitk.Cast(image, sitk.sitkFloat32)


def geometry_dict(image: sitk.Image) -> dict[str, Any]:
    return {
        "size_xyz": list(image.GetSize()),
        "spacing_xyz_mm": list(image.GetSpacing()),
        "origin_xyz": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
    }


def geometry_matches(a: sitk.Image, b: sitk.Image, atol: float = 1e-5) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=atol, rtol=0)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=atol, rtol=0)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=atol, rtol=0)
    )


def physical_bounds(image: sitk.Image) -> dict[str, list[float]]:
    size = image.GetSize()
    corners = []
    for x in (0, max(0, size[0] - 1)):
        for y in (0, max(0, size[1] - 1)):
            for z in (0, max(0, size[2] - 1)):
                corners.append(image.TransformIndexToPhysicalPoint((x, y, z)))
    points = np.asarray(corners, dtype=float)
    return {
        "axis_aligned_min_xyz": points.min(axis=0).round(4).tolist(),
        "axis_aligned_max_xyz": points.max(axis=0).round(4).tolist(),
    }


def mask_alignment_diagnostics(source: sitk.Image, reference: sitk.Image) -> dict[str, Any]:
    return {
        "mask_geometry": geometry_dict(source),
        "mask_physical_bounds": physical_bounds(source),
        "dicom_geometry": geometry_dict(reference),
        "dicom_physical_bounds": physical_bounds(reference),
        "same_size": source.GetSize() == reference.GetSize(),
    }


def align_mask_by_index(source: sitk.Image, reference: sitk.Image) -> sitk.Image:
    if source.GetSize() != reference.GetSize():
        raise RuntimeError(
            "Index alignment requires identical SimpleITK size (x,y,z), "
            f"but mask={source.GetSize()} and DICOM={reference.GetSize()}"
        )
    aligned = sitk.Image(source)
    aligned.CopyInformation(reference)
    return sitk.Cast(aligned, sitk.sitkUInt8)


def read_and_align_mask(
    mask_path: str, reference: sitk.Image, alignment: str
) -> tuple[sitk.Image, str, dict[str, Any]]:
    source = sitk.ReadImage(mask_path)
    if source.GetDimension() != 3:
        raise RuntimeError(f"Mask is not 3D: dimension={source.GetDimension()}")
    source = sitk.Cast(source > 0, sitk.sitkUInt8)
    diagnostics = mask_alignment_diagnostics(source, reference)
    source_voxels = int(sitk.GetArrayViewFromImage(source).sum())
    diagnostics["source_nonzero_voxels"] = source_voxels
    if source_voxels == 0:
        raise RuntimeError(f"Source NIfTI mask is empty; diagnostics={json.dumps(diagnostics)}")

    if alignment == "index":
        aligned = align_mask_by_index(source, reference)
        return aligned, "index", diagnostics

    if geometry_matches(source, reference):
        aligned = source
        method = "physical_geometry_already_matched"
    else:
        aligned = sitk.Resample(
            source,
            reference,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )
        method = "physical_resample"

    aligned_voxels = int(sitk.GetArrayViewFromImage(aligned).sum())
    diagnostics["physical_alignment_nonzero_voxels"] = aligned_voxels
    if aligned_voxels == 0 and alignment == "auto" and source.GetSize() == reference.GetSize():
        LOGGER.warning(
            "Physical alignment produced an empty mask for %s; falling back to index "
            "alignment because grid sizes match. Visual verification is mandatory.",
            mask_path,
        )
        aligned = align_mask_by_index(source, reference)
        method = "index_fallback_after_empty_physical_alignment"
    return aligned, method, diagnostics


def make_peritumoral_mask(mask: sitk.Image, peri_mm: float) -> sitk.Image:
    distance = sitk.SignedMaurerDistanceMap(
        mask,
        insideIsPositive=False,
        squaredDistance=False,
        useImageSpacing=True,
    )
    return sitk.Cast((distance > 0.0) & (distance <= peri_mm), sitk.sitkUInt8)


def apply_peritumoral_hu_filter(
    region: np.ndarray,
    ct_array: np.ndarray,
    minimum: float | None,
    maximum: float | None,
) -> np.ndarray:
    result = region.copy()
    if minimum is not None:
        result &= ct_array >= minimum
    if maximum is not None:
        result &= ct_array <= maximum
    return result


def load_case_arrays(
    case: Case,
    peri_mm: float,
    peri_min_hu: float | None,
    peri_max_hu: float | None,
    mask_alignment: str,
) -> tuple[
    sitk.Image,
    sitk.Image,
    sitk.Image,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    str,
    dict[str, Any],
]:
    ct_image = read_dicom(case)
    mask_image, alignment_method, alignment_diagnostics = read_and_align_mask(
        case.mask_path, ct_image, mask_alignment
    )
    peri_image = make_peritumoral_mask(mask_image, peri_mm)
    ct = sitk.GetArrayFromImage(ct_image).astype(np.float32, copy=False)
    intra = sitk.GetArrayFromImage(mask_image).astype(bool, copy=False)
    peri = sitk.GetArrayFromImage(peri_image).astype(bool, copy=False)
    peri = apply_peritumoral_hu_filter(peri, ct, peri_min_hu, peri_max_hu)
    if ct.shape != intra.shape or ct.shape != peri.shape:
        raise RuntimeError(f"Array shape mismatch: CT={ct.shape}, mask={intra.shape}, peri={peri.shape}")
    if not np.isfinite(ct[intra]).all() or not np.isfinite(ct[peri]).all():
        raise RuntimeError("ROI contains NaN or infinite CT values")
    if not intra.any():
        raise RuntimeError(
            "Aligned intratumoral mask is empty. The NIfTI and DICOM physical "
            "coordinates probably do not overlap. If visual inspection confirms "
            "voxel-index correspondence and sizes match, rerun with "
            f"--mask-alignment index. diagnostics={json.dumps(alignment_diagnostics)}"
        )
    if not peri.any():
        raise RuntimeError("Peritumoral mask is empty after filtering")
    return (
        ct_image,
        mask_image,
        peri_image,
        ct,
        intra,
        peri,
        alignment_method,
        alignment_diagnostics,
    )


def balanced_sample(values: np.ndarray, maximum: int, rng: np.random.Generator) -> np.ndarray:
    values = values.reshape(-1)
    if values.size > maximum:
        indices = rng.choice(values.size, size=maximum, replace=False)
        values = values[indices]
    return values.reshape(-1, 1).astype(np.float32, copy=False)


def collect_training_samples(cases: list[Case], args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    intra_samples: list[np.ndarray] = []
    peri_samples: list[np.ndarray] = []
    usable: list[dict[str, Any]] = []
    seed_sequence = np.random.SeedSequence(args.random_state)
    child_seeds = seed_sequence.spawn(len(cases))
    for index, (case, child_seed) in enumerate(zip(cases, child_seeds), start=1):
        LOGGER.info("Sampling case %d/%d: %s", index, len(cases), case.case_id)
        try:
            ct_image, _mask, _peri_image, ct, intra, peri, alignment_method, diagnostics = load_case_arrays(
                case,
                args.peri_mm,
                args.peri_min_hu,
                args.peri_max_hu,
                args.mask_alignment,
            )
            rng = np.random.default_rng(child_seed)
            intra_samples.append(balanced_sample(ct[intra], args.samples_per_case, rng))
            peri_samples.append(balanced_sample(ct[peri], args.samples_per_case, rng))
            usable.append(
                {
                    "case_id": case.case_id,
                    "intra_voxels": int(intra.sum()),
                    "peri_voxels": int(peri.sum()),
                    "mask_alignment_method": alignment_method,
                    "mask_alignment_diagnostics": diagnostics,
                    "geometry": geometry_dict(ct_image),
                }
            )
        except Exception as exc:
            LOGGER.exception("Skipping unusable case %s: %s", case.case_id, exc)
            usable.append({"case_id": case.case_id, "error": str(exc)})
    if not intra_samples or not peri_samples:
        raise RuntimeError("No usable training voxel samples were collected")
    return np.concatenate(intra_samples), np.concatenate(peri_samples), usable


def fit_region_model(samples: np.ndarray, args: argparse.Namespace, region: str) -> dict[str, Any]:
    if samples.shape[0] < args.k:
        raise RuntimeError(f"{region}: only {samples.shape[0]} samples for k={args.k}")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(samples)
    if args.algorithm == "minibatch":
        estimator: Any = MiniBatchKMeans(
            n_clusters=args.k,
            n_init=args.n_init,
            batch_size=args.batch_size,
            random_state=args.random_state,
        )
    else:
        estimator = KMeans(
            n_clusters=args.k,
            n_init=args.n_init,
            random_state=args.random_state,
        )
    raw_labels = estimator.fit_predict(scaled)
    centers_original = scaler.inverse_transform(estimator.cluster_centers_)
    order = np.argsort(centers_original[:, 0])
    label_mapping = np.empty(args.k, dtype=np.uint8)
    for ordered_index, raw_label in enumerate(order, start=1):
        label_mapping[raw_label] = ordered_index
    ch_score = None
    # Exact CH on a very large sample is expensive; cap deterministically.
    if args.k > 1:
        limit = min(100000, scaled.shape[0])
        ch_score = float(calinski_harabasz_score(scaled[:limit], raw_labels[:limit]))
    LOGGER.info(
        "%s model fitted: n=%d, centers(HU)=%s",
        region,
        samples.shape[0],
        np.round(centers_original[:, 0], 3).tolist(),
    )
    return {
        "region": region,
        "feature_names": ["ct_intensity_hu"],
        "scaler": scaler,
        "model": estimator,
        "raw_centers_standardized": estimator.cluster_centers_,
        "raw_centers_original": centers_original,
        "ordered_raw_labels": order,
        "raw_to_habitat_label": label_mapping,
        "calinski_harabasz_sample": ch_score,
    }


def predict_map(ct: np.ndarray, region: np.ndarray, bundle: dict[str, Any]) -> np.ndarray:
    values = ct[region].reshape(-1, 1)
    scaled = bundle["scaler"].transform(values)
    raw_labels = bundle["model"].predict(scaled)
    mapped = bundle["raw_to_habitat_label"][raw_labels]
    result = np.zeros(ct.shape, dtype=np.uint8)
    result[region] = mapped
    return result


def array_to_reference_image(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image


def safe_case_output_dir(output_root: Path, case: Case) -> Path:
    relative_parts = Path(case.case_id).parts
    if any(part in ("", ".", "..") for part in relative_parts):
        raise RuntimeError(f"Unsafe case id: {case.case_id}")
    target = (output_root / "cases" / Path(*relative_parts)).resolve()
    cases_root = (output_root / "cases").resolve()
    if target != cases_root and cases_root not in target.parents:
        raise RuntimeError(f"Unsafe output path: {target}")
    return target


def label_statistics(habitat_map: np.ndarray, k: int) -> dict[str, int]:
    return {f"h{label}": int(np.count_nonzero(habitat_map == label)) for label in range(1, k + 1)}


def export_cases(
    cases: list[Case],
    usable_ids: set[str],
    intra_bundle: dict[str, Any],
    peri_bundle: dict[str, Any],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    selected = [case for case in cases if case.case_id in usable_ids]
    for index, case in enumerate(selected, start=1):
        LOGGER.info("Exporting case %d/%d: %s", index, len(selected), case.case_id)
        report: dict[str, Any] = {"case_id": case.case_id}
        try:
            ct_image, mask_image, peri_image, ct, intra, peri, alignment_method, diagnostics = load_case_arrays(
                case,
                args.peri_mm,
                args.peri_min_hu,
                args.peri_max_hu,
                args.mask_alignment,
            )
            intra_map = predict_map(ct, intra, intra_bundle)
            peri_map = predict_map(ct, peri, peri_bundle)
            case_output = safe_case_output_dir(args.output_root, case)
            case_output.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(mask_image, str(case_output / "tumor_mask_aligned.nii.gz"), True)
            sitk.WriteImage(
                array_to_reference_image(peri.astype(np.uint8), ct_image),
                str(case_output / f"peritumoral_{args.peri_mm:g}mm_mask.nii.gz"),
                True,
            )
            sitk.WriteImage(
                array_to_reference_image(intra_map, ct_image),
                str(case_output / "intratumoral_habitat_map.nii.gz"),
                True,
            )
            sitk.WriteImage(
                array_to_reference_image(peri_map, ct_image),
                str(case_output / "peritumoral_habitat_map.nii.gz"),
                True,
            )
            report.update(
                {
                    "status": "ok",
                    "source_directory": case.case_dir,
                    "source_mask": case.mask_path,
                    "series_id": case.series_id,
                    "dicom_file_count": len(case.dicom_files),
                    "mask_alignment_method": alignment_method,
                    "mask_alignment_diagnostics": diagnostics,
                    "geometry": geometry_dict(ct_image),
                    "intratumoral_voxels": int(intra.sum()),
                    "peritumoral_voxels": int(peri.sum()),
                    "intratumoral_habitat_voxels": label_statistics(intra_map, args.k),
                    "peritumoral_habitat_voxels": label_statistics(peri_map, args.k),
                }
            )
            with (case_output / "quality_control.json").open("w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            LOGGER.exception("Failed to export %s: %s", case.case_id, exc)
            report.update({"status": "error", "error": str(exc)})
        reports.append(report)
    return reports


def json_safe_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    centers = np.asarray(bundle["raw_centers_original"])[:, 0]
    mapping = np.asarray(bundle["raw_to_habitat_label"])
    return {
        "region": bundle["region"],
        "feature_names": bundle["feature_names"],
        "scaler_mean": np.asarray(bundle["scaler"].mean_).tolist(),
        "scaler_scale": np.asarray(bundle["scaler"].scale_).tolist(),
        "raw_centers_hu": centers.tolist(),
        "raw_to_habitat_label": mapping.astype(int).tolist(),
        "ordered_centers_hu": np.sort(centers).tolist(),
        "calinski_harabasz_sample": bundle["calinski_harabasz_sample"],
    }


def main() -> int:
    args = parse_args()
    args.train_root = args.train_root.resolve()
    args.output_root = args.output_root.resolve()
    if not args.train_root.is_dir():
        raise RuntimeError(f"Training root does not exist: {args.train_root}")
    if args.k < 2:
        raise RuntimeError("--k must be at least 2")
    if args.peri_mm <= 0 or args.samples_per_case <= 0:
        raise RuntimeError("--peri-mm and --samples-per-case must be positive")
    validate_output_directory(args.output_root, args.overwrite)
    setup_logging(args.output_root)

    LOGGER.info("Discovering cases under %s", args.train_root)
    cases, rejected = discover_cases(
        args.train_root,
        args.mask_pattern,
        args.series_policy,
        args.case_dir_name,
    )
    if not cases:
        raise RuntimeError("No case directory containing one mask and a DICOM series was found")
    LOGGER.info("Discovered %d candidate cases; rejected %d directories", len(cases), len(rejected))
    inventory = {
        "train_root": str(args.train_root),
        "cases": [
            {
                **asdict(case),
                "dicom_files": list(case.dicom_files),
                "dicom_file_count": len(case.dicom_files),
            }
            for case in cases
        ],
        "rejected": rejected,
    }
    with (args.output_root / "case_inventory.json").open("w", encoding="utf-8") as handle:
        json.dump(inventory, handle, ensure_ascii=False, indent=2)

    intra_samples, peri_samples, sampling_report = collect_training_samples(cases, args)
    usable_ids = {item["case_id"] for item in sampling_report if "error" not in item}
    if not usable_ids:
        raise RuntimeError("All discovered cases failed image/mask validation")

    intra_bundle = fit_region_model(intra_samples, args, "intratumoral")
    peri_bundle = fit_region_model(peri_samples, args, "peritumoral")
    models_dir = args.output_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(intra_bundle, models_dir / "intratumoral_kmeans.joblib")
    joblib.dump(peri_bundle, models_dir / "peritumoral_kmeans.joblib")

    reports = export_cases(cases, usable_ids, intra_bundle, peri_bundle, args)
    metadata = {
        "pipeline": "single-phase CT intensity habitat clustering",
        "training_only_fit": True,
        "parameters": {
            "k": args.k,
            "peri_mm": args.peri_mm,
            "samples_per_case": args.samples_per_case,
            "random_state": args.random_state,
            "algorithm": args.algorithm,
            "n_init": args.n_init,
            "batch_size": args.batch_size,
            "peri_min_hu": args.peri_min_hu,
            "peri_max_hu": args.peri_max_hu,
            "mask_alignment": args.mask_alignment,
            "case_dir_name": args.case_dir_name,
        },
        "discovered_cases": len(cases),
        "usable_training_cases": len(usable_ids),
        "intratumoral_training_samples": int(intra_samples.shape[0]),
        "peritumoral_training_samples": int(peri_samples.shape[0]),
        "intratumoral_model": json_safe_bundle(intra_bundle),
        "peritumoral_model": json_safe_bundle(peri_bundle),
        "sampling_report": sampling_report,
        "export_report": reports,
    }
    with (args.output_root / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    failures = sum(report.get("status") != "ok" for report in reports)
    LOGGER.info(
        "Complete: %d maps exported, %d export failures. Results: %s",
        len(reports) - failures,
        failures,
        args.output_root,
    )
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        logging.exception("Fatal error: %s", error)
        raise SystemExit(1)
