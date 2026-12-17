#!/usr/bin/env python3
"""Train fused arterial/venous CT habitat models.

Expected layout:
    root/patient_1/A/<DICOM files and optional NIfTI mask>
    root/patient_1/V/<DICOM files and exactly one reference NIfTI mask>

V is the reference space. A is registered to V, and each voxel is represented
by [HU_A_registered, HU_V]. Separate intratumoral and peritumoral K-Means
models are fitted from training cases only.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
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

from habitat_pipeline import (
    apply_peritumoral_hu_filter,
    array_to_reference_image,
    geometry_dict,
    label_statistics,
    make_peritumoral_mask,
    read_and_align_mask,
)


LOGGER = logging.getLogger("habitat_pipeline_av")


@dataclass(frozen=True)
class AVCase:
    case_id: str
    case_dir: str
    a_dir: str
    v_dir: str
    a_series_id: str
    v_series_id: str
    a_dicom_files: tuple[str, ...]
    v_dicom_files: tuple[str, ...]
    v_mask_path: str


@dataclass(frozen=True)
class PreparedCase:
    case_id: str
    case_output_dir: str
    a_registered_path: str
    v_image_path: str
    tumor_mask_path: str
    peri_mask_path: str
    registration_method: str
    registration_metric: float | None
    mask_alignment_method: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit fused A/V CT habitat models.")
    parser.add_argument("--train-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--a-dir-name", default="A")
    parser.add_argument("--v-dir-name", default="V")
    parser.add_argument("--mask-pattern", default="*.nii*")
    parser.add_argument("--series-policy", choices=("largest", "error"), default="largest")
    parser.add_argument(
        "--mask-alignment", choices=("physical", "index", "auto"), default="auto"
    )
    parser.add_argument(
        "--registration",
        choices=("rigid", "none"),
        default="rigid",
        help="Register A to V with rigid mutual-information registration or grid-only resampling.",
    )
    parser.add_argument("--registration-sampling", type=float, default=0.10)
    parser.add_argument("--registration-iterations", type=int, default=200)
    parser.add_argument(
        "--k",
        default="5",
        help=(
            "Number of habitats, or 'auto' to select k by elbow method on "
            "training samples."
        ),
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
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def setup_logging(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_root / "habitat_pipeline_av.log", encoding="utf-8"),
        ],
    )


def mask_candidates(directory: Path, pattern: str) -> list[Path]:
    return sorted(
        path
        for path in directory.glob(pattern)
        if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz"))
    )


def choose_series(
    directory: Path, policy: str
) -> tuple[str, tuple[str, ...]]:
    candidates: list[tuple[str, tuple[str, ...]]] = []
    search_dirs = [directory] + sorted(path for path in directory.rglob("*") if path.is_dir())
    for search_dir in search_dirs:
        ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(search_dir)) or ()
        for series_id in ids:
            files = tuple(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(search_dir), series_id))
            if files:
                candidates.append((f"{search_dir.relative_to(directory).as_posix()}::{series_id}", files))
    candidates.sort(key=lambda item: (-len(item[1]), item[0]))
    if not candidates:
        raise RuntimeError(f"No DICOM series in {directory} or its subdirectories")
    if len(candidates) > 1 and policy == "error":
        detail = ", ".join(f"{uid} ({len(files)} files)" for uid, files in candidates)
        raise RuntimeError(f"Multiple DICOM series in {directory}: {detail}")
    if len(candidates) > 1:
        LOGGER.warning(
            "%s contains %d series; selecting largest %s (%d files)",
            directory,
            len(candidates),
            candidates[0][0],
            len(candidates[0][1]),
        )
    return candidates[0]


def find_named_child(parent: Path, wanted: str) -> Path | None:
    matches = [path for path in parent.iterdir() if path.is_dir() and path.name.casefold() == wanted.casefold()]
    if len(matches) > 1:
        raise RuntimeError(f"Multiple {wanted} directories under {parent}")
    return matches[0] if matches else None


def discover_cases(root: Path, args: argparse.Namespace) -> tuple[list[AVCase], list[dict[str, str]]]:
    cases: list[AVCase] = []
    rejected: list[dict[str, str]] = []
    for current, dirs, _files in os.walk(root):
        dirs.sort()
        parent = Path(current)
        try:
            a_dir = find_named_child(parent, args.a_dir_name)
            v_dir = find_named_child(parent, args.v_dir_name)
            if a_dir is None and v_dir is None:
                continue
            relative = parent.relative_to(root)
            case_id = relative.as_posix() if relative.parts else parent.name
            if a_dir is None or v_dir is None:
                rejected.append(
                    {"case_id": case_id, "case_dir": str(parent), "reason": "Missing paired A or V directory"}
                )
                continue
            masks = mask_candidates(v_dir, args.mask_pattern)
            if len(masks) != 1:
                raise RuntimeError(f"Expected exactly one V mask, found {len(masks)}: {masks}")
            a_uid, a_files = choose_series(a_dir, args.series_policy)
            v_uid, v_files = choose_series(v_dir, args.series_policy)
            cases.append(
                AVCase(
                    case_id=case_id,
                    case_dir=str(parent.resolve()),
                    a_dir=str(a_dir.resolve()),
                    v_dir=str(v_dir.resolve()),
                    a_series_id=a_uid,
                    v_series_id=v_uid,
                    a_dicom_files=a_files,
                    v_dicom_files=v_files,
                    v_mask_path=str(masks[0].resolve()),
                )
            )
            dirs[:] = []
        except Exception as exc:
            relative = parent.relative_to(root)
            rejected.append(
                {
                    "case_id": relative.as_posix() if relative.parts else parent.name,
                    "case_dir": str(parent),
                    "reason": str(exc),
                }
            )
    cases.sort(key=lambda case: case.case_id)
    return cases, rejected


def read_series(files: Iterable[str]) -> sitk.Image:
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(list(files))
    image = reader.Execute()
    if image.GetDimension() != 3:
        raise RuntimeError(f"Expected 3D DICOM image, got dimension={image.GetDimension()}")
    return sitk.Cast(image, sitk.sitkFloat32)


def register_a_to_v(
    a_image: sitk.Image,
    v_image: sitk.Image,
    args: argparse.Namespace,
) -> tuple[sitk.Image, sitk.Transform, float | None]:
    if args.registration == "none":
        transform = sitk.Transform(3, sitk.sitkIdentity)
        registered = sitk.Resample(
            a_image, v_image, transform, sitk.sitkLinear, -1024.0, sitk.sitkFloat32
        )
        return registered, transform, None

    initial = sitk.CenteredTransformInitializer(
        v_image,
        a_image,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(args.registration_sampling, args.random_state)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=args.registration_iterations,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(initial, inPlace=False)
    transform = method.Execute(v_image, a_image)
    registered = sitk.Resample(
        a_image, v_image, transform, sitk.sitkLinear, -1024.0, sitk.sitkFloat32
    )
    return registered, transform, float(method.GetMetricValue())


def safe_case_dir(output_root: Path, case_id: str) -> Path:
    relative = Path(case_id)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise RuntimeError(f"Unsafe case id: {case_id}")
    target = (output_root / "cases" / relative).resolve()
    root = (output_root / "cases").resolve()
    if root not in target.parents:
        raise RuntimeError(f"Unsafe output path: {target}")
    return target


def staged_mask_path(source: Path, output_root: Path, index: int) -> Path:
    if not source.is_file():
        raise RuntimeError(f"V mask file does not exist: {source}")
    if source.stat().st_size <= 0:
        raise RuntimeError(f"V mask file is empty: {source}")
    suffix = ".nii.gz" if source.name.lower().endswith(".nii.gz") else ".nii"
    target_dir = output_root / "_sitk_mask_cache" / f"case_{index:06d}"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"mask{suffix}"
    shutil.copy2(source, target)
    return target.resolve()


def balanced_sample(features: np.ndarray, maximum: int, rng: np.random.Generator) -> np.ndarray:
    if features.shape[0] > maximum:
        indices = rng.choice(features.shape[0], size=maximum, replace=False)
        features = features[indices]
    return features.astype(np.float32, copy=False)


def prepare_cases(
    cases: list[AVCase], args: argparse.Namespace
) -> tuple[list[PreparedCase], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    prepared: list[PreparedCase] = []
    intra_samples: list[np.ndarray] = []
    peri_samples: list[np.ndarray] = []
    reports: list[dict[str, Any]] = []
    seeds = np.random.SeedSequence(args.random_state).spawn(len(cases))
    for index, (case, seed) in enumerate(zip(cases, seeds), start=1):
        LOGGER.info("Preparing case %d/%d: %s", index, len(cases), case.case_id)
        report: dict[str, Any] = {"case_id": case.case_id}
        try:
            a_image = read_series(case.a_dicom_files)
            v_image = read_series(case.v_dicom_files)
            mask_for_sitk = staged_mask_path(Path(case.v_mask_path), args.output_root, index)
            if str(mask_for_sitk) != case.v_mask_path:
                LOGGER.info(
                    "Staged V mask for SimpleITK: %s -> %s",
                    case.v_mask_path,
                    mask_for_sitk,
                )
            mask, alignment_method, alignment_diagnostics = read_and_align_mask(
                str(mask_for_sitk), v_image, args.mask_alignment
            )
            if int(sitk.GetArrayViewFromImage(mask).sum()) == 0:
                raise RuntimeError("Aligned V mask is empty")
            a_registered, transform, metric = register_a_to_v(a_image, v_image, args)
            peri_image = make_peritumoral_mask(mask, args.peri_mm)
            a_array = sitk.GetArrayFromImage(a_registered).astype(np.float32, copy=False)
            v_array = sitk.GetArrayFromImage(v_image).astype(np.float32, copy=False)
            intra = sitk.GetArrayFromImage(mask).astype(bool, copy=False)
            peri = sitk.GetArrayFromImage(peri_image).astype(bool, copy=False)
            peri = apply_peritumoral_hu_filter(peri, v_array, args.peri_min_hu, args.peri_max_hu)
            if not intra.any() or not peri.any():
                raise RuntimeError("Intratumoral or peritumoral ROI is empty")
            intra_features = np.column_stack((a_array[intra], v_array[intra]))
            peri_features = np.column_stack((a_array[peri], v_array[peri]))
            if not np.isfinite(intra_features).all() or not np.isfinite(peri_features).all():
                raise RuntimeError("A/V features contain NaN or infinite values")
            rng = np.random.default_rng(seed)
            intra_samples.append(balanced_sample(intra_features, args.samples_per_case, rng))
            peri_samples.append(balanced_sample(peri_features, args.samples_per_case, rng))

            case_output = safe_case_dir(args.output_root, case.case_id)
            case_output.mkdir(parents=True, exist_ok=True)
            paths = {
                "a_registered": case_output / "A_registered_to_V.nii.gz",
                "v_image": case_output / "V_image.nii.gz",
                "tumor": case_output / "tumor_mask_aligned.nii.gz",
                "peri": case_output / f"peritumoral_{args.peri_mm:g}mm_mask.nii.gz",
                "transform": case_output / "A_to_V.tfm",
            }
            sitk.WriteImage(a_registered, str(paths["a_registered"]), True)
            sitk.WriteImage(v_image, str(paths["v_image"]), True)
            sitk.WriteImage(mask, str(paths["tumor"]), True)
            sitk.WriteImage(array_to_reference_image(peri.astype(np.uint8), v_image), str(paths["peri"]), True)
            sitk.WriteTransform(transform, str(paths["transform"]))
            prepared.append(
                PreparedCase(
                    case_id=case.case_id,
                    case_output_dir=str(case_output),
                    a_registered_path=str(paths["a_registered"]),
                    v_image_path=str(paths["v_image"]),
                    tumor_mask_path=str(paths["tumor"]),
                    peri_mask_path=str(paths["peri"]),
                    registration_method=args.registration,
                    registration_metric=metric,
                    mask_alignment_method=alignment_method,
                )
            )
            report.update(
                {
                    "status": "ok",
                    "registration_method": args.registration,
                    "registration_metric": metric,
                    "mask_alignment_method": alignment_method,
                    "mask_alignment_diagnostics": alignment_diagnostics,
                    "source_v_mask": case.v_mask_path,
                    "staged_v_mask": str(mask_for_sitk),
                    "intra_voxels": int(intra.sum()),
                    "peri_voxels": int(peri.sum()),
                    "reference_geometry": geometry_dict(v_image),
                }
            )
        except Exception as exc:
            LOGGER.exception("Skipping case %s: %s", case.case_id, exc)
            report.update({"status": "error", "error": str(exc)})
        reports.append(report)
    if not prepared:
        raise RuntimeError("No A/V case was prepared successfully")
    return prepared, np.concatenate(intra_samples), np.concatenate(peri_samples), reports


def fit_model(samples: np.ndarray, args: argparse.Namespace, region: str) -> dict[str, Any]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(samples)
    if args.algorithm == "minibatch":
        model: Any = MiniBatchKMeans(
            n_clusters=args.k,
            n_init=args.n_init,
            batch_size=args.batch_size,
            random_state=args.random_state,
        )
    else:
        model = KMeans(n_clusters=args.k, n_init=args.n_init, random_state=args.random_state)
    raw_labels = model.fit_predict(scaled)
    centers = scaler.inverse_transform(model.cluster_centers_)
    # Primary sorting key is V center; A center breaks ties.
    order = np.lexsort((centers[:, 0], centers[:, 1]))
    mapping = np.empty(args.k, dtype=np.uint8)
    for habitat, raw_label in enumerate(order, start=1):
        mapping[raw_label] = habitat
    limit = min(100000, scaled.shape[0])
    ch = float(calinski_harabasz_score(scaled[:limit], raw_labels[:limit]))
    LOGGER.info("%s ordered centers [A,V] HU: %s", region, np.round(centers[order], 3).tolist())
    return {
        "region": region,
        "feature_names": ["HU_A_registered", "HU_V"],
        "scaler": scaler,
        "model": model,
        "raw_centers_original": centers,
        "ordered_raw_labels": order,
        "raw_to_habitat_label": mapping,
        "calinski_harabasz_sample": ch,
    }


def parse_k_value(value: Any) -> int | str:
    text = str(value).strip()
    if text.casefold() == "auto":
        return "auto"
    try:
        k = int(text)
    except ValueError as exc:
        raise RuntimeError("--k must be an integer >=2 or 'auto'") from exc
    if k < 2:
        raise RuntimeError("--k must be at least 2")
    return k


def make_cluster_estimator(k: int, args: argparse.Namespace, random_state: int) -> Any:
    if args.algorithm == "minibatch":
        return MiniBatchKMeans(
            n_clusters=k,
            n_init=args.n_init,
            batch_size=args.batch_size,
            random_state=random_state,
        )
    return KMeans(n_clusters=k, n_init=args.n_init, random_state=random_state)


def sample_for_elbow(samples: np.ndarray, limit: int, random_state: int) -> np.ndarray:
    if samples.shape[0] <= limit:
        return samples
    rng = np.random.default_rng(random_state)
    indices = rng.choice(samples.shape[0], size=limit, replace=False)
    return samples[indices]


def elbow_curve(samples: np.ndarray, args: argparse.Namespace, region: str) -> dict[str, Any]:
    if args.k_min < 2 or args.k_max < args.k_min:
        raise RuntimeError("--k-min must be >=2 and --k-max must be >= --k-min")
    maximum_k = min(args.k_max, samples.shape[0])
    if maximum_k < args.k_min:
        raise RuntimeError(f"{region}: only {samples.shape[0]} samples; cannot test k>={args.k_min}")
    candidates = list(range(args.k_min, maximum_k + 1))
    subset = sample_for_elbow(samples, args.elbow_sample_limit, args.random_state)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(subset)
    inertias: list[float] = []
    for k in candidates:
        LOGGER.info("%s elbow test: fitting k=%d on n=%d samples", region, k, scaled.shape[0])
        estimator = make_cluster_estimator(k, args, args.random_state + k)
        estimator.fit(scaled)
        inertias.append(float(estimator.inertia_))
    if len(candidates) == 1:
        selected = candidates[0]
        distances = [0.0]
    else:
        x = np.asarray(candidates, dtype=float)
        y = np.asarray(inertias, dtype=float)
        # Normalize and choose the point farthest below the line joining endpoints.
        x_norm = (x - x.min()) / (x.max() - x.min())
        y_norm = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else np.zeros_like(y)
        start = np.asarray([x_norm[0], y_norm[0]])
        end = np.asarray([x_norm[-1], y_norm[-1]])
        line = end - start
        line_norm = np.linalg.norm(line)
        distances = []
        for point in np.column_stack((x_norm, y_norm)):
            if line_norm == 0:
                distances.append(0.0)
            else:
                distances.append(float(abs(np.cross(line, start - point)) / line_norm))
        selected = candidates[int(np.argmax(distances))]
    LOGGER.info(
        "%s elbow selected k=%d; curve=%s",
        region,
        selected,
        [{"k": k, "inertia": round(i, 4), "distance": round(d, 6)} for k, i, d in zip(candidates, inertias, distances)],
    )
    return {
        "region": region,
        "sample_count": int(subset.shape[0]),
        "k_candidates": candidates,
        "inertia": inertias,
        "elbow_distance": distances,
        "selected_k": int(selected),
    }


def resolve_k_from_samples(
    intra_samples: np.ndarray, peri_samples: np.ndarray, args: argparse.Namespace
) -> dict[str, Any] | None:
    parsed = parse_k_value(args.k)
    if parsed != "auto":
        args.k = int(parsed)
        return None
    intra = elbow_curve(intra_samples, args, "intratumoral_AV")
    peri = elbow_curve(peri_samples, args, "peritumoral_AV")
    # The feature extraction code expects one shared k. Use the rounded mean of
    # the two independent elbow estimates so intra/peri maps have the same label range.
    selected = int(round((intra["selected_k"] + peri["selected_k"]) / 2.0))
    selected = max(args.k_min, min(args.k_max, selected))
    args.k = selected
    LOGGER.info(
        "Auto k resolved to shared k=%d from intra=%d and peri=%d",
        args.k,
        intra["selected_k"],
        peri["selected_k"],
    )
    return {"method": "elbow", "shared_k": args.k, "intratumoral": intra, "peritumoral": peri}


def predict(features: np.ndarray, bundle: dict[str, Any]) -> np.ndarray:
    raw = bundle["model"].predict(bundle["scaler"].transform(features))
    return bundle["raw_to_habitat_label"][raw]


def export_maps(
    cases: list[PreparedCase], intra_bundle: dict[str, Any], peri_bundle: dict[str, Any], k: int
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        LOGGER.info("Exporting fused maps %d/%d: %s", index, len(cases), case.case_id)
        report: dict[str, Any] = {"case_id": case.case_id}
        try:
            a_image = sitk.ReadImage(case.a_registered_path, sitk.sitkFloat32)
            v_image = sitk.ReadImage(case.v_image_path, sitk.sitkFloat32)
            a = sitk.GetArrayFromImage(a_image)
            v = sitk.GetArrayFromImage(v_image)
            intra = sitk.GetArrayFromImage(sitk.ReadImage(case.tumor_mask_path)).astype(bool)
            peri = sitk.GetArrayFromImage(sitk.ReadImage(case.peri_mask_path)).astype(bool)
            intra_map = np.zeros(v.shape, dtype=np.uint8)
            peri_map = np.zeros(v.shape, dtype=np.uint8)
            intra_map[intra] = predict(np.column_stack((a[intra], v[intra])), intra_bundle)
            peri_map[peri] = predict(np.column_stack((a[peri], v[peri])), peri_bundle)
            output = Path(case.case_output_dir)
            sitk.WriteImage(
                array_to_reference_image(intra_map, v_image),
                str(output / "intratumoral_AV_habitat_map.nii.gz"),
                True,
            )
            sitk.WriteImage(
                array_to_reference_image(peri_map, v_image),
                str(output / "peritumoral_AV_habitat_map.nii.gz"),
                True,
            )
            report.update(
                {
                    "status": "ok",
                    "registration_method": case.registration_method,
                    "registration_metric": case.registration_metric,
                    "mask_alignment_method": case.mask_alignment_method,
                    "intratumoral_habitat_voxels": label_statistics(intra_map, k),
                    "peritumoral_habitat_voxels": label_statistics(peri_map, k),
                }
            )
            with (output / "quality_control_av.json").open("w", encoding="utf-8") as handle:
                json.dump(report, handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            LOGGER.exception("Failed to export %s: %s", case.case_id, exc)
            report.update({"status": "error", "error": str(exc)})
        reports.append(report)
    return reports


def bundle_metadata(bundle: dict[str, Any]) -> dict[str, Any]:
    centers = np.asarray(bundle["raw_centers_original"])
    order = np.asarray(bundle["ordered_raw_labels"])
    return {
        "region": bundle["region"],
        "feature_names": bundle["feature_names"],
        "scaler_mean": bundle["scaler"].mean_.tolist(),
        "scaler_scale": bundle["scaler"].scale_.tolist(),
        "raw_centers_A_V_HU": centers.tolist(),
        "ordered_centers_A_V_HU": centers[order].tolist(),
        "raw_to_habitat_label": bundle["raw_to_habitat_label"].astype(int).tolist(),
        "calinski_harabasz_sample": bundle["calinski_harabasz_sample"],
    }


def main() -> int:
    args = parse_args()
    args.train_root = args.train_root.resolve()
    args.output_root = args.output_root.resolve()
    if not args.train_root.is_dir():
        raise RuntimeError(f"Training root does not exist: {args.train_root}")
    if args.output_root.exists() and any(args.output_root.iterdir()) and not args.overwrite:
        raise RuntimeError(f"Output directory is not empty: {args.output_root}; use --overwrite")
    args.k = parse_k_value(args.k)
    if args.peri_mm <= 0 or args.samples_per_case <= 0:
        raise RuntimeError("peri-mm and samples-per-case must be positive")
    if args.elbow_sample_limit <= 0:
        raise RuntimeError("--elbow-sample-limit must be positive")
    if not 0 < args.registration_sampling <= 1:
        raise RuntimeError("--registration-sampling must be in (0,1]")
    setup_logging(args.output_root)

    cases, rejected = discover_cases(args.train_root, args)
    if not cases:
        raise RuntimeError("No directory containing paired A and V children was found")
    LOGGER.info("Discovered %d paired A/V cases; rejected %d", len(cases), len(rejected))
    with (args.output_root / "case_inventory_av.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"cases": [{**asdict(case), "a_dicom_files": list(case.a_dicom_files), "v_dicom_files": list(case.v_dicom_files)} for case in cases], "rejected": rejected},
            handle,
            ensure_ascii=False,
            indent=2,
        )

    prepared, intra_samples, peri_samples, preparation = prepare_cases(cases, args)
    elbow_report = resolve_k_from_samples(intra_samples, peri_samples, args)
    intra_bundle = fit_model(intra_samples, args, "intratumoral_AV")
    peri_bundle = fit_model(peri_samples, args, "peritumoral_AV")
    models = args.output_root / "models"
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(intra_bundle, models / "intratumoral_AV_kmeans.joblib")
    joblib.dump(peri_bundle, models / "peritumoral_AV_kmeans.joblib")
    exports = export_maps(prepared, intra_bundle, peri_bundle, args.k)
    metadata = {
        "pipeline": "paired arterial-venous CT voxel habitat clustering",
        "reference_phase": "V",
        "feature_order": ["HU_A_registered", "HU_V"],
        "parameters": vars(args) | {"train_root": str(args.train_root), "output_root": str(args.output_root)},
        "k_selection": elbow_report,
        "discovered_cases": len(cases),
        "usable_cases": len(prepared),
        "rejected": rejected,
        "preparation_report": preparation,
        "export_report": exports,
        "intratumoral_model": bundle_metadata(intra_bundle),
        "peritumoral_model": bundle_metadata(peri_bundle),
    }
    with (args.output_root / "run_metadata_av.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)
    failures = sum(item["status"] == "error" for item in exports)
    LOGGER.info("Complete: %d fused maps exported, %d failures", len(exports) - failures, failures)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        logging.exception("Fatal error: %s", error)
        raise SystemExit(1)
