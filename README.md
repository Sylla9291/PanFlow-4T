# PanFlow-4T

Research code for classifying pancreatic tumors on dual-phase contrast-enhanced CT and evaluating diagnostic review by radiologists. The four binary classifiers distinguish PDAC from other tumors, mucinous from nonmucinous lesions, IPMN from MCN, and SCN from SPN. A PDAC prediction ends the path at the first step.

This release contains the CT processing scripts, portable analysis routines and tests. The modeling workflow starts with the selected feature sets. The initial candidate search, patient images, annotations, individual measurements, reader responses and fitted models are outside this distribution. Apply the code only to data that you have permission to use. Local outputs can include identifiers, file paths, clinical labels and fitted parameters. Keep them outside this repository.

## Environment and tests

Run commands from the repository root. Use a dedicated Python environment. Python 3.13 and the versions in `requirements.txt` were used for the tabular verification run.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests generate artificial inputs in memory. The imaging test requires SimpleITK. To run the image pipeline, install `requirements-imaging.txt` and a compatible PyRadiomics build with the GLRLM and shape extensions. The local imaging checks used PyRadiomics 3.1.1.dev111+g8ed579383. The dependency lists describe the verification environment. Model fitting and clustering are sensitive to library versions, input ordering and random seeds.

## CT processing

Prepare a private directory with four subdirectories named `train`, `val`, `test1` and `test2`. Each case directory contains `A/` and `V/` with the arterial and portal venous DICOM series. Place one NIfTI tumor mask in `V/`. Use coded case folders and remove identifiers from paths and image metadata. Keep the output directory separate from the input directory.

```sh
python run_habitat_radiomics_four_cohorts.py --data-root ../local-data/ct --output-root ../local-data/maps --registration rigid --mask-alignment auto --k auto --peri-mm 1 --samples-per-case 20000 --random-state 42
```

The command specifies the 1 mm rim and automatic cluster count selection explicitly. The script also supports a 3 mm rim and a fixed cluster count. The pipeline registers the arterial image to the portal venous grid, fits regional scalers and cluster centers in training, and applies them to the remaining cohorts. Inspect the registration, segmentation alignment and extraction logs before analysis. A skipped habitat can generate missing measurements.

Use one manifest row per eligible patient. `case_id` is an opaque unique key. `image_key` is the matching relative case folder in the extracted features. `cohort` is train, val, test1 or test2. `dx` is the reference diagnosis, one of PDAC, IPMN, MCN, SCN or SPN. Check patient and scan identity across partitions before use. The software checks identifiers and cannot verify identity from anonymized keys alone.

```sh
python assemble.py ../local-data/manifest.csv ../local-data/maps ../local-data/features.csv
```

## Classification and evaluation

For precomputed inputs, start with a CSV containing `case_id`, `cohort`, `dx` and the named measurements in `feature_sets.py`. Leave missing measurements blank. Each training subset defines its own medians and scaling parameters. The validation subset determines the cutoff by maximizing the Youden index, with preference for higher sensitivity in a tie. Task 3 uses the SVM decision score.

```sh
python panflow.py fit ../local-data/features.csv ../local-data/scoring.joblib
python panflow.py predict ../local-data/features.csv ../local-data/scoring.joblib ../local-data/calls.csv
python evaluate.py ../local-data/features.csv ../local-data/calls.csv ../local-data/evaluation
python attribution.py ../local-data/features.csv ../local-data/scoring.joblib ../local-data/permutation.csv
python panflow.py fit ../local-data/features.csv ../local-data/attribution.joblib --purpose attribution
python attribution.py ../local-data/features.csv ../local-data/attribution.joblib ../local-data/shap.csv
```

Only load trusted bundles you created locally. Prediction uses the case key and feature columns. The input can omit the diagnosis and cohort when making predictions. The evaluation script needs reference diagnoses and aligned keys.

| Analysis | Population and unit |
| --- | --- |
| Individual task metrics | All patients eligible by histology, regardless of earlier predictions |
| Final diagnosis | One prediction per patient, following only the branches entered |
| First error | First incorrect step for each misclassified patient |
| MCN positive predictive value | Correct MCN calls divided by all MCN calls in each analysis population |
| Permutation importance | Change in validation AUC over 200 within-feature permutations |
| SHAP | Mean absolute contribution in the eligible training population |

The scoring configuration preserves the input order used for diagnostic evaluation and permutation importance. For the SHAP summaries, the attribution configuration retains the venous member of each equal-valued feature pair listed in `feature_sets.py`. The two fits can give different predictions. Each contribution explains the model that generated it. The attribution output is in log odds for Task 1, decision scores for Task 3 and probabilities for Tasks 2 and 4.

## Reader study

```sh
python readers.py ../local-data/readings.csv ../local-data/reader_summary.csv
```

Provide one row per reader and case, with the following fields.

| Field | Meaning |
| --- | --- |
| case_id, cohort, dx, model | Coded case key, center, reference diagnosis and model diagnosis |
| reader, experience, pair | Coded reader, experience group and unique randomization pair key |
| assisted | 1 for assisted review, 0 for unaided review |
| initial, final | Diagnoses before and after review, using the five codes above |
| initial_workup, final_workup | Binary recommendations for further PDAC evaluation |

Four readers assess each case, two per arm. The code resamples patients within center and diagnosis, preserving all four readings per patient. The two-sided randomization test exchanges the assignments for both patients and both readers within each original pair. The reported difference is assisted minus unaided in percentage points. Each outcome has its own numerator and denominator.

## Additional analyses

- `morphology.py` provides functions for the gray-level controls, h1 geometry, h1–h3 contact, and SRE and compactness models. Pass the native habitat map to `habitat_geometry`. For `sre_controls`, supply discretized, filtered values and the corresponding mask. The h3 input uses wavelet LLL and h1 uses a Laplacian of Gaussian filter with a 3 mm scale.
- `paired_tissue.py` evaluates the joint panel of CT and tissue rank correlations in CPTAC. The CSV contains one patient per row. Inputs are h3 SRE under observed, fixed and shuffled intensities (`obs`, `fix`, `perm`), `h3_fraction`, `h3_surface_volume_ratio`, `hu_mean`, `hu_variance`, `lll_mean`, `lll_variance`, `v_thickness`, `phase_strict`, `stroma`, `rna` and normalized LUM, DCN, COL1A1, COL1A2 and COL3A1. The last two lowercase tissue fields are stromal area fraction and the five-gene transcript mean.
- `spatial.py spots` takes one row per annotated spot. Use cohort, patient, slide, barcode, row, col, x_um, y_um, region (stroma or tumor), umi, n_genes and raw counts for the named genes in the script. The `pairs` option takes one row per matched region and gene with patient, region, gene, epithelium and stroma on the log2 scale.
- `cyst_fluid.py` compares quantifiable abundances and calculates paired correlations. For the independent cohort supply source, diagnosis (LG IPMN, HG IPMN or SCN), optional sex and linear-scale protein columns. For matched pairs, supply log2 values with suffixes `_tissue_log2` and `_fluid_log2`. Keep nonquantifiable entries missing. The code adjusts across the listed protein panel separately for each family.
- `variants.py` reads the original CompCyst supplementary workbook (Tables 1 and 3) and the PancreaSeq GC supplementary file 3 (Supplementary Table 1). The cross-cohort comparison uses GNAS R201. The GC viscosity analysis includes Q227. The script outputs grouped counts and statistics.

```sh
python paired_tissue.py ../local-data/paired.csv ../local-data/correlations.csv
python spatial.py spots ../local-data/spots.csv.gz ../local-data/spatial.csv
python spatial.py pairs ../local-data/regions.csv ../local-data/paired_regions.csv
python cyst_fluid.py ../local-data/fluid.csv ../local-data/matched.csv ../local-data/proteins
python variants.py ../local-data/compcyst.xlsx ../local-data/pancreaseq.xlsx ../local-data/variants
```

## Data access

The imaging, pathology and reader data remain subject to institutional approval. Obtain public datasets from their original repositories or publication supplements, following the applicable access terms. This repository is for research use. Clinical use requires separate validation.
