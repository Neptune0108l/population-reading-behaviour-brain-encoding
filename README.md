# Population eye movements complement language-model encoding of fMRI responses

This repository contains the analysis and figure-generation code associated with the manuscript:

**Population eye movements complement language-model encoding of fMRI responses**

The analyses test whether fold-safe population sentence-level eye-movement summaries add complementary information beyond fixed language-model text features for ROI-level fMRI encoding during natural reading.

## Repository layout

```text
analysis/                 Numbered analysis scripts for encoding, controls, specificity and coupling
manuscript/               Source-data builder and manuscript figure-generation scripts
source_data/              Lightweight CSV source-data files for Figures 2-5
data/                     Processed analysis table, ROI mask metadata and ROI masks used for Figure 4
reproducibility/          Python requirements and conda environment specification
figures/                  Empty output directory for reproduced figures
run_reproduce_figures.py  Convenience script for regenerating Figures 2-5 from source_data
```

## Included materials

This package includes:

- Python scripts for held-out-subject ROI encoding analyses.
- Control analyses for low-level text, surprisal, hidden-feature baselines and sentence-eye pairing.
- Network/ROI specificity and sentence-level eye-brain coupling analyses.
- The processed sentence-by-participant analysis table used by the full analysis scripts.
- CSV source-data files used to reproduce the quantitative manuscript figures.
- Lightweight ROI mask metadata and ROI masks required to regenerate the Figure 4 cortical localisation panel.
- Environment files for reproducing the Python analysis environment.

## Excluded materials

This repository intentionally does not include:

- raw fMRI images or raw eye-tracking files;
- local GLM-2B model weights or tokenizer files;
- large intermediate result directories;
- LaTeX build artifacts or journal submission archives.

Raw and derived resources should be obtained from their original providers, as described in the manuscript Data Availability statement. Model weights and tokenizer files are not redistributed in this repository.

Before public release, please confirm that the included ROI masks can be redistributed under the relevant third-party terms. If redistribution is not allowed, remove `data/roi_masks/` and ask users to place the two required EvLab parcel files at the paths listed in `data/processed/brain_roi_mask_qc_full.csv`.

## Environment

Create the conda environment:

```bash
conda env create -f reproducibility/environment.yml
conda activate scidata-e4-manuscript
```

Or install pinned package versions into an existing Python 3.10 environment:

```bash
pip install -r reproducibility/requirements.txt
```

## Reproduce manuscript Figures 2-5

The fastest reviewer-facing route is to regenerate the quantitative figures from the exported source-data tables:

```bash
python run_reproduce_figures.py
```

This writes SVG, PDF, TIFF and PNG files to `figures/` and writes `figures/figure_file_manifest.csv`.

Equivalent direct commands:

```bash
python manuscript/scripts/generate_figure2.py --source-dir source_data --figures-dir figures
python manuscript/scripts/generate_figure3.py --source-dir source_data --figures-dir figures
python manuscript/scripts/generate_figure4.py --source-dir source_data --figures-dir figures
python manuscript/scripts/generate_figure5.py --source-dir source_data --figures-dir figures
```

Figure 1 in the submitted manuscript is a workflow schematic and is not reconstructed from numerical source data. Figures 2-5 are regenerated from the CSV files in `source_data/`.

## Re-run the full analyses

The full analysis scripts use the included processed sentence-by-participant analysis table:

```text
data/processed/joint_supervision_sentence_subject_table.csv
```

This table contains subject identifiers, sentence identifiers, observed text features, sentence-level eye features, fixed GLM-2B text features and ROI-level fMRI targets. It is a derived analysis table assembled from public Reading Brain Project resources and precomputed sentence-level beta maps; it does not include raw fMRI images, raw eye-tracking files, model weights or tokenizer files.

A typical full analysis sequence is:

```bash
python analysis/01_population_encoding.py --data data/processed/joint_supervision_sentence_subject_table.csv --output-dir results
python analysis/02_incremental_controls.py --data data/processed/joint_supervision_sentence_subject_table.csv --output-dir results
python analysis/03_pairing_controls.py --data data/processed/joint_supervision_sentence_subject_table.csv --output-dir results
python analysis/04_source_tables.py --result-dir results
python analysis/05_network_specificity.py --subject-stability results/tables/incremental_controls_subject_stability.csv --per-roi results/tables/population_sentence_eye_per_roi_stats.csv --output-dir results
python analysis/06_sentence_coupling.py --data data/processed/joint_supervision_sentence_subject_table.csv --output-dir results
python analysis/07_individual_eye_contrasts.py --metrics results/tables/text_eye_encoding_metrics.csv --output-dir results
```

The submitted source-data CSV files are already included in `source_data/`. To regenerate the manuscript figures from those files:

```bash
python run_reproduce_figures.py
```

## Main claim boundary

The scripts support the manuscript's bounded claim: population sentence-level reading behaviour complements fixed language-model text features for no-individual-input, held-out-subject ROI encoding. They do not support voxel-wise prediction, individual eye-calibrated brain alignment, personalised brain prediction or broad unseen-sentence generalisation.

## Licence and citation

Project-generated code in this repository is released under the MIT License. Third-party resources, including raw fMRI data, raw eye-tracking data, model weights, tokenizer files and ROI parcel masks, remain governed by their original providers' terms and are not relicensed by this repository.

If you use this code or source data, please cite the associated manuscript once available.
