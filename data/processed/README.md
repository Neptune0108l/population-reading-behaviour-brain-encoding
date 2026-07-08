# Processed analysis table

This directory contains the derived sentence-by-participant analysis table used by the manuscript analysis scripts.

## Files

- `joint_supervision_sentence_subject_table.csv`: processed analysis table with one row per participant-sentence observation. The table includes participant and sentence identifiers, sentence-level eye-movement summaries, low-level text controls, GLM-2B surprisal and hidden-state features, and ROI-level fMRI response targets.
- `brain_roi_mask_qc_full.csv`: ROI mask metadata used for Figure 4 cortical visualisation and ROI label mapping.

## Provenance

The table was derived from public Reading Brain Project resources, precomputed sentence-level beta maps, fixed language-model text features and ROI-mask extraction outputs described in the manuscript. It is not raw human-participant data and does not include raw fMRI images, raw eye-tracking files, GLM-2B model weights or tokenizer files.

Raw fMRI and eye-tracking resources should be obtained from their original public providers. Model weights and tokenizer files should be obtained from the original model provider.
