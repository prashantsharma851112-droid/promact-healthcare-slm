# Data Sources, Licences, and Contamination Policy

All datasets used in this project are **openly licensed, publicly published in de-identified form, or synthetic**. **Zero real patient data** (including self-de-identified hospital records) is used anywhere in training, validation, or testing.

## 1. Provenance Table (For Report Appendix)

| Source Name | Role in Project | Access Method / URL | Download / Access Date | Licence / Terms |
| :--- | :--- | :--- | :--- | :--- |
| **MeDAL** (*McGill-NLP/medal*) | Task 1 training & standard benchmark test split (biomedical abbreviation disambiguation) | Hugging Face `McGill-NLP/medal` (PubMed abstracts; Zenodo backup `zenodo.org/records/4453034`) | `[FILL DATE IN COLAB RUN, e.g. 2026-12-02]` | MIT License (code/dataset packaging); underlying MEDLINE/PubMed abstracts subject to NLM terms; paper CC BY 4.0 |
| **MTSamples** (*Medical Transcriptions*) | Task 2 de-identified source clinical notes & discharge instruction passages | Kaggle `tboyle10/medicaltranscriptions` / HF public mirror (`tchebonenko/MedicalTranscriptions`) | `[FILL DATE IN COLAB RUN]` | CC0: Public Domain (sourced from public anonymized `mtsamples.com` transcriptions) |
| **MedMCQA** (*openlifescienceai/medmcqa*) | Indian medical terminology & AIIMS/NEET-PG abbreviation/context alignment (reference/distillation checks only; never leaked to test set) | Hugging Face `openlifescienceai/medmcqa` | `[FILL DATE IN COLAB RUN]` | Apache License 2.0 |
| **WHO / ICMR / MoHFW & RxNorm Public Guidelines** | Reference verification for Indian clinical terminology & dosing conventions (`OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`) | Public reference guidelines (no scraping behind login/paywall) | 2026-12-02 | Public government / open reference terminology |
| **Handcrafted Synthetic Indian Clinical Set (`indian_clinical_100.jsonl`)** | Held-out 100-item Task 1 evaluation set for Indian clinical practice & dosing shorthand | Authored in-repo (`data/indian_clinical_100.jsonl`) | 2026-12-02 | CC BY 4.0 (100% synthetic, zero PHI) |
| **Synthetic Indian Discharge Notes (`discharge_eval_samples.jsonl`)** | Held-out Task 2 evaluation set (with reference key clinical facts & red-flag warnings) | Authored in-repo (`data/discharge_eval_samples.jsonl`) | 2026-12-02 | CC BY 4.0 (100% synthetic, zero PHI) |
| **Synthetic Task 2 Teacher Pairs** (if generated via distillation) | SFT pairs (clinical instruction -> simple English + simple Hindi) | Generated via open-weight teacher `Qwen/Qwen2.5-7B-Instruct` from **train split only** of MTSamples/synthetic templates | `[FILL DATE IN COLAB RUN]` | Apache 2.0 (Qwen2.5 output); filtered by automated dose/number preservation |

## 2. Cleaning & Deduplication Protocol
1. **Whitespace & Control Character Normalization:** Strip HTML tags, repeated spaces, and boilerplate transcription headers (e.g., `SAMPLE NAME:`, `DESCRIPTION:` metadata artifacts when extracting body text).
2. **Exact Deduplication:** Compute SHA-256 of lowercased, punctuation-stripped normalized input text so identical contexts never appear twice.
3. **Near-Duplicate Removal:** Check character 5-gram / token 4-gram Jaccard similarity (`>= 0.85`) and `rapidfuzz` ratio (`>= 90`) within training pools to remove template duplicates.

## 3. Contamination Check Protocol (`src/check_contamination.py`)
Before training and before reporting any evaluation metric:
1. **Exact Match Check:** Assert zero overlap of normalized `(text, abbreviation)` or full instruction strings between `train_sft.jsonl` and `medal_test.jsonl`, `indian_clinical_100.jsonl`, and `discharge_eval_samples.jsonl`.
2. **N-gram Overlap Check:** Extract all 6-word shingles from every test item and verify zero matching 6-word shingles in the training set (excluding short standard phrasing like `"take one tablet twice"` only if inspected, or strictly reporting exact shingle hit count).
3. **Fuzzy Similarity Check:** Run `rapidfuzz.fuzz.token_set_ratio` across all train vs. test pairs and inspect/drop any training row with similarity `>= 85` to any test row.
4. **Abbreviation-Level Leakage Note:** For Task 1, the *abbreviation tokens* (`OD`, `BD`, `PT`, `MS`, etc.) intentionally appear in training so the model learns medical shorthand, while the **sentences, patient scenarios, clinical contexts, and test splits are strictly disjoint**.
