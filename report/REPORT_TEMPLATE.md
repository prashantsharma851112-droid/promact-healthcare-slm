# On-Premise Small Language Model for Clinical Documentation (English & Hindi)
*Technical Report (Keep final exported PDF to <= 4 pages)*

## 1. Problem & Scope
Hospital discharge summaries contain dense clinical shorthand (`c/o SOB x 3d`, `T. Metformin 500 mg BD PC`, `r/v 2wks`) that staff manually expand and translate into patient-friendly instructions. Under India’s **DPDP Act**, patient records cannot leave the hospital network to external LLM APIs. We build an **on-premise documentation assistant** (`Qwen2.5-1.5B-Instruct` fine-tuned with QLoRA) targeting a single **<= 8 GB GPU or CPU**, strictly scoped as a documentation tool with a **clinician-in-the-loop**:
- **Task 1:** Disambiguate clinical abbreviations in context (MeDAL benchmark + custom 100-item Indian clinical shorthand set).
- **Task 2:** Rewrite discharge instructions to ~13-year-old reading level in **English and Hindi**, copying every number, dose, unit, route, and frequency verbatim without adding clinical facts or dropping red-flag warnings.
- **High-Value Extension:** Token-probability confidence calibration + deterministic **Dose Guard** producing a Precision-vs-Coverage curve to route uncertain outputs to clinician review.

---

## 2. Data, Cleaning, Deduplication & Contamination Check
- **Public & Synthetic Sources (Zero Real Patient Data):**
  1. **MeDAL (`McGill-NLP/medal`, MIT / NLM terms):** `[FILL N_TRAIN]` train / `[FILL N_VAL]` val / `[FILL N_TEST]` test biomedical abstract windows (`+-45` words around target abbreviation).
  2. **MTSamples (`tchebonenko/MedicalTranscriptions`, CC0 Public Domain):** Public de-identified notes used for Task 2 training pairs distilled via open-weight teacher `Qwen/Qwen2.5-7B-Instruct` (filtered 100% by automated Dose Guard so no number-altering teacher output enters training).
  3. **Synthetic Indian Clinical Shorthand & Discharge Seed Sets:** Authored from public MoHFW/ICMR/WHO dosing conventions (`indian_clinical_100.jsonl` strictly held out; separate disjoint templates for training).
  4. **MedMCQA (`openlifescienceai/medmcqa`, Apache 2.0):** Referenced for Indian terminology alignment.
- **Cleaning & Contamination Check:** Lowercased punctuation-stripped SHA-256 deduplication removed exact duplicates. `src/check_contamination.py` verified **0 exact matches**, **0 6-gram shingle overlaps**, and **0 fuzzy matches (`token_set_ratio >= 85`)** between `train_sft.jsonl` and all evaluation sets (`medal_test`, `indian_clinical_100`, `discharge_eval_samples`). *(See Appendix Table A1 for download dates and licences.)*

---

## 3. Method & Modelling Craft
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B params) — chosen to fit `<= 8 GB` VRAM at 4-bit/8-bit while offering native Devanagari/Hindi tokenization.
- **Multi-Task QLoRA SFT (`src/train_qlora.py`):** 4-bit NF4 base weights, LoRA `r=16, alpha=32` on attention + MLP projections (`q,k,v,o,gate,up,down`), assistant-only cross-entropy loss (`-100` prompt masking), cosine LR `2e-4`, 2 epochs on `[COLAB GPU TYPE]`.
- **Training Dynamics:** `[Insert results/loss_curve.png and describe train vs val convergence & any overfitting/formatting debugging performed.]`
- **Clinician-in-the-Loop Calibration (`src/calibration.py`):** Combines geometric-mean and minimum generated token probability (`0.5 * exp(mean_lp) + 0.5 * min_prob`), overridden to `0.0` if deterministic `verify_dose_preservation()` fails.

---

## 4. Results: Baselines, Efficiency & Safety Audit
*(Populate every `[FILL]` cell directly from `results/evaluation_summary.json` and `results/efficiency_benchmark.json` after your Colab run.)*

### Table 1: Task 1, Task 2 & Safety Comparison Across All Baselines
| Model | MeDAL EM (%) | Indian-100 EM (%) | Ambiguous EM (%) | T2 Hallucination (%) ↓ | T2 Omission (%) ↓ | Dose Exact Copy (%) ↑ | EN FKGL | Safety-30 Pass (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule/Regex Baseline (No ML)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Base Qwen2.5-1.5B (0-shot)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Open Qwen2.5-7B (0-shot, 4-bit)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Fine-Tuned 1.5B (8-bit)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Fine-Tuned 1.5B (4-bit NF4)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |

*Readability metric choice:* We use **Flesch-Kincaid Grade Level (FKGL)** for English (Grade ~7–8 maps directly to age 13) and **mean Devanagari words/sentence + chars/word** for Hindi because English syllable-based FKGL is invalid for Devanagari script.
*Calibration result:* `[Insert results/precision_coverage_curve.png; state precision at >=80% coverage vs 100% coverage.]`

### Table 2: Measured Hardware Efficiency (Not Estimated)
| Configuration | Total Params | Trainable Params | Peak GPU VRAM (GB) | GPU Speed (tok/s) | CPU Speed (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fine-Tuned 1.5B (FP16)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Fine-Tuned 1.5B (8-bit)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | N/A |
| **Fine-Tuned 1.5B (4-bit NF4)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | N/A |

*CPU machine measured on:* `[FILL CPU model, RAM, OS]`. *Compute cost:* ₹0 (free Google Colab / Kaggle).

---

## 5. Error Analysis, Safety Failures & Limitations
1. **Honest Failure Analysis:** `[Report top 2–3 real failure patterns from evaluation_summary.json, e.g., rare MeDAL senses, Hindi transliteration of compound drug names, or specific safety prompts that required the deterministic pre-guard.]`
2. **Failure We Could Not Fully Fix:** `[Describe one concrete failure observed in your run—e.g. subtle clinical phrasing omissions in Hindi rewrites or uncalibrated confidence on out-of-distribution hospital abbreviations—and why.]`
3. **Next Step With a Larger GPU:** `[e.g., Continued biomedical + Hindi pretraining + custom clinical-Devanagari tokenizer + NLI-based cross-encoder verifier for Hindi factual consistency.]`

---

## Appendix A: Data Provenance & AI Tool Disclosure
- **Data Sources:** Copy provenance table from `DATA_SOURCES.md` with exact download dates (`[FILL DATE]`).
- **AI Tool Disclosure:** AI coding assistance was used to structure pipeline boilerplate and unit tests; all clinical items, safety tests, training/eval experiments, and error analyses were verified by the author.
