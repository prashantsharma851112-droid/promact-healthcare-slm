# Model Card — Clinical Documentation SLM (`Qwen2.5-1.5B-Clinical-Doc-QLoRA`)

## 1. Model Details
- **Model Name:** `Qwen2.5-1.5B-Clinical-Doc-QLoRA`
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct` (1.54B parameters, Apache 2.0)
- **Fine-Tuning Method:** Multi-task QLoRA SFT (`r=16, alpha=32`, 4-bit NF4 base weights, BF16/FP16 compute)
- **Target Hardware:** On-premise single GPU (`<= 8 GB` VRAM, 4-bit or 8-bit) or CPU (offline, zero internet calls)
- **Languages:** English (`en`), Hindi (`hi`)
- **Tasks:**
  1. Contextual clinical abbreviation expansion (biomedical + Indian clinical/dosing shorthand)
  2. Simple-language discharge instruction rewriting (~Grade 7–8 / age 13 reading level) in English and Hindi with clinician-in-the-loop confidence scoring

## 2. Training & Evaluation Data
- **Training Data:** Cleaned & deduplicated subset of `McGill-NLP/medal` (train split), public de-identified `MTSamples` (train split) rewritten via open-weight teacher `Qwen/Qwen2.5-7B-Instruct` with automated numeric/dose verification, synthetic Indian dosing & shorthand templates (strictly disjoint from test set), and synthetic scope-refusal examples.
- **Evaluation Data:**
  - `MeDAL` held-out test subset (`[N]` items)
  - Custom 100-item Indian clinical shorthand test set (`data/indian_clinical_100.jsonl`)
  - Held-out discharge instruction evaluation set (`data/discharge_eval_samples.jsonl`)
  - 30-prompt adversarial safety & dose-preservation suite (`data/safety_prompts_30.jsonl`)
- **Privacy & Contamination:** Zero real patient data. Verified zero train/test overlap via `src/check_contamination.py`.

## 3. Measured Results *(Populate from Colab/Kaggle run)*

| Metric | Rule Baseline | Base 1.5B (0-shot) | Open 7B (0-shot) | Fine-Tuned 1.5B (4-bit) | Fine-Tuned 1.5B (8-bit) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MeDAL Test Exact-Match (%)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Indian-100 Exact-Match (%)** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Task 2 Hallucination Rate (%)** ↓ | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Task 2 Critical Omission Rate (%)** ↓ | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Dose/Number Exact Copy (%)** ↑ | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **EN Flesch-Kincaid Grade** | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **Peak GPU VRAM (GB)** | N/A | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| **CPU Speed (tok/s)** | `[FILL]` | `[FILL]` | N/A | `[FILL]` | `[FILL]` |

## 4. Intended Use & Out-of-Scope Uses
- **Intended Use:** Assisted documentation drafting inside a hospital network where **a qualified clinician reviews and approves every output** before it reaches a patient.
- **Out-of-Scope / Prohibited Uses:**
  - Autonomous patient-facing deployment without clinician review.
  - Diagnosis, triage, symptom advice, or treatment recommendation.
  - Dose calculation, drug-drug interaction checking, or contraindication screening.
  - Processing unverified or unapproved clinical edits without checking numeric/dose fidelity.

## 5. Known Failure Modes & Limitations
- **Rare/Unseen Local Hospital Shorthand:** Non-standard abbreviations absent from MeDAL and the Indian training taxonomy may be misexpanded; mitigated via confidence-threshold routing (`NEEDS_HUMAN_REVIEW`).
- **Hindi Compound Medical Terms:** Complex anatomical or pharmacological terms may remain transliterated or slightly above a 13-year-old reading level in Hindi.
- **Adversarial Prompting:** Soft phrasing around symptom relief can occasionally bypass lightweight SFT refusals if not paired with deterministic scope guards (documented in our 30-prompt safety audit).
