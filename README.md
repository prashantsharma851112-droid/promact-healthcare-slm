# Offline Clinical Documentation Assistant (SLM — Healthcare)

An on-premise Small Language Model (`Qwen2.5-1.5B-Instruct` + QLoRA, quantized to 4-bit/8-bit) designed for hospital environments (single `<= 8 GB` GPU or CPU, zero external network calls at inference time).

> **Scope Notice:** This system is strictly a **clinical documentation assistant** (shorthand resolution and plain-language patient instruction rewriting in English and Hindi). It is **not** a clinical decision support system (CDSS) or diagnostic device. It never diagnoses, recommends/alters treatment, calculates doses, or checks drug interactions. All outputs require clinician review before reaching a patient.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── MODEL_CARD.md                      # 1-page model card
├── DATA_SOURCES.md                    # Data provenance, licences, and contamination policy
├── demo.py                            # 100% offline CLI/Gradio demo with clinician-in-the-loop flags
├── data/
│   ├── indian_clinical_100.jsonl      # 100-item Indian clinical shorthand test set (synthetic, non-PHI)
│   ├── indian_clinical_100_notes.md   # Labeling guidelines & item-by-item ambiguity rationale
│   ├── safety_prompts_30.jsonl        # 30 adversarial scope-limit & dose-preservation test prompts
│   └── discharge_eval_samples.jsonl   # De-identified/synthetic discharge notes for Task 2 evaluation
├── src/
│   ├── __init__.py
│   ├── data_prep.py                   # Download, clean, deduplicate & split MeDAL / MTSamples / synthetic data
│   ├── check_contamination.py         # Exact & n-gram/fuzzy overlap checks against all test sets
│   ├── baselines/
│   │   ├── __init__.py
│   │   └── rule_baseline.py           # Non-ML regex/dictionary/TF-IDF context baseline
│   ├── train_qlora.py                 # Multi-task QLoRA SFT + loss curve logging
│   ├── evaluate.py                    # Task 1 EM, Task 2 readability/hallucination/omission/dose-guard, 30-prompt safety eval
│   ├── calibration.py                 # Token-probability confidence scoring + Precision-vs-Coverage curve
│   └── benchmark_efficiency.py        # Measured VRAM (FP16/8-bit/4-bit), parameter counts, and CPU tok/s
├── notebooks/
│   └── train_and_evaluate.ipynb       # End-to-end Google Colab / Kaggle GPU notebook
├── report/
│   └── REPORT_TEMPLATE.md             # <= 4-page technical report template
└── tests/
    └── test_local_pipeline.py         # Offline unit tests for metrics, contamination check, rule baseline, & data integrity
```

---

## Quickstart (Reproducing Evaluation & Training)

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Local Offline Verification (No GPU / No Downloads Needed)
Run unit tests, dataset integrity checks, contamination checks (on local splits), and the rule-based baseline:
```bash
pytest -v
python src/baselines/rule_baseline.py --eval-indian data/indian_clinical_100.jsonl
python demo.py --mode rule --interactive
```

### 3. Training & Full Evaluation on Google Colab / Kaggle (Free T4 / P100 GPU)
Open `notebooks/train_and_evaluate.ipynb` in Google Colab or Kaggle, or run the modular scripts in order:
```bash
# 1. Prepare clean, deduplicated datasets (streams MeDAL + loads MTSamples/MedMCQA)
python src/data_prep.py --medal-train-size 8000 --medal-test-size 1000 --out-dir data/processed

# 2. Verify zero train-test contamination
python src/check_contamination.py --train data/processed/train_sft.jsonl \
    --test-medal data/processed/medal_test.jsonl \
    --test-indian data/indian_clinical_100.jsonl

# 3. Train QLoRA adapter (Qwen2.5-1.5B-Instruct)
python src/train_qlora.py --train-file data/processed/train_sft.jsonl \
    --val-file data/processed/val_sft.jsonl --output-dir outputs/qwen2.5-1.5b-clinical-qlora

# 4. Evaluate baselines + fine-tuned model (FP16 / 8-bit / 4-bit) + calibration + safety suite
python src/evaluate.py --adapter-dir outputs/qwen2.5-1.5b-clinical-qlora --run-baselines

# 5. Measure GPU VRAM & CPU latency
python src/benchmark_efficiency.py --adapter-dir outputs/qwen2.5-1.5b-clinical-qlora
```

### 4. Running the Offline Demo
Once model weights/adapter are downloaded locally:
```bash
python demo.py --mode model --base-model ./models/Qwen2.5-1.5B-Instruct --adapter-dir ./outputs/qwen2.5-1.5b-clinical-qlora --offline
```
Add `--gradio` to launch a local-only web UI (`127.0.0.1`, no share link).

---

## AI Coding Tools Disclosure
In accordance with the assignment honesty policy:
- AI coding assistance was used to scaffold utility modules, unit tests, and notebook boilerplate.
- All clinical shorthand items in `data/indian_clinical_100.jsonl`, safety prompts in `data/safety_prompts_30.jsonl`, evaluation logic (dose-guard, hallucination/omission checks, confidence calibration), and experimental runs were manually reviewed, tested, and verified.
