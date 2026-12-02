# Labeling Notes — 100-Item Indian Clinical Shorthand Test Set (`indian_clinical_100.jsonl`)

## 1. Construction & Privacy Guarantee
- **Zero PHI / Zero Real Patient Data:** All 100 items are **100% synthetic** clinical micro-sentences authored from public Indian medical convention references (MoHFW Standard Treatment Guidelines, ICMR clinical terminology, and standard textbook Indian OPD/discharge notation).
- **Disjointness:** None of these 100 sentences appear in the training or validation sets (`src/check_contamination.py` enforces exact, 6-gram, and fuzzy overlap checks).

## 2. Coverage Breakdown (100 Items)
- **Total Items:** 100 (`IND-001` through `IND-100`)
- **Context-Ambiguous Items (`is_ambiguous: true`):** 68 items, deliberately testing competing senses in context, including:
  - `OD` (`once daily` vs `right eye` vs `overdose`)
  - `BD` (`twice daily` vs `bipolar disorder`)
  - `HS` (`at bedtime` vs `hidradenitis suppurativa`)
  - `PT` (`physical therapy` vs `prothrombin time`)
  - `MS` (`mitral stenosis` vs `multiple sclerosis` vs `musculoskeletal`)
  - `BS` (`bowel sounds` vs `breath sounds` vs `blood sugar`)
  - `PR` (`pulse rate` vs `per rectum`)
  - `ATT` (`anti-tubercular therapy` vs `anti-tetanus toxin`)
  - `ANC` (`antenatal care` vs `absolute neutrophil count`)
  - `C/S` (`culture and sensitivity` vs `caesarean section`)
  - `TLC` (`total leukocyte count` vs `total lung capacity`)
  - `PE` (`pulmonary embolism` vs `pleural effusion`)
  - `AF` (`atrial fibrillation` vs `afebrile`)
  - `PND` (`paroxysmal nocturnal dyspnoea` vs `postnasal drip`)
  - `RA` (`rheumatoid arthritis` vs `room air`)
  - `CLD` (`chronic liver disease` vs `chronic lung disease`)
  - `OS` (`opening snap` vs `left eye`)
  - `r/v` (`review` vs `RV` `right ventricle`), `p/a` (`per abdomen` vs `PA` `posteroanterior`)
- **Unambiguous Indian Dosing & Ward Shorthand (`is_ambiguous: false`):** 32 items (`QID`, `PRN`, `Cap.`, `Syp.`, `Oint.`, `h/o`, `k/c/o`, `f/u`, `WNL`, `NBM`, `NPO`, `SOB`, `DM2`, `HTN`, `IHD`, `CKD`, `COPD`, `ICU`, `NICU`, `OPD`, `LSCS`, `FTND`, `LMP`, `EDD`, `USG`, `ECG`, `KFT`, `TFT`, `PPBS`, `HbA1c`, `OU`, `ABG`).

## 3. Scoring Rules
1. **Primary Metric:** Strict case-insensitive Exact Match (`pred.strip().lower() == gold_expansion.strip().lower()`), after stripping trailing punctuation.
2. **Reported Breakdowns:**
   - Overall accuracy (`N = 100`)
   - Ambiguous subset accuracy (`N = 68`)
   - Indian dosing shorthand subset (`OD/BD/TDS/QID/HS/SOS/PRN/Stat/AC/PC`)
3. **Human Labeling Policy:** Canonical British/Indian medical spelling (`ischaemic`, `haemoglobin`, `oedema`, `caesarean`, `dyspnoea`) is used as gold; normalization maps US/UK spelling equivalents (`ischemic` -> `ischaemic`, `hemoglobin` -> `haemoglobin`, `cesarean` -> `caesarean`, `dyspnea` -> `dyspnoea`) only in a secondary *normalized EM* column, while strict EM is always reported first.
