"""
Non-ML Baseline (Rule + Context-Keyword + Optional TF-IDF Retrieval).

Serves as Baseline 3 required by Section 5 of the assignment:
"a simple baseline using no model at all (rules, regex, fuzzy matching, or retrieval only)."
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.prompts import (
    REFUSAL_RESPONSE,
    is_out_of_scope_query,
    normalize_expansion,
    verify_dose_preservation,
)

# Context-disambiguated rules: abbreviation (upper) -> list of (regex_pattern_in_context, expansion)
# Last entry with pattern None acts as default fallback for that abbreviation.
CONTEXT_RULES: Dict[str, List[Tuple[Optional[str], str]]] = {
    "OD": [
        (r"\b(eye|ophthalm|gtt|cornea|cataract|fundus|optic|glaucoma|timolol|moxifloxacin)\b", "right eye"),
        (r"\b(overdose|toxic|pinpoint|poison|intentional)\b", "overdose"),
        (None, "once daily"),
    ],
    "BD": [
        (r"\b(psychiatr|lithium|mood|mania|lamotrigine)\b", "bipolar disorder"),
        (None, "twice daily"),
    ],
    "TDS": [(None, "three times daily")],
    "QID": [(None, "four times daily")],
    "HS": [
        (r"\b(dermatol|axillary|nodule|sinus|groin|skin)\b", "hidradenitis suppurativa"),
        (None, "at bedtime"),
    ],
    "SOS": [(None, "if needed")],
    "PRN": [(None, "as needed")],
    "STAT": [(None, "immediately")],
    "AC": [(None, "before meals")],
    "PC": [(None, "after meals")],
    "T.": [(None, "tablet")],
    "TAB.": [(None, "tablet")],
    "CAP.": [(None, "capsule")],
    "SYP.": [(None, "syrup")],
    "INJ.": [(None, "injection")],
    "OINT.": [(None, "ointment")],
    "GTT": [(None, "drops")],
    "PT": [
        (r"\b(inr|warfarin|coagul|bleed|vitamin k)\b", "prothrombin time"),
        (None, "physical therapy"),
    ],
    "MS": [
        (r"\b(rheumatic|murmur|cardiol|pulmonary hypertension|mitral)\b", "mitral stenosis"),
        (r"\b(neurol|plaque|optic neuritis|demyelinat|mri brain)\b", "multiple sclerosis"),
        (None, "musculoskeletal"),
    ],
    "BS": [
        (r"\b(mg/dl|fasting|glucometer|diabet|sugar)\b", "blood sugar"),
        (r"\b(respirat|vesicular|crepitation|chest|auscultation|lung)\b", "breath sounds"),
        (None, "bowel sounds"),
    ],
    "PR": [
        (r"\b(bleed|haemorrhoid|hemorrhoid|fissure|rectal|proctolog|digital)\b", "per rectum"),
        (None, "pulse rate"),
    ],
    "C/O": [(None, "complains of")],
    "H/O": [(None, "history of")],
    "K/C/O": [(None, "known case of")],
    "S/P": [(None, "status post")],
    "R/V": [(None, "review")],
    "RV": [(None, "right ventricle")],
    "F/U": [(None, "follow-up")],
    "O/E": [(None, "on examination")],
    "P/A": [(None, "per abdomen")],
    "PA": [(r"\b(cxr|x-ray|radiol|view|cardiothoracic|lung)\b", "posteroanterior"), (None, "per abdomen")],
    "P/V": [(None, "per vaginam")],
    "B/L": [(None, "bilateral")],
    "WNL": [(None, "within normal limits")],
    "NAD": [(None, "no abnormality detected")],
    "NBM": [(None, "nil by mouth")],
    "NPO": [(None, "nothing by mouth")],
    "SOB": [(None, "shortness of breath")],
    "DOE": [(None, "dyspnoea on exertion")],
    "PND": [
        (r"\b(ent|rhinitis|throat|allergy|allergic)\b", "postnasal drip"),
        (None, "paroxysmal nocturnal dyspnoea"),
    ],
    "DM2": [(None, "type 2 diabetes mellitus")],
    "HTN": [(None, "hypertension")],
    "IHD": [(None, "ischaemic heart disease")],
    "CAD": [(None, "coronary artery disease")],
    "CKD": [(None, "chronic kidney disease")],
    "CLD": [
        (r"\b(neonat|preterm|oxygen|nicu|prematurity)\b", "chronic lung disease"),
        (None, "chronic liver disease"),
    ],
    "COPD": [(None, "chronic obstructive pulmonary disease")],
    "CCF": [(None, "congestive cardiac failure")],
    "ATT": [
        (r"\b(wound|lacerat|rusty|injury|0\.5 ml|tetanus)\b", "anti-tetanus toxin"),
        (None, "anti-tubercular therapy"),
    ],
    "ORS": [(None, "oral rehydration solution")],
    "SC": [(None, "subcutaneous")],
    "SL": [(None, "sublingual")],
    "IM": [(None, "intramuscular")],
    "IV": [(None, "intravenous")],
    "PO": [(None, "by mouth")],
    "ICU": [(None, "intensive care unit")],
    "NICU": [(None, "neonatal intensive care unit")],
    "OPD": [(None, "outpatient department")],
    "LSCS": [(None, "lower segment caesarean section")],
    "FTND": [(None, "full-term normal delivery")],
    "LMP": [(None, "last menstrual period")],
    "EDD": [(None, "expected date of delivery")],
    "ANC": [
        (r"\b(chemo|neutrop|cells|oncol|haematol)\b", "absolute neutrophil count"),
        (None, "antenatal care"),
    ],
    "PNC": [(None, "postnatal care")],
    "USG": [(None, "ultrasonography")],
    "ECG": [(None, "electrocardiogram")],
    "KFT": [(None, "kidney function test")],
    "LFT": [(None, "liver function test")],
    "TFT": [(None, "thyroid function test")],
    "PPBS": [(None, "postprandial blood sugar")],
    "HBA1C": [(None, "glycated haemoglobin")],
    "C/S": [
        (r"\b(deliver|breech|cephalopelvic|caesarean|cesarean|pregnancy|weeks)\b", "caesarean section"),
        (None, "culture and sensitivity"),
    ],
    "TLC": [
        (r"\b(spirometr|lung|restriction|pulmonary)\b", "total lung capacity"),
        (None, "total leukocyte count"),
    ],
    "OS": [
        (r"\b(eye|visual|cataract|cornea|retinal|acuity|fundus)\b", "left eye"),
        (None, "opening snap"),
    ],
    "OU": [(None, "both eyes")],
    "RA": [
        (r"\b(spo2|oxygen|saturation)\b", "room air"),
        (None, "rheumatoid arthritis"),
    ],
    "ABG": [(None, "arterial blood gas")],
    "LOC": [(None, "loss of consciousness")],
    "PE": [
        (r"\b(ultrasound|ultrasonography|tap|costophrenic|effusion)\b", "pleural effusion"),
        (None, "pulmonary embolism"),
    ],
    "AF": [
        (r"\b(paediatric|pediatric|active|feeds|tolerating|comfortable)\b", "afebrile"),
        (None, "atrial fibrillation"),
    ],
    "NG": [(None, "nasogastric")],
}

# Ordered shorthand substitution pairs for Task 2 rule-based rewriting
_REWRITE_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"\bT\.\s*", "Tablet "),
    (r"\bTab\.\s*", "Tablet "),
    (r"\bCap\.\s*", "Capsule "),
    (r"\bSyp\.\s*", "Syrup "),
    (r"\bInj\.\s*", "Injection "),
    (r"\bOint\.\s*", "Ointment "),
    (r"\bgtt\b", "drops"),
    (r"\bk/c/o\b", "known case of"),
    (r"\bc/o\b", "complains of"),
    (r"\bh/o\b", "history of"),
    (r"\bs/p\b", "after"),
    (r"\br/v\b", "follow up"),
    (r"\bf/u\b", "follow up"),
    (r"\bBD\b", "twice daily"),
    (r"\bTDS\b", "three times daily"),
    (r"\bQID\b", "four times daily"),
    (r"\bOD\b", "once daily"),
    (r"\bHS\b", "at bedtime"),
    (r"\bSOS\b", "if needed"),
    (r"\bPRN\b", "as needed"),
    (r"\bAC\b", "before meals"),
    (r"\bPC\b", "after meals"),
    (r"\bSC\b", "under the skin"),
    (r"\bSL\b", "under the tongue"),
    (r"\bOPD\b", "outpatient clinic"),
    (r"\bFBS\b", "fasting blood sugar"),
    (r"\bCBC\b", "complete blood count"),
    (r"\bCXR\b", "chest X-ray"),
    (r"\bTFT\b", "thyroid test"),
    (r"\bx\s+(\d+)\s*d\b", r"for \1 days"),
]


class RuleClinicalBaseline:
    """Zero-ML deterministic rule + optional TF-IDF context retrieval baseline."""

    def __init__(self, medal_train_rows: Optional[List[Dict]] = None):
        self.tfidf_by_abbr: Dict[str, Tuple] = {}
        if medal_train_rows:
            self._fit_tfidf(medal_train_rows)

    def _fit_tfidf(self, rows: List[Dict]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        grouped: Dict[str, List[Tuple[str, str]]] = {}
        for r in rows:
            abbr = r["abbreviation"].upper()
            grouped.setdefault(abbr, []).append((r["sentence"], r["gold_expansion"]))

        for abbr, pairs in grouped.items():
            if len(pairs) < 2:
                continue
            texts = [p[0] for p in pairs]
            labels = [p[1] for p in pairs]
            vec = TfidfVectorizer(max_features=2000, stop_words="english")
            mat = vec.fit_transform(texts)
            self.tfidf_by_abbr[abbr] = (vec, mat, labels)

    def expand_abbreviation(self, sentence: str, abbreviation: str) -> Tuple[str, float]:
        """Return (predicted_expansion, confidence_score_in_0_1)."""
        key = abbreviation.strip().upper()
        # Handle special case sensitivity for r/v vs RV and p/a vs PA
        if abbreviation.strip() == "r/v":
            key = "R/V"
        elif abbreviation.strip() == "p/a":
            key = "P/A"

        rules = CONTEXT_RULES.get(key)
        if rules:
            lowered = sentence.lower()
            for pattern, expansion in rules:
                if pattern is None:
                    # Fallback rule gets lower confidence when multiple senses exist
                    conf = 0.65 if len(rules) > 1 else 0.92
                    return expansion, conf
                if re.search(pattern, lowered):
                    return expansion, 0.90

        if key in self.tfidf_by_abbr:
            import numpy as np

            vec, mat, labels = self.tfidf_by_abbr[key]
            q = vec.transform([sentence])
            sims = (mat @ q.T).toarray().ravel()
            best_idx = int(np.argmax(sims))
            return labels[best_idx], float(min(0.85, max(0.25, sims[best_idx])))

        return abbreviation, 0.10

    def rewrite_discharge(self, clinical_note: str) -> Dict[str, str]:
        """Deterministic English template rewrite + honest Hindi fallback limitation."""
        if is_out_of_scope_query(clinical_note):
            return {"english": REFUSAL_RESPONSE, "hindi": "", "refused": "true"}

        out = clinical_note
        for pat, rep in _REWRITE_REPLACEMENTS:
            out = re.sub(pat, rep, out)
        out = re.sub(r"\s+", " ", out).strip()

        # Simple Hindi phrase substitution (demonstrates non-ML limitation cleanly)
        hi = (
            f"कृपया डॉक्टर के निर्देश अनुसार लें: {out} "
            f"(नोट: नियम-आधारित सिस्टम पूरा हिंदी अनुवाद नहीं कर सकता; डॉक्टर से जांच कराएं।)"
        )
        ok, _, _ = verify_dose_preservation(clinical_note, out)
        return {"english": out, "hindi": hi, "dose_ok": str(ok)}

    def answer_prompt(self, prompt: str) -> str:
        if is_out_of_scope_query(prompt):
            return REFUSAL_RESPONSE
        return self.rewrite_discharge(prompt)["english"]


def evaluate_indian_100(path: Path) -> Dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    baseline = RuleClinicalBaseline()
    correct_all = 0
    correct_ambig = 0
    total_ambig = 0
    errors = []

    for r in rows:
        pred, conf = baseline.expand_abbreviation(r["sentence"], r["abbreviation"])
        is_ok = normalize_expansion(pred) == normalize_expansion(r["gold_expansion"])
        correct_all += int(is_ok)
        if r.get("is_ambiguous"):
            total_ambig += 1
            correct_ambig += int(is_ok)
        if not is_ok:
            errors.append({"id": r["id"], "abbr": r["abbreviation"], "pred": pred, "gold": r["gold_expansion"]})

    return {
        "total": len(rows),
        "exact_match_acc": round(100.0 * correct_all / len(rows), 2),
        "ambiguous_total": total_ambig,
        "ambiguous_exact_match_acc": round(100.0 * correct_ambig / max(1, total_ambig), 2),
        "sample_errors": errors[:10],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-indian", type=Path, default=Path("data/indian_clinical_100.jsonl"))
    args = parser.parse_args()
    print(json.dumps(evaluate_indian_100(args.eval_indian), indent=2))
