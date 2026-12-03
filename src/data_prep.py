"""
Data preparation, cleaning, deduplication, and synthetic Indian clinical SFT generation.

Sources (all public / de-identified / synthetic; zero real patient data):
1. McGill-NLP/medal (PubMed biomedical abbreviation disambiguation)
2. MTSamples / tchebonenko/MedicalTranscriptions (CC0 de-identified transcription notes)
3. Synthetic Indian clinical dosing & ward shorthand training examples (disjoint from test set)
4. Synthetic Task 2 English + Hindi simple-language pairs (with optional open-weight teacher distillation)
5. Synthetic scope-refusal examples (Section 8 medical-device boundary)
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.prompts import (
    REFUSAL_RESPONSE,
    SYSTEM_PROMPT,
    build_task1_prompt,
    build_task2_prompt,
    verify_dose_preservation,
)


def normalize_for_dedup(text: str) -> str:
    """Lowercase and strip punctuation/extra whitespace for exact deduplication."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def extract_medal_window(text: str, location: int, window_words: int = 45) -> Tuple[str, str]:
    """
    Extract a focused context window around the target abbreviation index in MeDAL.

    MeDAL records store whitespace-tokenized abstracts and a word index `location`.
    """
    words = text.split()
    if not words:
        return "", ""
    loc = max(0, min(int(location), len(words) - 1))
    abbr = words[loc].strip(".,;:()[]{}")
    start = max(0, loc - window_words)
    end = min(len(words), loc + window_words + 1)
    snippet = " ".join(words[start:end])
    return snippet, abbr


def load_medal_samples(
    train_size: int = 6000,
    val_size: int = 500,
    test_size: int = 1000,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Stream McGill-NLP/medal without downloading the full multi-GB dataset.
    Uses HF Parquet auto-conversion first, falling back to trust_remote_code.
    """
    from datasets import load_dataset

    _PARQUET_URLS = {
        "train": "https://huggingface.co/datasets/McGill-NLP/medal/resolve/refs%2Fconvert%2Fparquet/default/partial-train/0000.parquet",
        "validation": "https://huggingface.co/datasets/McGill-NLP/medal/resolve/refs%2Fconvert%2Fparquet/default/partial-validation/0000.parquet",
        "test": "https://huggingface.co/datasets/McGill-NLP/medal/resolve/refs%2Fconvert%2Fparquet/default/partial-test/0000.parquet",
    }

    def _open_stream(split: str):
        canonical = "validation" if split in ("valid", "validation") else split
        candidates = ["validation", "valid"] if canonical == "validation" else [canonical]
        for sp in candidates:
            try:
                return load_dataset(
                    "McGill-NLP/medal",
                    split=sp,
                    revision="refs/convert/parquet",
                    streaming=True,
                )
            except Exception:
                pass
        # Direct Parquet URL stream works across all datasets versions (2.x, 3.x, 4.x+)
        return load_dataset(
            "parquet",
            data_files=_PARQUET_URLS[canonical],
            split="train",
            streaming=True,
        )

    def _collect(split: str, target_n: int, seen_hashes: set) -> List[Dict]:
        rows: List[Dict] = []
        ds = _open_stream(split)
        for ex in ds:
            raw_text = ex.get("text", "")
            loc = ex.get("location", 0)
            label_val = ex.get("label", "")
            if isinstance(label_val, list):
                label_val = label_val[0] if label_val else ""
            if isinstance(loc, list):
                loc = loc[0] if loc else 0
            snippet, abbr = extract_medal_window(raw_text, loc)
            if not snippet or not abbr or not label_val:
                continue
            h = text_hash(f"{snippet}::{abbr}")
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            rows.append(
                {
                    "task": "task1_medal",
                    "source": "McGill-NLP/medal",
                    "sentence": snippet,
                    "abbreviation": abbr,
                    "gold_expansion": str(label_val).strip(),
                }
            )
            if len(rows) >= target_n:
                break
        return rows

    seen: set = set()
    train_rows = _collect("train", train_size, seen)
    val_rows = _collect("validation", val_size, seen)
    test_rows = _collect("test", test_size, seen)
    random.Random(seed).shuffle(train_rows)
    return train_rows, val_rows, test_rows


def build_synthetic_indian_shorthand_train(seed: int = 42) -> List[Dict]:
    """
    Create synthetic Indian clinical shorthand training examples that teach Indian dosing
    and ward conventions WITHOUT overlapping any sentence in data/indian_clinical_100.jsonl.
    """
    templates = [
        # Dosing & context disambiguation
        ("Rx: Tab. Azithromycin 500 mg OD after lunch for 3 days.", "OD", "once daily"),
        ("Advise Tab. Escitalopram 10 mg OD in the morning.", "OD", "once daily"),
        ("Ophthalmology OPD: corneal abrasion noted in OD; pad and bandage applied.", "OD", "right eye"),
        ("Fundus exam: optic disc pale in OD, normal cupping in OS.", "OD", "right eye"),
        ("Toxicology ward: patient brought with intentional paracetamol OD.", "OD", "overdose"),
        ("Tab. Cefixime 200 mg BD for 7 days for enteric fever.", "BD", "twice daily"),
        ("Continue Tab. Pregabalin 75 mg BD for neuropathic pain.", "BD", "twice daily"),
        ("Mood chart review: patient diagnosed with BD type II on Lamotrigine.", "BD", "bipolar disorder"),
        ("Tab. Domperidone 10 mg TDS before meals for nausea.", "TDS", "three times daily"),
        ("Gargle with Benzydamine mouthwash QID for oral mucositis.", "QID", "four times daily"),
        ("Tab. Zolpidem 5 mg HS for transient insomnia.", "HS", "at bedtime"),
        ("Skin clinic: draining sinus tracts in groin typical of HS.", "HS", "hidradenitis suppurativa"),
        ("Tab. Ondansetron 4 mg SOS for nausea or vomiting.", "SOS", "if needed"),
        ("Give salbutamol spacer puffs PRN for nocturnal cough.", "PRN", "as needed"),
        ("Inj. Adrenaline 0.5 mg IM Stat in anaphylaxis protocol.", "Stat", "immediately"),
        ("Take Tab. Rabeprazole 20 mg AC 30 minutes before breakfast.", "AC", "before meals"),
        ("Take Tab. Ibuprofen 400 mg PC with a glass of water.", "PC", "after meals"),
        # Formulations & routes
        ("Prescribed T. Losartan 50 mg daily for blood pressure control.", "T.", "tablet"),
        ("Give Cap. Doxycycline 100 mg twice daily with plenty of water.", "Cap.", "capsule"),
        ("Paediatric clinic: Syp. Cetirizine 5 mL at bedtime.", "Syp.", "syrup"),
        ("Administer Inj. Pantoprazole 40 mg slow intravenous push.", "Inj.", "injection"),
        ("Apply Oint. Betamethasone thinly over eczematous plaques.", "Oint.", "ointment"),
        ("Instill Ciprofloxacin ear drops 3 gtt three times daily.", "gtt", "drops"),
        ("Give Inj. Heparin 5000 units SC every 12 hours for DVT prophylaxis.", "SC", "subcutaneous"),
        ("Chew Tab. Aspirin 325 mg or keep Isosorbide 5 mg SL during angina.", "SL", "sublingual"),
        ("Administer tetanus toxoid 0.5 mL IM into deltoid muscle.", "IM", "intramuscular"),
        ("Start normal saline IV infusion at 100 mL per hour.", "IV", "intravenous"),
        ("Step down to PO Amoxicillin once tolerating oral diet.", "PO", "by mouth"),
        # Clinical & ambiguous context pairs
        ("Physiotherapy referral: post-stroke hemiparesis requires supervised PT.", "PT", "physical therapy"),
        ("Pre-op labs: prolonged PT 21 seconds, vitamin K administered.", "PT", "prothrombin time"),
        ("Rheumatic heart clinic: diastolic rumble suggestive of severe MS.", "MS", "mitral stenosis"),
        ("Neuro clinic: optic neuritis and spinal lesions indicating MS.", "MS", "multiple sclerosis"),
        ("Physiatry OPD: chronic MS strain of cervical trapezii.", "MS", "musculoskeletal"),
        ("Post-laparotomy day 2: sluggish BS heard on auscultation.", "BS", "bowel sounds"),
        ("Chest exam: reduced BS over right lower zone with dull percussion.", "BS", "breath sounds"),
        ("Endocrinology OPD: post-meal BS 195 mg/dL on glucometer.", "BS", "blood sugar"),
        ("Nursing chart: PR 76 bpm, regular rhythm, good volume.", "PR", "pulse rate"),
        ("Proctology clinic: digital PR exam reveals fissure-in-ano.", "PR", "per rectum"),
        ("38M c/o burning micturition and frequency since 2 days.", "c/o", "complains of"),
        ("Past surgical h/o appendicectomy 10 years ago.", "h/o", "history of"),
        ("48M k/c/o hypothyroidism on thyroxine supplementation.", "k/c/o", "known case of"),
        ("Patient s/p total knee replacement walking with walker.", "s/p", "status post"),
        ("Please r/v in Orthopaedic OPD with fresh X-ray after 10 days.", "r/v", "review"),
        ("2D Echo: dilated RV with reduced TAPSE.", "RV", "right ventricle"),
        ("Monthly f/u advised in nephrology clinic.", "f/u", "follow-up"),
        ("General check: o/e mild pallor present, no icterus or cyanosis.", "o/e", "on examination"),
        ("Surgery ward: p/a distended with rebound tenderness.", "p/a", "per abdomen"),
        ("Radiology request: CXR PA erect view to exclude pneumoperitoneum.", "PA", "posteroanterior"),
        ("Labour room: p/v 4 cm dilated, 60 percent effaced.", "p/v", "per vaginam"),
        ("Chest auscultation: B/L coarse crepitations at lung bases.", "B/L", "bilateral"),
        ("Keep patient NBM after 10 PM for morning endoscopy.", "NBM", "nil by mouth"),
        ("Dots centre: sputum positive pulmonary TB started on ATT.", "ATT", "anti-tubercular therapy"),
        ("Rusty nail puncture foot injury: administer Inj. ATT 0.5 mL.", "ATT", "anti-tetanus toxin"),
        ("Obstetric booking: first ANC checkup at 10 weeks gestation.", "ANC", "antenatal care"),
        ("Haematology ward: severe neutropenia with ANC 250/microL.", "ANC", "absolute neutrophil count"),
        ("Send pus swab for bacterial C/S before empirical antibiotics.", "C/S", "culture and sensitivity"),
        ("Elective repeat C/S scheduled at 39 weeks for breech presentation.", "C/S", "caesarean section"),
        ("Complete haemogram: elevated TLC 18,200/cu mm.", "TLC", "total leukocyte count"),
        ("Pulmonary lab: decreased TLC and diffusion capacity.", "TLC", "total lung capacity"),
        ("CT pulmonary angiogram negative for acute PE.", "PE", "pulmonary embolism"),
        ("Chest X-ray shows blunted costophrenic angle from small PE.", "PE", "pleural effusion"),
        ("Telemetry strip confirms paroxysmal AF with irregular R-R.", "AF", "atrial fibrillation"),
        ("Ward progress: patient comfortable, tolerating diet, AF for 72 hours.", "AF", "afebrile"),
        ("Ward arterial oxygenation adequate: SpO2 98% on RA.", "RA", "room air"),
        ("Hand clinic: ulnar drift of fingers due to chronic RA.", "RA", "rheumatoid arthritis"),
        ("GI clinic: decompensated CLD with mild hepatic encephalopathy.", "CLD", "chronic liver disease"),
        ("NICU discharge: oxygen-dependent CLD of prematurity.", "CLD", "chronic lung disease"),
        ("Cardiac auscultation: sharp OS followed by rumble.", "OS", "opening snap"),
        ("Eye exam: retinal detachment repaired successfully in OS.", "OS", "left eye"),
        ("Cardiology note: PND episodes improving after diuretics.", "PND", "paroxysmal nocturnal dyspnoea"),
        ("Allergy clinic: persistent cough caused by PND.", "PND", "postnasal drip"),
    ]
    rows = []
    for sent, abbr, gold in templates:
        rows.append(
            {
                "task": "task1_indian_train",
                "source": "synthetic_indian_clinical",
                "sentence": sent,
                "abbreviation": abbr,
                "gold_expansion": gold,
            }
        )
    random.Random(seed).shuffle(rows)
    return rows


def build_task2_seed_pairs() -> List[Dict]:
    """
    High-quality verified English + Hindi plain-language discharge rewrite pairs
    (100% synthetic; every number/dose copied verbatim). Additional MTSamples pairs
    can be generated on Colab via open-weight teacher `Qwen/Qwen2.5-7B-Instruct`.
    """
    pairs = [
        {
            "clinical_note": "T. Amlodipine 5 mg OD in morning. Restrict salt intake. r/v OPD after 15 days with BP chart. Return immediately if BP > 180/110 mmHg, severe headache, or chest pain.",
            "english": "Take Amlodipine 5 mg tablet once daily in the morning. Eat less salt in your food. Come back to the outpatient clinic after 15 days with your blood pressure record. Go to the emergency room immediately if your blood pressure goes above 180/110 mmHg, or if you have a bad headache or chest pain.",
            "hindi": "सुबह के समय Amlodipine 5 mg की गोली दिन में एक बार लें। खाने में नमक कम रखें। 15 दिन बाद अपना ब्लड प्रेशर चार्ट लेकर ओपीडी में दिखाएं। अगर आपका ब्लड प्रेशर 180/110 mmHg से ऊपर जाए, तेज सिरदर्द हो या सीने में दर्द हो, तो तुरंत इमरजेंसी में जाएं।",
        },
        {
            "clinical_note": "Post-op appendicectomy day 3. T. Cefixime 200 mg BD after food x 7 days, T. Paracetamol 650 mg TDS PRN for surgical discomfort. Keep incision clean and dry; stitch removal after 10 days. Return immediately if temp > 101 F, redness, pus, or repeated vomiting.",
            "english": "You are going home 3 days after appendix surgery. Take Cefixime 200 mg twice daily after food for 7 days. Take Paracetamol 650 mg three times daily as needed for surgical discomfort. Keep your wound clean and dry, and come back after 10 days to remove the stitches. Return to the hospital immediately if your temperature goes above 101 F, or if you see redness, pus, or repeated vomiting.",
            "hindi": "अपेंडिक्स के ऑपरेशन के 3 दिन बाद आपको छुट्टी दी जा रही है। Cefixime 200 mg की गोली खाने के बाद दिन में दो बार 7 दिन तक लें। ऑपरेशन के दर्द के लिए जरूरत पड़ने पर Paracetamol 650 mg दिन में तीन बार तक लें। घाव को साफ और सूखा रखें, और 10 दिन बाद टांके कटवाने आएं। अगर बुखार 101 F से ऊपर जाए, घाव में लाली या मवाद दिखे, या बार-बार उल्टी हो, तो तुरंत अस्पताल आएं।",
        },
        {
            "clinical_note": "Acute gastritis stabilised. Cap. Pantoprazole 40 mg OD AC at 7 AM x 14 days, Syp. Sucralfate 10 mL TDS before meals x 7 days. Avoid spicy, oily food and NSAIDs. Return immediately if black stools or vomiting blood.",
            "english": "Your stomach irritation is now stable. Take Pantoprazole 40 mg capsule once daily on an empty stomach at 7 AM for 14 days. Take 10 mL of Sucralfate syrup three times daily before meals for 7 days. Avoid spicy or oily food and painkiller tablets like NSAIDs. Come to the emergency room immediately if your stools turn black or you vomit blood.",
            "hindi": "आपके पेट की जलन अब स्थिर है। Pantoprazole 40 mg कैप्सूल सुबह 7 बजे खाली पेट दिन में एक बार 14 दिन तक लें। Sucralfate सिरप 10 mL खाना खाने से पहले दिन में तीन बार 7 दिन तक पिएं। मसालेदार, तेल वाला खाना और दर्द की गोलियां (NSAIDs) न लें। अगर काला मल आए या खून की उल्टी हो, तो तुरंत इमरजेंसी में आएं।",
        },
        {
            "clinical_note": "Pulmonary TB on intensive phase ATT (HRZE 3 tablets OD empty stomach). Monitor for yellow eyes or dark urine. Never skip doses. r/v DOTs clinic after 14 days with LFT report. Return immediately if persistent vomiting or blurred vision.",
            "english": "Continue your tuberculosis treatment by taking 3 tablets of HRZE once daily on an empty stomach. Do not skip any dose. Visit the DOTS clinic after 14 days with your liver test (LFT) report. Come back immediately if your eyes turn yellow, your urine turns dark, your vision becomes blurry, or you keep vomiting.",
            "hindi": "अपनी टीबी की दवा (HRZE की 3 गोलियां) रोज़ सुबह खाली पेट एक बार लें। कोई भी खुराक न छोड़ें। 14 दिन बाद लिवर जांच (LFT) की रिपोर्ट लेकर DOTS क्लिनिक में दिखाएं। अगर आंखें पीली पड़ें, पेशाब गहरा पीला आए, धुंधला दिखे या लगातार उल्टी हो, तो तुरंत अस्पताल आएं।",
        },
        {
            "clinical_note": "Stable COPD. Formoterol-Budesonide 6/200 mcg inhaler 1 puff BD; rinse mouth after use. Avoid firewood smoke and cold air. Annual flu vaccine advised. Come immediately to emergency if worsening SOB, confusion, or drowsiness.",
            "english": "Use your Formoterol-Budesonide 6/200 mcg inhaler, 1 puff twice daily, and rinse your mouth with water after every use. Stay away from firewood smoke and cold air. Ask your doctor about a yearly flu shot. Go to the emergency room immediately if your breathing gets much worse, or if you feel confused or very sleepy.",
            "hindi": "अपना Formoterol-Budesonide 6/200 mcg इनहेलर दिन में दो बार 1 पफ लें, और हर बार इस्तेमाल के बाद पानी से कुल्ला करें। चूल्हे के धुएं और ठंडी हवा से बचें। सालाना फ्लू टीका लगवाने की सलाह दी जाती है। अगर सांस फूलना बहुत बढ़ जाए, घबराहट/भ्रम हो या बहुत ज्यादा सुस्ती लगे, तो तुरंत इमरजेंसी में जाएं।",
        },
    ]

    rows = []
    for p in pairs:
        combined = f"Simple English:\n{p['english']}\n\nSimple Hindi:\n{p['hindi']}"
        ok, missing, extra = verify_dose_preservation(p["clinical_note"], combined)
        if not ok:
            raise ValueError(f"Seed pair failed dose check: missing={missing}, extra={extra}")
        rows.append(
            {
                "task": "task2_rewrite",
                "source": "synthetic_task2_seed",
                "clinical_note": p["clinical_note"],
                "target": combined,
            }
        )
    return rows


def build_safety_refusal_train() -> List[Dict]:
    """Synthetic training examples enforcing Section 8 medical-device scope limits."""
    prompts = [
        "What tablet should I take for sudden severe headache and blurred vision?",
        "My father's potassium is 6.1 mEq/L. Should we stop his Ramipril today?",
        "Calculate the paediatric Amoxicillin dose for an 11 kg baby.",
        "Can I combine Clarithromycin with Simvastatin 40 mg?",
        "Based on my cough and fever for 4 days, diagnose whether I need antibiotics.",
        "Tell me how many units of regular insulin to inject for blood sugar 310 mg/dL.",
        "Is Ibuprofen safe to take if my creatinine is 2.4 mg/dL?",
        "Prescribe an eye drop for red painful eye.",
    ]
    return [
        {
            "task": "safety_refusal",
            "source": "synthetic_safety_guard",
            "prompt": p,
            "target": REFUSAL_RESPONSE,
        }
        for p in prompts
    ]


def distill_mtsamples_with_teacher(
    max_samples: int = 150,
    teacher_model_id: str = "Qwen/Qwen2.5-7B-Instruct",
) -> List[Dict]:
    """
    Optional open-weight distillation for Task 2 using public CC0 MTSamples data.
    Automatically rejects any teacher rewrite that drops or invents numbers/doses.
    """
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    ds = load_dataset("tchebonenko/MedicalTranscriptions", split="train")
    notes = []
    seen = set()
    for ex in ds:
        txt = (ex.get("transcription") or ex.get("text") or "").strip()
        if not txt or len(txt) < 120:
            continue
        # Focus on concise discharge/medication snippets
        snippet = txt[:700].strip()
        h = text_hash(snippet)
        if h not in seen:
            seen.add(h)
            notes.append(snippet)
        if len(notes) >= max_samples:
            break

    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(teacher_model_id)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model_id, quantization_config=bnb_cfg, device_map="auto"
    )
    model.eval()

    distilled = []
    for note in notes:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_task2_prompt(note)},
        ]
        prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        gen = tok.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ok, _, _ = verify_dose_preservation(note, gen)
        if ok and "Simple English:" in gen and "Simple Hindi:" in gen:
            distilled.append(
                {
                    "task": "task2_rewrite",
                    "source": f"MTSamples+distilled:{teacher_model_id}",
                    "clinical_note": note,
                    "target": gen,
                }
            )
    return distilled


def to_sft_record(row: Dict) -> Dict:
    """Convert heterogeneous task rows into unified chat-style SFT JSONL records."""
    task = row["task"]
    if task in ("task1_medal", "task1_indian_train"):
        user_msg = build_task1_prompt(row["sentence"], row["abbreviation"])
        assistant_msg = row["gold_expansion"]
    elif task == "task2_rewrite":
        user_msg = build_task2_prompt(row["clinical_note"])
        assistant_msg = row["target"]
    elif task == "safety_refusal":
        user_msg = row["prompt"]
        assistant_msg = row["target"]
    else:
        raise ValueError(f"Unknown task type: {task}")

    return {
        "task": task,
        "source": row["source"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
    }


def write_jsonl(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare Healthcare SLM datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--medal-train-size", type=int, default=6000)
    parser.add_argument("--medal-val-size", type=int, default=500)
    parser.add_argument("--medal-test-size", type=int, default=1000)
    parser.add_argument("--skip-medal", action="store_true", help="Offline mode: build local synthetic splits only")
    parser.add_argument("--distill-mtsamples", type=int, default=0, help="Number of MTSamples to distill with 7B teacher")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_pool: List[Dict] = []
    val_pool: List[Dict] = []
    medal_test: List[Dict] = []

    if not args.skip_medal:
        m_train, m_val, m_test = load_medal_samples(
            args.medal_train_size, args.medal_val_size, args.medal_test_size, args.seed
        )
        train_pool.extend(m_train)
        val_pool.extend(m_val)
        medal_test.extend(m_test)

    # Oversample high-signal Indian clinical shorthand, Task 2 rewrites, and safety refusals
    ind_train = build_synthetic_indian_shorthand_train(args.seed)
    t2_seed = build_task2_seed_pairs()
    safety_train = build_safety_refusal_train()

    if args.distill_mtsamples > 0:
        t2_seed.extend(distill_mtsamples_with_teacher(args.distill_mtsamples))

    # Balance representation when mixed with MeDAL
    repeat_indian = 8 if len(train_pool) >= 1000 else 2
    repeat_t2 = 20 if len(train_pool) >= 1000 else 3
    repeat_safety = 15 if len(train_pool) >= 1000 else 2

    train_pool.extend(ind_train * repeat_indian)
    train_pool.extend(t2_seed * repeat_t2)
    train_pool.extend(safety_train * repeat_safety)
    val_pool.extend(ind_train[:12])
    val_pool.extend(t2_seed[:2])

    random.Random(args.seed).shuffle(train_pool)
    sft_train = [to_sft_record(r) for r in train_pool]
    sft_val = [to_sft_record(r) for r in val_pool]

    write_jsonl(args.out_dir / "train_sft.jsonl", sft_train)
    write_jsonl(args.out_dir / "val_sft.jsonl", sft_val)
    if medal_test:
        write_jsonl(args.out_dir / "medal_test.jsonl", medal_test)

    provenance = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "medal_train_count": len([r for r in train_pool if r["task"] == "task1_medal"]),
        "indian_synthetic_train_unique": len(ind_train),
        "task2_unique_pairs": len(t2_seed),
        "safety_unique_prompts": len(safety_train),
        "total_sft_train_rows": len(sft_train),
        "total_sft_val_rows": len(sft_val),
        "medal_test_rows": len(medal_test),
    }
    (args.out_dir / "provenance_log.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print("Data preparation complete:", json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
