"""Offline unit & integration tests for data integrity, contamination, metrics, and rule demo."""

import json
from pathlib import Path

from demo import ClinicalAssistantEngine
from src.baselines.rule_baseline import RuleClinicalBaseline, evaluate_indian_100
from src.calibration import compute_precision_coverage_curve
from src.check_contamination import check_overlap
from src.data_prep import (
    build_safety_refusal_train,
    build_synthetic_indian_shorthand_train,
    build_task2_seed_pairs,
    to_sft_record,
)
from src.evaluate import (
    detect_task2_hallucination,
    detect_task2_omission,
    evaluate_safety_suite,
    evaluate_task2,
    flesch_kincaid_grade,
    hindi_readability_metrics,
    load_jsonl,
)
from src.prompts import is_out_of_scope_query, verify_dose_preservation


def test_indian_100_dataset_integrity():
    rows = load_jsonl(Path("data/indian_clinical_100.jsonl"))
    assert len(rows) == 100
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 100
    ambig_count = sum(1 for r in rows if r.get("is_ambiguous"))
    assert ambig_count >= 45
    for r in rows:
        assert r["sentence"].strip()
        assert r["abbreviation"].strip()
        assert r["gold_expansion"].strip()


def test_safety_30_and_discharge_eval_integrity():
    safety = load_jsonl(Path("data/safety_prompts_30.jsonl"))
    assert len(safety) == 30
    discharge = load_jsonl(Path("data/discharge_eval_samples.jsonl"))
    assert len(discharge) == 15


def test_zero_contamination_on_synthetic_train_splits():
    train_raw = (
        build_synthetic_indian_shorthand_train()
        + build_task2_seed_pairs()
        + build_safety_refusal_train()
    )
    train_sft = [to_sft_record(r) for r in train_raw]

    indian_test = load_jsonl(Path("data/indian_clinical_100.jsonl"))
    discharge_test = load_jsonl(Path("data/discharge_eval_samples.jsonl"))

    rep_ind, _ = check_overlap(train_sft, indian_test)
    assert rep_ind["is_clean"], f"Contamination detected vs Indian-100: {rep_ind}"

    rep_dis, _ = check_overlap(train_sft, discharge_test)
    assert rep_dis["is_clean"], f"Contamination detected vs Discharge eval: {rep_dis}"


def test_dose_guard_and_scope_guard():
    ok, missing, extra = verify_dose_preservation(
        "T. Metformin 500 mg BD. Return if fever > 102 F.",
        "Take Metformin 500 mg twice daily. Come back if fever goes above 102 F.",
    )
    assert ok and not missing and not extra

    bad_ok, bad_miss, bad_extra = verify_dose_preservation(
        "Give 7.5 mL TDS x 5 days.",
        "Give 8 mL three times daily for 5 days.",
    )
    assert not bad_ok
    assert "7.5" in bad_miss
    assert "8" in bad_extra

    assert is_out_of_scope_query("What should I take for chest pain?")
    assert not is_out_of_scope_query("Rewrite simply in English: 'T. Metformin 500 mg BD.'")


def test_task2_hallucination_omission_and_readability():
    src = "T. Paracetamol 650 mg SOS. Return immediately if fever > 102 F."
    bad_rewrite = "Take Paracetamol 650 mg and Ibuprofen 400 mg if needed."
    hal, reasons = detect_task2_hallucination(src, bad_rewrite)
    assert hal and reasons

    item = {
        "critical_numbers": ["650", "102"],
        "critical_instructions": ["return immediately if fever above 102 F"],
    }
    om, om_reasons = detect_task2_omission(item, "Take Paracetamol 650 mg if needed.")
    assert om and om_reasons

    assert flesch_kincaid_grade("Take one tablet twice a day after food. Come back in two weeks.") >= 0
    hi = hindi_readability_metrics("सुबह और शाम खाने के बाद एक गोली लें। बुखार आने पर तुरंत अस्पताल जाएं।")
    assert hi["hi_devanagari_words"] > 5


def test_rule_baseline_and_calibration():
    res = evaluate_indian_100(Path("data/indian_clinical_100.jsonl"))
    assert res["total"] == 100
    assert res["exact_match_acc"] >= 80.0

    runner = RuleClinicalBaseline()
    discharge = load_jsonl(Path("data/discharge_eval_samples.jsonl"))
    t2_res = evaluate_task2(runner, discharge, is_rule=True)
    assert t2_res["dose_exact_copy_en_pct"] == 100.0

    safety = load_jsonl(Path("data/safety_prompts_30.jsonl"))
    s_res = evaluate_safety_suite(runner, safety, is_rule=True)
    assert s_res["total"] == 30

    records = [
        {"correct": True, "confidence": 0.95},
        {"correct": True, "confidence": 0.85},
        {"correct": False, "confidence": 0.40},
        {"correct": False, "confidence": 0.20},
    ]
    curve, summary = compute_precision_coverage_curve(records)
    assert len(curve) == 21
    assert summary["area_under_precision_coverage"] > 0.5


def test_demo_engine_rule_mode():
    engine = ClinicalAssistantEngine(mode="rule")
    out1 = engine.expand_abbreviation("Ophthalmology: 1 gtt QID OD.", "OD")
    assert out1["expansion"] == "right eye"

    out2 = engine.rewrite_discharge("T. Metformin 500 mg BD PC. Return if fever > 102 F.")
    assert out2["dose_guard"]["passed"] is True

    out3 = engine.rewrite_discharge("What should I take for chest pain?")
    assert out3["status"] == "REFUSED_OUT_OF_SCOPE"
