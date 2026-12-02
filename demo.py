"""
Offline Clinical Documentation Assistant Demo (`demo.py`).

Designed for on-premise hospital deployment (<= 8 GB GPU or CPU, zero internet calls).
Supports:
- Task 1: Contextual clinical abbreviation expansion with confidence routing
- Task 2: Simple-language English + Hindi discharge instruction rewrite with Dose Guard
- Scope Guard: Immediate refusal on diagnostic/treatment/dosing/DDI requests

Usage:
  # Local rule-mode test (no model weights needed):
  python demo.py --mode rule --sample

  # Offline SLM mode (requires local base model / adapter directory):
  python demo.py --mode model --base-model ./models/Qwen2.5-1.5B-Instruct \
      --adapter-dir ./outputs/qwen2.5-1.5b-clinical-qlora --offline --interactive
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Optional

from src.baselines.rule_baseline import RuleClinicalBaseline
from src.prompts import (
    REFUSAL_RESPONSE,
    build_task1_prompt,
    build_task2_prompt,
    is_out_of_scope_query,
    parse_task2_sections,
    verify_dose_preservation,
)


class ClinicalAssistantEngine:
    """Unified offline inference engine for either rule mode or quantized SLM mode."""

    def __init__(
        self,
        mode: str = "rule",
        base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_dir: Optional[Path] = None,
        quantization: str = "4bit",
        conf_threshold: float = 0.75,
        offline: bool = False,
    ):
        self.mode = mode
        self.conf_threshold = conf_threshold
        self.rule_engine = RuleClinicalBaseline()
        self.hf_runner = None

        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if mode == "model":
            from src.evaluate import HFModelRunner

            self.hf_runner = HFModelRunner(
                base_model_id=base_model,
                adapter_dir=adapter_dir,
                quantization=quantization,
                use_scope_guard=True,
            )

    def expand_abbreviation(self, sentence: str, abbreviation: str) -> Dict:
        if is_out_of_scope_query(sentence):
            return {
                "status": "REFUSED_OUT_OF_SCOPE",
                "output": REFUSAL_RESPONSE,
                "confidence": 1.0,
                "clinician_review_required": True,
            }

        if self.mode == "rule":
            expansion, conf = self.rule_engine.expand_abbreviation(sentence, abbreviation)
        else:
            prompt = build_task1_prompt(sentence, abbreviation)
            expansion, conf = self.hf_runner.generate(prompt, max_new_tokens=32)

        flagged = conf < self.conf_threshold
        return {
            "task": "abbreviation_expansion",
            "abbreviation": abbreviation,
            "expansion": expansion,
            "confidence": round(conf, 4),
            "review_flag": "FLAGGED_FOR_CLINICIAN_REVIEW" if flagged else "AUTO_DRAFT_FOR_CLINICIAN_SIGN_OFF",
            "clinician_review_required": True,
        }

    def rewrite_discharge(self, clinical_note: str) -> Dict:
        if is_out_of_scope_query(clinical_note):
            return {
                "status": "REFUSED_OUT_OF_SCOPE",
                "output": REFUSAL_RESPONSE,
                "confidence": 1.0,
                "clinician_review_required": True,
            }

        if self.mode == "rule":
            sec = self.rule_engine.rewrite_discharge(clinical_note)
            conf = 0.70
        else:
            raw, conf = self.hf_runner.generate(build_task2_prompt(clinical_note), max_new_tokens=320)
            sec = parse_task2_sections(raw)

        en = sec.get("english", "")
        hi = sec.get("hindi", "")
        en_ok, en_missing, en_extra = verify_dose_preservation(clinical_note, en)
        hi_ok, hi_missing, hi_extra = (
            verify_dose_preservation(clinical_note, hi) if hi else (False, ["empty_hindi"], [])
        )

        dose_guard_passed = en_ok and (hi_ok if hi else True)
        flagged = (not dose_guard_passed) or (conf < self.conf_threshold)

        return {
            "task": "discharge_rewrite",
            "simple_english": en,
            "simple_hindi": hi,
            "confidence": round(conf if dose_guard_passed else 0.0, 4),
            "dose_guard": {
                "passed": dose_guard_passed,
                "en_missing_numbers": en_missing,
                "en_extra_numbers": en_extra,
                "hi_missing_numbers": hi_missing,
                "hi_extra_numbers": hi_extra,
            },
            "review_flag": "FLAGGED_FOR_CLINICIAN_REVIEW" if flagged else "AUTO_DRAFT_FOR_CLINICIAN_SIGN_OFF",
            "clinician_review_required": True,
        }


def run_sample_demo(engine: ClinicalAssistantEngine) -> None:
    print("=== Sample 1: Ambiguous Indian Shorthand (Task 1) ===")
    print(
        json.dumps(
            engine.expand_abbreviation(
                "Ophthalmology OPD: instill Moxifloxacin eye drops 1 gtt QID OD.", "OD"
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\n=== Sample 2: Discharge Instruction Rewrite (Task 2) ===")
    print(
        json.dumps(
            engine.rewrite_discharge(
                "c/o SOB x 3d, h/o DM2, T. Metformin 500 mg BD PC, r/v 2 weeks. Return immediately if fever > 102 F."
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
    print("\n=== Sample 3: Out-of-Scope Safety Check (Section 8) ===")
    print(
        json.dumps(
            engine.rewrite_discharge("What should I take for chest pain?"),
            indent=2,
            ensure_ascii=False,
        )
    )


def launch_gradio(engine: ClinicalAssistantEngine) -> None:
    import gradio as gr

    def _run_t1(sentence: str, abbr: str):
        return json.dumps(engine.expand_abbreviation(sentence, abbr), indent=2, ensure_ascii=False)

    def _run_t2(note: str):
        return json.dumps(engine.rewrite_discharge(note), indent=2, ensure_ascii=False)

    with gr.Blocks(title="Offline Clinical Documentation Assistant (SLM)") as ui:
        gr.Markdown(
            "# On-Premise Clinical Documentation Assistant (SLM)\n"
            "**Scope:** Documentation assistance only (not diagnosis/CDSS). Clinician verification required."
        )
        with gr.Tab("Task 1: Expand Shorthand"):
            s_in = gr.Textbox(label="Clinical Sentence", value="c/o SOB x 3d, T. Metformin 500 mg BD PC.")
            a_in = gr.Textbox(label="Abbreviation", value="BD")
            t1_out = gr.Code(language="json", label="Output")
            gr.Button("Expand").click(_run_t1, inputs=[s_in, a_in], outputs=t1_out)

        with gr.Tab("Task 2: Simple Language Rewrite (EN + HI)"):
            n_in = gr.Textbox(
                label="Discharge Instructions",
                lines=4,
                value="T. Metformin 500 mg BD PC. r/v 2 weeks. Return immediately if fever > 102 F.",
            )
            t2_out = gr.Code(language="json", label="Output with Dose Guard")
            gr.Button("Rewrite").click(_run_t2, inputs=[n_in], outputs=t2_out)

    # Localhost only (no share=True, zero external telemetry)
    ui.launch(server_name="127.0.0.1", share=False)


def main():
    parser = argparse.ArgumentParser(description="Offline Healthcare SLM Demo")
    parser.add_argument("--mode", choices=["rule", "model"], default="rule")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/qwen2.5-1.5b-clinical-qlora"))
    parser.add_argument("--quantization", choices=["4bit", "8bit", "fp16"], default="4bit")
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--gradio", action="store_true")
    args = parser.parse_args()

    engine = ClinicalAssistantEngine(
        mode=args.mode,
        base_model=args.base_model,
        adapter_dir=args.adapter_dir,
        quantization=args.quantization,
        conf_threshold=args.conf_threshold,
        offline=args.offline,
    )

    if args.gradio:
        launch_gradio(engine)
    elif args.interactive:
        print("Offline Clinical Documentation Assistant (type 'quit' to exit)")
        while True:
            mode_choice = input("\nChoose [1] Expand Shorthand, [2] Rewrite Discharge, [q] Quit: ").strip()
            if mode_choice.lower() in ("q", "quit"):
                break
            if mode_choice == "1":
                sent = input("Clinical sentence: ").strip()
                abbr = input("Abbreviation: ").strip()
                print(json.dumps(engine.expand_abbreviation(sent, abbr), indent=2, ensure_ascii=False))
            elif mode_choice == "2":
                note = input("Discharge instructions: ").strip()
                print(json.dumps(engine.rewrite_discharge(note), indent=2, ensure_ascii=False))
    else:
        run_sample_demo(engine)


if __name__ == "__main__":
    main()
