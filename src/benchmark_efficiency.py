"""
Hardware efficiency benchmarking script (Section 5 & Section 7 Efficiency criteria).

Measures (never estimates):
- Total and trainable parameter counts
- Peak GPU VRAM (MB / GB) across FP16, 8-bit, and 4-bit quantization
- GPU generation latency & tokens/sec
- CPU generation speed (tokens/sec) + exact CPU machine specs
"""

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.prompts import SYSTEM_PROMPT, build_task2_prompt


def benchmark_gpu_precision(
    base_model_id: str,
    adapter_dir: Optional[Path],
    precision: str,
    sample_prompt: str,
) -> Dict:
    if not torch.cuda.is_available():
        return {"precision": precision, "error": "CUDA GPU not available"}

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs: Dict = {"device_map": "auto"}
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif precision == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(base_model_id, **kwargs)
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample_prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    new_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])

    peak_bytes = torch.cuda.max_memory_allocated()
    result = {
        "precision": precision,
        "gpu_name": torch.cuda.get_device_name(0),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "peak_vram_mb": round(peak_bytes / (1024**2), 2),
        "peak_vram_gb": round(peak_bytes / (1024**3), 3),
        "fits_8gb_vram": peak_bytes <= 8 * (1024**3),
        "generated_tokens": new_tokens,
        "latency_sec": round(elapsed, 3),
        "gpu_tokens_per_sec": round(new_tokens / max(1e-6, elapsed), 2),
    }
    del model
    torch.cuda.empty_cache()
    return result


def benchmark_cpu(
    base_model_id: str,
    adapter_dir: Optional[Path],
    sample_prompt: str,
) -> Dict:
    tok = AutoTokenizer.from_pretrained(base_model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model_id, torch_dtype=torch.float32, device_map="cpu"
    )
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample_prompt},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt")

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    elapsed = time.perf_counter() - t0
    new_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])

    return {
        "machine_platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python_version": platform.python_version(),
        "generated_tokens": new_tokens,
        "cpu_latency_sec": round(elapsed, 3),
        "cpu_tokens_per_sec": round(new_tokens / max(1e-6, elapsed), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Measure VRAM, params, and CPU tok/s.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-dir", type=Path, default=Path("outputs/qwen2.5-1.5b-clinical-qlora"))
    parser.add_argument("--out-file", type=Path, default=Path("results/efficiency_benchmark.json"))
    parser.add_argument("--skip-cpu", action="store_true")
    args = parser.parse_args()

    prompt = build_task2_prompt("T. Metformin 500 mg BD PC. r/v 2 weeks. Return if sugar < 70 mg/dL.")
    report: Dict = {"gpu": []}
    for prec in ("fp16", "8bit", "4bit"):
        report["gpu"].append(benchmark_gpu_precision(args.base_model, args.adapter_dir, prec, prompt))

    if not args.skip_cpu:
        report["cpu"] = benchmark_cpu(args.base_model, args.adapter_dir, prompt)

    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    args.out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
