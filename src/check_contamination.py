"""
Train-test contamination verification script.

Checks three levels of overlap between training data and all held-out test sets:
1. Exact normalized text match
2. 6-word shingle overlap
3. Fuzzy token_set_ratio >= threshold (default 85) using rapidfuzz
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:
    _rf_fuzz = None


def _token_set_ratio(a: str, b: str) -> float:
    if _rf_fuzz is not None:
        return float(_rf_fuzz.token_set_ratio(a, b))
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return 100.0 * (2.0 * len(ta & tb)) / (len(ta) + len(tb))


def _normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\u0900-\u097f\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _shingles(text: str, n: int = 6) -> Set[str]:
    words = _normalize(text).split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_train_text(rec: Dict) -> str:
    if "messages" in rec:
        for msg in rec["messages"]:
            if msg.get("role") == "user":
                return msg.get("content", "")
    return rec.get("sentence") or rec.get("clinical_note") or rec.get("text") or ""


def _extract_test_text(rec: Dict) -> str:
    return rec.get("sentence") or rec.get("clinical_note") or rec.get("prompt") or ""


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def check_overlap(
    train_rows: List[Dict],
    test_rows: List[Dict],
    fuzzy_threshold: int = 85,
    shingle_n: int = 6,
) -> Tuple[Dict, List[int]]:
    """
    Identify any contaminated training row indices against `test_rows`.

    Returns:
        (summary_report, sorted_list_of_contaminated_train_indices)
    """
    test_norms = [_normalize(_extract_test_text(r)) for r in test_rows]
    test_norm_set = {t for t in test_norms if t}
    test_shingle_map: Dict[str, int] = {}
    for idx, tn in enumerate(test_norms):
        for sh in _shingles(tn, n=shingle_n):
            if len(sh.split()) >= shingle_n:
                test_shingle_map[sh] = idx

    exact_hits = 0
    shingle_hits = 0
    fuzzy_hits = 0
    contaminated_indices: Set[int] = set()
    examples: List[Dict] = []

    for tr_idx, tr in enumerate(train_rows):
        tr_raw = _extract_train_text(tr)
        # If Task 1/Task 2 prompt wrapper exists, inspect the Context/Source line directly
        if "Context:" in tr_raw:
            tr_raw = tr_raw.split("Context:", 1)[1].split("\nAbbreviation:", 1)[0]
        elif "Source clinical instructions:" in tr_raw:
            tr_raw = tr_raw.split("Source clinical instructions:", 1)[1]

        tr_norm = _normalize(tr_raw)
        if not tr_norm:
            continue

        if tr_norm in test_norm_set:
            exact_hits += 1
            contaminated_indices.add(tr_idx)
            if len(examples) < 5:
                examples.append({"type": "exact", "train_idx": tr_idx, "text": tr_norm[:140]})
            continue

        tr_shingles = _shingles(tr_norm, n=shingle_n)
        matched_sh = [sh for sh in tr_shingles if sh in test_shingle_map]
        if matched_sh:
            shingle_hits += 1
            contaminated_indices.add(tr_idx)
            if len(examples) < 5:
                examples.append(
                    {"type": f"{shingle_n}-gram", "train_idx": tr_idx, "shingle": matched_sh[0]}
                )
            continue

        # Fuzzy check (only compare texts of comparable length for speed & precision)
        for t_idx, tn in enumerate(test_norms):
            if not tn or abs(len(tr_norm) - len(tn)) > max(80, int(0.6 * len(tn))):
                continue
            score = _token_set_ratio(tr_norm, tn)
            if score >= fuzzy_threshold:
                fuzzy_hits += 1
                contaminated_indices.add(tr_idx)
                if len(examples) < 5:
                    examples.append(
                        {
                            "type": "fuzzy",
                            "score": score,
                            "train_idx": tr_idx,
                            "test_idx": t_idx,
                        }
                    )
                break

    report = {
        "train_rows_checked": len(train_rows),
        "test_rows_checked": len(test_rows),
        "exact_hits": exact_hits,
        "shingle_hits": shingle_hits,
        "fuzzy_hits": fuzzy_hits,
        "total_contaminated_train_rows": len(contaminated_indices),
        "is_clean": len(contaminated_indices) == 0,
        "sample_hits": examples,
    }
    return report, sorted(contaminated_indices)


def main():
    parser = argparse.ArgumentParser(description="Verify zero train-test contamination.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test-indian", type=Path, default=Path("data/indian_clinical_100.jsonl"))
    parser.add_argument("--test-discharge", type=Path, default=Path("data/discharge_eval_samples.jsonl"))
    parser.add_argument("--test-medal", type=Path, default=None)
    parser.add_argument("--fuzzy-threshold", type=int, default=85)
    parser.add_argument("--filter-contaminated", action="store_true")
    parser.add_argument("--out-report", type=Path, default=Path("results/contamination_report.json"))
    args = parser.parse_args()

    train_rows = load_jsonl(args.train)
    all_reports: Dict[str, Dict] = {}
    all_bad: Set[int] = set()

    test_files = [("indian_100", args.test_indian), ("discharge_eval", args.test_discharge)]
    if args.test_medal and args.test_medal.exists():
        test_files.append(("medal_test", args.test_medal))

    for name, path in test_files:
        t_rows = load_jsonl(path)
        rep, bad = check_overlap(train_rows, t_rows, fuzzy_threshold=args.fuzzy_threshold)
        all_reports[name] = rep
        all_bad.update(bad)

    if args.filter_contaminated and all_bad:
        cleaned = [r for i, r in enumerate(train_rows) if i not in all_bad]
        with open(args.train, "w", encoding="utf-8") as f:
            for r in cleaned:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_reports["filtered_removed_rows"] = len(all_bad)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(json.dumps(all_reports, indent=2))


if __name__ == "__main__":
    main()
