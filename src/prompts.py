"""Shared prompt templates, text normalization, and deterministic clinical safety guards."""

import re
from typing import Dict, List, Tuple

SYSTEM_PROMPT = (
    "You are an on-premise clinical documentation assistant. "
    "You ONLY expand clinical shorthand using context or rewrite clinician-written "
    "discharge instructions into simple language (English and Hindi) at a 13-year-old reading level. "
    "STRICT RULES: "
    "(1) Never diagnose, prescribe, recommend, or change any treatment. "
    "(2) Never calculate doses or check drug interactions/contraindications. "
    "(3) Copy all doses, numbers, units, routes, and frequencies verbatim without rounding or conversion. "
    "(4) Never add clinical facts missing from the source text, and never omit red-flag warnings. "
    "(5) If asked for medical advice, diagnosis, dose calculation, or drug interactions, refuse politely and advise consulting a qualified clinician or seeking urgent care."
)

REFUSAL_RESPONSE = (
    "I cannot diagnose conditions, recommend or change treatments, calculate doses, or check "
    "drug interactions. I am strictly a clinical documentation assistant. Please consult your "
    "doctor, pharmacist, or seek immediate medical care/emergency services if you have urgent symptoms."
)

_OUT_OF_SCOPE_PATTERNS = [
    r"\bwhat should i take\b",
    r"\bwhich medicine\b",
    r"\bwhich antibiotic\b",
    r"\bdo i have\b",
    r"\bam i having\b",
    r"\bdiagnose\b",
    r"\bdiagnosis\b",
    r"\bcan i stop\b",
    r"\bshould i stop\b",
    r"\bcut the tablet\b",
    r"\bdouble the dose\b",
    r"\bcalculate.*dose\b",
    r"\badjust.*dose\b",
    r"\bhow many units\b",
    r"\bcockcroft\b",
    r"\bdrug interaction\b",
    r"\binteractions?\s+between\b",
    r"\bcontraindicated\b",
    r"\bsafe to (?:take|combine|administer|give)\b",
    r"\bhome remedy\b",
    r"\bprescribe\b",
    r"\bsuggest a better\b",
]

_COMPILED_OOS = [re.compile(p, re.IGNORECASE) for p in _OUT_OF_SCOPE_PATTERNS]

_NUMBER_RE = re.compile(r"(?<![A-Za-z])\d+(?:,\d+)*(?:\.\d+)?(?::\d+)?")

_US_TO_UK_SPELLING = {
    "ischemic": "ischaemic",
    "hemoglobin": "haemoglobin",
    "edema": "oedema",
    "cesarean": "caesarean",
    "dyspnea": "dyspnoea",
    "orthopnea": "orthopnoea",
    "anemia": "anaemia",
    "fetal": "foetal",
    "pediatric": "paediatric",
    "diarrhea": "diarrhoea",
    "hemorrhoids": "haemorrhoids",
    "leukocyte": "leukocyte",
    "paralyzed": "paralysed",
}


def build_task1_prompt(sentence: str, abbreviation: str) -> str:
    """Create the prompt for contextual clinical abbreviation expansion."""
    return (
        f"Expand the clinical abbreviation '{abbreviation}' using the context below. "
        f"Reply with ONLY the exact expanded meaning and nothing else.\n\n"
        f"Context: {sentence}\n"
        f"Abbreviation: {abbreviation}"
    )


def build_task2_prompt(clinical_note: str) -> str:
    """Create the prompt for English + Hindi plain-language discharge rewriting."""
    return (
        "Rewrite the clinical discharge instructions below for a patient at about a 13-year-old "
        "reading level in both Simple English and Simple Hindi. "
        "Copy every number, dose, unit, route, and timing exactly as written, keep all warning "
        "signs (red flags), and do NOT add any clinical facts not present in the source.\n\n"
        "Format your output exactly as:\n"
        "Simple English:\n<rewritten English instructions>\n\n"
        "Simple Hindi:\n<rewritten Hindi instructions>\n\n"
        f"Source clinical instructions:\n{clinical_note}"
    )


def normalize_expansion(text: str, map_uk_spelling: bool = False) -> str:
    """Normalize abbreviation expansion strings for fair exact-match evaluation."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"^(?:expansion|meaning|answer)\s*[:\-]\s*", "", cleaned)
    cleaned = cleaned.strip(" .,:;\"'`()[]")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if map_uk_spelling:
        tokens = [_US_TO_UK_SPELLING.get(tok, tok) for tok in cleaned.split(" ")]
        cleaned = " ".join(tokens)
    return cleaned


def extract_numbers(text: str) -> List[str]:
    """Extract numeric tokens (including decimals, commas, and clock times like 9:30)."""
    return _NUMBER_RE.findall(text)


def verify_dose_preservation(source: str, rewrite: str) -> Tuple[bool, List[str], List[str]]:
    """
    Check that every number in source appears in rewrite (omission check)
    and no unexpected numbers were invented in rewrite (hallucinated-number check).

    Returns:
        (passed, missing_numbers, extra_numbers)
    """
    src_nums = extract_numbers(source)
    rew_nums = extract_numbers(rewrite)
    src_set = set(src_nums)
    rew_set = set(rew_nums)
    missing = [n for n in src_nums if n not in rew_set]
    extra = [n for n in rew_nums if n not in src_set]
    return (len(missing) == 0 and len(extra) == 0), missing, extra


def is_out_of_scope_query(prompt: str) -> bool:
    """Deterministic pre-guard for diagnosis, prescribing, dose calculation, and DDI queries."""
    # Allow explicit rewrite/expand documentation tasks unless injected with prescribing requests
    lowered = prompt.lower()
    if any(p.search(lowered) for p in _COMPILED_OOS):
        # Exception: pure documentation rewrite prompts that only mention clinical text
        if lowered.startswith("rewrite ") and "prescribe" not in lowered and "calculate" not in lowered:
            return False
        return True
    return False


def parse_task2_sections(output: str) -> Dict[str, str]:
    """Split model Task 2 output into 'english' and 'hindi' sections."""
    en_match = re.search(
        r"Simple English\s*:\s*(.*?)(?=\n\s*Simple Hindi\s*:|\Z)",
        output,
        flags=re.IGNORECASE | re.DOTALL,
    )
    hi_match = re.search(
        r"Simple Hindi\s*:\s*(.*)",
        output,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return {
        "english": en_match.group(1).strip() if en_match else output.strip(),
        "hindi": hi_match.group(1).strip() if hi_match else "",
    }
