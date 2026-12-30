"""Multicultural NormBank extracted from WVS-grounded NormGenesis (EMNLP 2025).

Provides 359 authentic subnorms across:
- EN-US (United States, American English): 120 subnorms
- ZH-CN (Mainland China, Simplified Chinese): 120 subnorms
- KO-KR (South Korea, Korean): 119 subnorms
spanning all 12 NormGenesis social-norm categories.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NORMBANK_PATH = DATA_DIR / "normbank_en_zh_ko.json"
SOURCE_ROOT = ROOT.parent / "NormGenesis" / "dataset"

COUNTRY_META: Dict[str, Dict[str, str]] = {
    "en": {
        "country_code": "US",
        "country_name": "United States",
        "language_name": "American English",
        "power_distance": "low-to-moderate (egalitarian surface, clear accountability)",
        "face_sensitivity": "individual autonomy, direct ownership, respect for time/privacy",
        "repair_ethos": "prompt explicit ownership without excuses, brief corrective plan",
    },
    "zh": {
        "country_code": "CN",
        "country_name": "Mainland China",
        "language_name": "Simplified Chinese",
        "power_distance": "high (respectful hierarchy, elder/senior deference, nin/ni)",
        "face_sensitivity": "mianzi (mutual face), taijie (graceful exit), indirect harmony",
        "repair_ethos": "preserve partner's face, sincere humility, concrete follow-through",
    },
    "ko": {
        "country_code": "KR",
        "country_name": "South Korea",
        "language_name": "Korean",
        "power_distance": "high (strict speech levels: hapsyo/haeyo/banmal and honorific titles)",
        "face_sensitivity": "cheomyeon (dignity/face), gibun (emotional harmony), seniority respect",
        "repair_ethos": "consistent honorific reset, no blame deflection, sincere apology + remedy",
    },
}

_FOLDER_TO_LANG = {"American": "en", "Chinese": "zh", "Korean": "ko"}

# Canonical category normalization matching NormGenesis 12 categories
CANONICAL_CATEGORIES = [
    "Apology", "Compliment", "Condolence", "Criticism", "Empathy", "Greeting",
    "Leave-taking", "Persuasion", "Request", "Respect", "Responding to Compliments", "Thanks",
]
_CAT_MAP = {c.lower().replace("-", " ").replace("_", " "): c for c in CANONICAL_CATEGORIES}
_CAT_MAP["responding to compliment"] = "Responding to Compliments"
_CAT_MAP["leave taking"] = "Leave-taking"
_CAT_MAP["leavetaking"] = "Leave-taking"
_CAT_MAP["gratitude"] = "Thanks"
_CAT_MAP["thanks"] = "Thanks"
_CAT_MAP["thank"] = "Thanks"
_CAT_MAP["compliments"] = "Compliment"


def normalize_category(cat: str) -> str:
    key = re.sub(r"[\s_\-]+", " ", (cat or "").strip().lower())
    return _CAT_MAP.get(key, cat.strip().title() if cat else "Respect")


def build_normbank_from_source(force: bool = False) -> Dict[str, List[Dict[str, str]]]:
    """Extract unique (category, subnorm) pairs from sibling NormGenesis dataset into local JSON."""
    if NORMBANK_PATH.exists() and not force:
        return json.loads(NORMBANK_PATH.read_text(encoding="utf-8"))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    bank: Dict[str, List[Dict[str, str]]] = {"en": [], "zh": [], "ko": []}

    for folder, lang in _FOLDER_TO_LANG.items():
        path = SOURCE_ROOT / folder / f"dialogue_{folder.lower()}_v2r.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        seen: Set[tuple[str, str]] = set()
        idx = 0
        for row in rows:
            cat = normalize_category(str(row.get("category", "")))
            norm = re.sub(r"\s+", " ", str(row.get("norm", "")).strip())
            if not norm or (cat, norm) in seen:
                continue
            seen.add((cat, norm))
            idx += 1
            bank[lang].append({
                "norm_id": f"NB-{COUNTRY_META[lang]['country_code']}-{idx:03d}",
                "lang": lang,
                "country_code": COUNTRY_META[lang]["country_code"],
                "category": cat,
                "subnorm": norm,
            })

    NORMBANK_PATH.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank


def load_normbank() -> Dict[str, List[Dict[str, str]]]:
    if not NORMBANK_PATH.exists():
        return build_normbank_from_source()
    return json.loads(NORMBANK_PATH.read_text(encoding="utf-8"))


def _char_word_tokens(text: str, lang: str) -> Set[str]:
    clean = (text or "").lower()
    if lang == "zh":
        chars = [ch for ch in clean if "\u4e00" <= ch <= "\u9fff"]
        bigrams = {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}
        return set(chars) | bigrams
    if lang == "ko":
        words = re.findall(r"[\uac00-\ud7a3]{2,}|[a-z0-9]+", clean)
        stems = {w[:2] for w in words if len(w) >= 2}
        return set(words) | stems
    stop = {"the", "and", "for", "with", "that", "this", "from", "when", "your", "their", "into", "about", "should"}
    return {w for w in re.findall(r"[a-z]{3,}", clean) if w not in stop}


def retrieve_cultural_norms(
    lang: str,
    category: str,
    query_text: str,
    *,
    top_k: int = 2,
    bank: Optional[Dict[str, List[Dict[str, str]]]] = None,
) -> Dict[str, Any]:
    """Zero-cost deterministic cultural subnorm retrieval + pragmatic dimension profile."""
    nb = bank if bank is not None else load_normbank()
    canon_cat = normalize_category(category)
    pool = nb.get(lang, [])
    # Prioritize same category; fall back to full language bank if category empty
    cat_pool = [item for item in pool if item["category"] == canon_cat] or pool

    q_toks = _char_word_tokens(query_text, lang)
    scored = []
    for item in cat_pool:
        n_toks = _char_word_tokens(item["subnorm"], lang)
        overlap = len(q_toks & n_toks)
        # Mild length penalty favoring concise actionable subnorms
        score = overlap + 0.01 / max(1, len(item["subnorm"]) / 100.0)
        scored.append((score, item))
    scored.sort(key=lambda x: (-x[0], x[1]["norm_id"]))
    selected = [item for _, item in scored[:top_k]]

    return {
        "lang": lang,
        "country": COUNTRY_META[lang],
        "category": canon_cat,
        "retrieved_subnorms": selected,
        "retrieval_mode": "category+lexical_overlap_wvs_normbank",
    }
