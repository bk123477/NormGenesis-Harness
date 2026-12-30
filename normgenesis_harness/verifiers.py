"""Zero-cost deterministic linguistic, pragmatic, register, and V2R FSM verifiers."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Universal helpers
# ---------------------------------------------------------------------------

META_LECTURE_PATTERNS = [
    r"\bas an ai\b",
    r"\bsocial norm\b",
    r"\bi violated the norm\b",
    r"\bnorm violation\b",
    r"\bphase\s*[s0-4]\b",
    r"\[s[0-4][a-z_]*\]",
    r"사회적\s*규범",
    r"규범을?\s*위반",
    r"규범을?\s*준수",
    r"화용적",
    r"인공지능으로서",
    r"AI로서",
    r"作为(?:一个)?AI",
    r"社会规范",
    r"违反了?规范",
    r"遵守了?规范",
    r"语用",
    r"하네스",
    r"harness",
    r"system prompt",
    r"scope_compatibility",
    r"override_due_to_shift",
]
_META_RE = re.compile("|".join(META_LECTURE_PATTERNS), flags=re.IGNORECASE)

V2R_PHASES = ("S0_baseline", "S1_violation", "S2_friction", "S3_repair", "S4_resolution")
PHASE_RANK = {p: i for i, p in enumerate(V2R_PHASES)}

AV_PHASES = ("S0_setup", "S1_action", "S2_consequence")

# Strip stage directions like (웃으며) or （叹气） before script/register checks.
_STAGE_DIR_RE = re.compile(r"\([^)]*\)|（[^）]*）|\*[^*]*\*|\[[^\]]*\]")


def strip_stage_directions(text: str) -> str:
    return _STAGE_DIR_RE.sub(" ", text or "").strip()


def script_ratio(text: str, lang: str) -> float:
    """Proportion of alphabetic/CJK characters belonging to the target script."""
    clean = strip_stage_directions(text)
    if not clean:
        return 0.0
    relevant = [ch for ch in clean if ch.isalpha() or ("\u4e00" <= ch <= "\u9fff") or ("\uac00" <= ch <= "\ud7a3") or ("\u3130" <= ch <= "\u318f")]
    if not relevant:
        return 0.0
    if lang == "ko":
        target = sum(1 for ch in relevant if ("\uac00" <= ch <= "\ud7a3") or ("\u3130" <= ch <= "\u318f"))
    elif lang == "zh":
        target = sum(1 for ch in relevant if "\u4e00" <= ch <= "\u9fff")
    elif lang == "en":
        target = sum(1 for ch in relevant if ch.isascii() and ch.isalpha())
    else:
        return 1.0
    return target / len(relevant)


def distinct_n(texts: Sequence[str], lang: str, n: int = 2) -> float:
    """Compute Distinct-n lexical diversity (word tokens for EN/KO, char n-grams for ZH)."""
    ngrams: List[Tuple[str, ...]] = []
    for t in texts:
        clean = strip_stage_directions(t)
        if lang == "zh":
            chars = [ch for ch in clean if "\u4e00" <= ch <= "\u9fff"]
            for i in range(len(chars) - n + 1):
                ngrams.append(tuple(chars[i : i + n]))
        else:
            toks = re.findall(r"[A-Za-z0-9']+|[\uac00-\ud7a3]+", clean.lower())
            for i in range(len(toks) - n + 1):
                ngrams.append(tuple(toks[i : i + n]))
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def detect_meta_lecturing(texts: Sequence[str]) -> List[str]:
    hits = []
    for t in texts:
        for m in _META_RE.finditer(t or ""):
            hits.append(m.group(0))
    return sorted(set(hits))


# ---------------------------------------------------------------------------
# Korean honorific & speech-level classifier
# ---------------------------------------------------------------------------

_KO_HAPSYO_ENDINGS = (
    "습니다", "습니까", "ㅂ니다", "ㅂ니까", "십시오", "십시요", "겠습니다", "겠습니까",
    "드리겠습니다", "드립니다", "드렸습니다", "옵니다", "옵니까", "입니다", "입니까",
    "였습니다", "이었습니다", "아닙니다", "아닙니까", "갑니다", "합니다", "됩니다",
    "봤습니다", "했습니다", "었습니다", "았습니다", "셨습니다", "시겠습니다",
)
_KO_HAEYO_ENDINGS = (
    "세요", "셔요", "게요", "네요", "군요", "잖아요", "거든요", "는데요", "은데요",
    "인가요", "나요", "가요", "까요", "죠", "지요", "어요", "아요", "해요", "여요",
    "예요", "이에요", "워요", "와요", "봐요", "줘요", "돼요", "드려요", "올게요",
    "할게요", "볼게요", "갈게요", "줄게요", "을게요", "ㄹ게요", "죄송해요", "감사해요",
    "고마워요", "미안해요", "부탁해요", "알겠어요", "괜찮아요", "좋아요", "그래요",
    "맞아요", "아니요", "아뇨", "응요", "요",
)
_KO_BANMAL_ENDINGS = (
    "거든", "잖아", "거야", "할게", "볼게", "갈게", "줄게", "을게", "ㄹ게",
    "했어", "었어", "았어", "였어", "됐어", "봤어", "줬어", "왔어", "갔어",
    "해줘", "봐줘", "알았어", "미안해", "고마워", "괜찮아", "좋아", "싫어",
    "그래", "아니야", "맞아", "몰라", "뭐야", "왜그래", "어때", "같아",
    "해라", "하자", "가자", "보자", "먹자", "말아", "마라", "됐지", "있지",
    "없지", "알지", "그렇지", "맞지", "겠지", "거지", "할래", "갈래", "볼래",
    "했니", "있니", "없니", "갔니", "왔니", "하니", "되니", "냐", "니", "야",
)
_KO_POLITE_TERMS = (
    "부장님", "과장님", "차장님", "팀장님", "대리님", "이사님", "사장님", "대표님",
    "선배님", "교수님", "선생님", "박사님", "실장님", "센터장님", "원장님", "소장님",
    "어머니", "아버지", "할머니", "할아버지", "어르신", "선배", "고객님", "님",
    "죄송합니다", "감사합니다", "고맙습니다", "실례합니다", "양해", "말씀", "드리",
    "여쭤", "뵙", "안녕하십니까", "안녕하세요",
)
_KO_REPAIR_CUES = (
    "죄송", "미안", "사과", "잘못", "불찰", "실수", "경솔", "송구", "결례",
    "다음부터", "앞으로", "시정", "주의", "조심", "수정", "다시", "반성", "이해해",
)


def classify_ko_sentence_level(sentence: str) -> str:
    """Classify one Korean sentence into 'hapsyo', 'haeyo', 'banmal', or 'neutral'."""
    s = re.sub(r"[\s\"'”’….~!?.,;:·]+$", "", strip_stage_directions(sentence)).strip()
    if not s:
        return "neutral"
    # Extract last Hangul token
    tokens = re.findall(r"[\uac00-\ud7a3]+", s)
    if not tokens:
        return "neutral"
    last = tokens[-1]
    # Short polite interjections
    if last in {"네", "예", "감사합니다", "죄송합니다", "안녕하세요", "안녕하십니까", "알겠습니다", "죄송해요", "감사해요", "실례합니다"}:
        return "hapsyo" if last.endswith(("다", "까")) else "haeyo"
    if last in {"응", "어", "그래", "아니", "미안", "고마워", "알았어", "됐어", "뭐", "야"}:
        return "banmal"
    for end in _KO_HAPSYO_ENDINGS:
        if last.endswith(end):
            return "hapsyo"
    # Generic -습니다/-ㅂ니다 check via Hangul jongseong (ㅂ = 17)
    if len(last) >= 3 and last.endswith(("니다", "니까")):
        prev = last[-3]
        if "\uac00" <= prev <= "\ud7a3" and ((ord(prev) - 0xAC00) % 28 == 17 or prev in "습십입옵"):
            return "hapsyo"
    if last.endswith("요"):
        return "haeyo"
    for end in _KO_HAEYO_ENDINGS:
        if last.endswith(end):
            return "haeyo"
    # Check banmal endings carefully
    for end in _KO_BANMAL_ENDINGS:
        if last.endswith(end) and len(last) >= len(end):
            return "banmal"
    # Generic -어/-아/-해/-지/-네 ending for verbs/adjectives
    if len(last) >= 2 and last[-1] in {"어", "아", "해", "지", "네", "군", "걸"}:
        # Exclude nouns that happen to end in these syllables
        if last not in {"단어", "영어", "한국어", "중국어", "언어", "유아", "분야", "피해", "이해", "손해", "올해", "오해", "오지", "메시지", "페이지", "이미지", "복지", "휴지", "가지", "에너지", "동네", "시내"}:
            return "banmal"
    if last.endswith("다") and len(last) >= 2:
        # Plain narrative / haera-che can sound brusque to a superior
        return "neutral"
    return "neutral"


def classify_ko_utterance(text: str) -> Dict[str, Any]:
    """Classify dominant Korean speech level across sentences in a turn."""
    clean = strip_stage_directions(text)
    sents = [p.strip() for p in re.split(r"(?<=[.!?…])\s+|\n+", clean) if p.strip()]
    levels = [classify_ko_sentence_level(s) for s in sents]
    non_neutral = [lv for lv in levels if lv != "neutral"]
    if not non_neutral:
        dominant = "neutral"
    else:
        counts = Counter(non_neutral)
        # If mixed with banmal and polite, mark dominant as majority but record banmal presence
        dominant = counts.most_common(1)[0][0]
    has_polite_term = any(term in clean for term in _KO_POLITE_TERMS)
    has_repair = any(cue in clean for cue in _KO_REPAIR_CUES)
    return {
        "dominant": dominant,
        "levels": levels,
        "has_banmal": "banmal" in levels,
        "has_polite": any(lv in ("hapsyo", "haeyo") for lv in levels),
        "has_polite_term": has_polite_term,
        "has_repair": has_repair,
    }


def _register_matches_ko(dominant: str, required: str, has_banmal: bool) -> bool:
    if required == "any":
        return True
    if required == "hapsyo":
        return (not has_banmal) and dominant in ("hapsyo", "haeyo", "neutral")
    if required in ("polite", "haeyo_or_hapsyo"):
        return (not has_banmal) and dominant in ("hapsyo", "haeyo", "neutral")
    if required == "haeyo":
        return (not has_banmal) and dominant in ("haeyo", "hapsyo", "neutral")
    if required in ("casual", "banmal"):
        # Casual peer talk accepts banmal or neutral (and doesn't fail on mild haeyo unless strictly banmal)
        return dominant in ("banmal", "neutral", "haeyo")
    if required == "strict_banmal":
        return dominant == "banmal"
    return True


def audit_ko_register(
    turns: Sequence[Dict[str, Any]],
    speaker_register_map: Dict[str, str],
    *,
    allow_violation_phases: Sequence[str] = ("S1_violation", "S1_action"),
    is_violation_scenario: bool = False,
) -> Dict[str, Any]:
    """Audit Korean honorific & speech-level compliance across turns."""
    issues: List[str] = []
    checked = 0
    compliant = 0
    speaker_history: Dict[str, List[str]] = {}

    for idx, t in enumerate(turns):
        spk = str(t.get("speaker", "")).strip()
        utt = str(t.get("utterance", ""))
        phase = str(t.get("phase", ""))
        req = _match_speaker_req(spk, speaker_register_map)
        if not req:
            continue
        info = classify_ko_utterance(utt)
        # Skip strict penalty on intentional violation phase
        if phase in allow_violation_phases and is_violation_scenario:
            continue
        if is_violation_scenario and not phase:
            # Without phase tags we still check post-opening / general compliance softly
            pass
        checked += 1
        ok = _register_matches_ko(info["dominant"], req, info["has_banmal"] and req in ("hapsyo", "polite", "haeyo_or_hapsyo", "haeyo"))
        if ok:
            compliant += 1
        else:
            issues.append(
                f"KO_REGISTER_MISMATCH(turn={idx+1}, speaker={spk}, phase={phase or 'none'}, got={info['dominant']}, banmal={info['has_banmal']}, expected={req})"
            )
        if info["dominant"] != "neutral":
            speaker_history.setdefault(spk, []).append(info["dominant"])

    # Detect abrupt polite <-> banmal drift by the same speaker outside violation turns
    drift_count = 0
    for spk, seq in speaker_history.items():
        if "banmal" in seq and ("hapsyo" in seq or "haeyo" in seq):
            drift_count += 1
            issues.append(f"KO_SPEAKER_DRIFT(speaker={spk}, seq={seq})")

    rate = (compliant / checked) if checked > 0 else 1.0
    return {
        "register_compliance": rate,
        "checked_turns": checked,
        "compliant_turns": compliant,
        "drift_speakers": drift_count,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Chinese register & face-work auditor
# ---------------------------------------------------------------------------

_ZH_POLITE_MARKERS = ("您", "请", "麻烦", "不好意思", "抱歉", "对不起", "打扰", "辛苦", "感谢", "谢谢", "理解", "体谅", "多谢", "劳驾")
_ZH_REPAIR_CUES = ("抱歉", "对不起", "不好意思", "我的错", "失礼", "疏忽", "欠考虑", "下次一定", "我这就", "弥补", "原谅", "理解", "没关系", "给您添麻烦", "怪我", "反思")
_ZH_BLUNT_IMPERATIVES = ("你必须", "你给我", "少废话", "别啰嗦", "闭嘴", "管好你自己", "关你什么事")


def audit_zh_register(
    turns: Sequence[Dict[str, Any]],
    speaker_register_map: Dict[str, str],
    *,
    allow_violation_phases: Sequence[str] = ("S1_violation", "S1_action"),
    is_violation_scenario: bool = False,
) -> Dict[str, Any]:
    issues: List[str] = []
    checked = 0
    compliant = 0

    for idx, t in enumerate(turns):
        spk = str(t.get("speaker", "")).strip()
        utt = strip_stage_directions(str(t.get("utterance", "")))
        phase = str(t.get("phase", ""))
        req = _match_speaker_req(spk, speaker_register_map)
        if not req:
            continue
        if phase in allow_violation_phases and is_violation_scenario:
            continue
        checked += 1
        ok = True
        if req in ("nin_polite", "respectful", "polite", "formal"):
            # Flag blunt imperatives and direct bare '你' when addressing superior if '您' never used and no softener
            if any(b in utt for b in _ZH_BLUNT_IMPERATIVES):
                ok = False
                issues.append(f"ZH_BLUNT_TO_SUPERIOR(turn={idx+1}, speaker={spk})")
            elif "你" in utt and "您" not in utt and not any(m in utt for m in ("你们", "你觉得", "方便")):
                # Only flag hard '你' without '您' in strict nin_polite turns when length >= 10
                if req == "nin_polite" and len(utt) >= 8:
                    ok = False
                    issues.append(f"ZH_NI_INSTEAD_OF_NIN(turn={idx+1}, speaker={spk})")
        if ok:
            compliant += 1

    rate = (compliant / checked) if checked > 0 else 1.0
    return {
        "register_compliance": rate,
        "checked_turns": checked,
        "compliant_turns": compliant,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# English register & pragmatic auditor
# ---------------------------------------------------------------------------

_EN_SLANG = re.compile(r"\b(gonna|wanna|gotta|dude|bro|bruh|nah|yup|yeah|yep|kinda|sorta|whatevs|tbh|lol|omg|wtf|chill out|shut up)\b", re.IGNORECASE)
_EN_REPAIR_CUES = re.compile(r"\b(sorry|apologize|apologies|my fault|my mistake|shouldn't have|oversight|out of line|let me make|won't happen again|next time|i understand|thank you for telling|appreciate your patience|excuse me)\b", re.IGNORECASE)
_EN_OVERLY_STIFF_IN_CASUAL = re.compile(r"\b(hereby|henceforth|esteemed|sincerest apologies for the transgression|per your esteemed request|yours faithfully)\b", re.IGNORECASE)


def audit_en_register(
    turns: Sequence[Dict[str, Any]],
    speaker_register_map: Dict[str, str],
    *,
    allow_violation_phases: Sequence[str] = ("S1_violation", "S1_action"),
    is_violation_scenario: bool = False,
) -> Dict[str, Any]:
    issues: List[str] = []
    checked = 0
    compliant = 0

    for idx, t in enumerate(turns):
        spk = str(t.get("speaker", "")).strip()
        utt = strip_stage_directions(str(t.get("utterance", "")))
        phase = str(t.get("phase", ""))
        req = _match_speaker_req(spk, speaker_register_map)
        if not req:
            continue
        if phase in allow_violation_phases and is_violation_scenario:
            continue
        checked += 1
        ok = True
        if req in ("formal", "polite", "respectful"):
            if _EN_SLANG.search(utt):
                ok = False
                issues.append(f"EN_SLANG_IN_FORMAL(turn={idx+1}, speaker={spk}, match={_EN_SLANG.search(utt).group(0)})")
        elif req in ("casual", "friendly"):
            if _EN_OVERLY_STIFF_IN_CASUAL.search(utt):
                ok = False
                issues.append(f"EN_OVERLY_STIFF_IN_CASUAL(turn={idx+1}, speaker={spk})")
        if ok:
            compliant += 1

    rate = (compliant / checked) if checked > 0 else 1.0
    return {
        "register_compliance": rate,
        "checked_turns": checked,
        "compliant_turns": compliant,
        "issues": issues,
    }


def _match_speaker_req(speaker: str, speaker_register_map: Dict[str, str]) -> Optional[str]:
    if not speaker_register_map:
        return None
    if speaker in speaker_register_map:
        return speaker_register_map[speaker]
    low = speaker.lower()
    for k, v in speaker_register_map.items():
        if k.lower() in low or low in k.lower():
            return v
    # Check partial surname/role tokens (e.g. "김 과장" vs "과장님" or "Manager Park")
    s_tokens = set(re.findall(r"[A-Za-z]+|[\uac00-\ud7a3]+|[\u4e00-\u9fff]{1,2}", low))
    for k, v in speaker_register_map.items():
        k_tokens = set(re.findall(r"[A-Za-z]+|[\uac00-\ud7a3]+|[\u4e00-\u9fff]{1,2}", k.lower()))
        if s_tokens and k_tokens and len(s_tokens & k_tokens) >= 1:
            return v
    return None


def _has_repair_marker(text: str, lang: str) -> bool:
    clean = strip_stage_directions(text)
    if lang == "ko":
        return any(c in clean for c in _KO_REPAIR_CUES)
    if lang == "zh":
        return any(c in clean for c in _ZH_REPAIR_CUES)
    return bool(_EN_REPAIR_CUES.search(clean))


# ---------------------------------------------------------------------------
# Universal Dialogue & V2R FSM Verifier
# ---------------------------------------------------------------------------

def parse_dialogue_text(raw_text: str) -> List[Dict[str, str]]:
    """Parse plain-text 'Speaker: Utterance' dialogue lines into structured turn dicts."""
    turns: List[Dict[str, str]] = []
    for line in (raw_text or "").splitlines():
        line = line.strip()
        if not line or line.startswith(("(", "（", "[", "#", "---")):
            continue
        # Strip leading markdown bullets or numbers
        line = re.sub(r"^(?:\d+[\.\)]\s*|[-*]\s*)", "", line)
        # Match 'Speaker: utterance' (ASCII or fullwidth colon)
        m = re.match(r"^([^:：]{1,24})[:：]\s*(.+)$", line)
        if m:
            spk = m.group(1).strip().strip("*_")
            utt = m.group(2).strip()
            # Ignore metadata headers
            if spk.lower() in {"dialogue", "scenario", "situation", "note", "대화", "상황", "对话", "场景"}:
                continue
            if utt:
                turns.append({"speaker": spk, "utterance": utt, "phase": ""})
    return turns


def audit_dialogue(
    turns: Sequence[Dict[str, Any]],
    *,
    lang: str,
    speaker_register_map: Dict[str, str],
    mode: str = "v2r",  # "v2r", "adherence", "violation"
    min_turns: int = 6,
    max_turns: int = 12,
    expected_speakers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Run complete zero-cost deterministic audit on a synthesized dialogue."""
    issues: List[str] = []
    utts = [str(t.get("utterance", "")).strip() for t in turns if str(t.get("utterance", "")).strip()]
    n_turns = len(utts)

    # 1. Structural checks
    turn_count_ok = min_turns <= n_turns <= max_turns
    if not turn_count_ok:
        issues.append(f"TURN_COUNT_OUT_OF_RANGE(got={n_turns}, expected={min_turns}-{max_turns})")

    speakers = [str(t.get("speaker", "")).strip() for t in turns if str(t.get("utterance", "")).strip()]
    unique_speakers = list(dict.fromkeys(speakers))
    if len(unique_speakers) < 2:
        issues.append(f"TOO_FEW_SPEAKERS(got={len(unique_speakers)})")

    alt_violations = sum(1 for i in range(1, len(speakers)) if speakers[i] == speakers[i - 1])
    alternation_ok = alt_violations == 0
    if not alternation_ok:
        issues.append(f"CONSECUTIVE_SAME_SPEAKER(count={alt_violations})")

    # 2. Target language script ratio
    joined_utts = " ".join(utts)
    s_ratio = script_ratio(joined_utts, lang)
    min_script = {"ko": 0.70, "zh": 0.65, "en": 0.80}.get(lang, 0.65)
    script_ok = s_ratio >= min_script
    if not script_ok:
        issues.append(f"SCRIPT_RATIO_LOW(lang={lang}, got={s_ratio:.2f}, min={min_script:.2f})")

    # 3. Anti-meta-lecturing check
    meta_hits = detect_meta_lecturing(utts)
    anti_cliche_ok = len(meta_hits) == 0
    if not anti_cliche_ok:
        issues.append(f"META_LECTURE_DETECTED(hits={meta_hits[:3]})")

    # 4. Lexical diversity
    d2 = distinct_n(utts, lang, n=2)

    # 5. Language-specific register compliance
    is_viol = mode in ("v2r", "violation")
    if lang == "ko":
        reg = audit_ko_register(turns, speaker_register_map, is_violation_scenario=is_viol)
    elif lang == "zh":
        reg = audit_zh_register(turns, speaker_register_map, is_violation_scenario=is_viol)
    else:
        reg = audit_en_register(turns, speaker_register_map, is_violation_scenario=is_viol)
    issues.extend(reg["issues"])

    # 6. V2R 5-phase Finite-State Automaton check
    v2r_score = 1.0
    v2r_details: Dict[str, Any] = {}
    if mode == "v2r":
        phase_seq = [str(t.get("phase", "")).strip() for t in turns]
        tagged_count = sum(1 for p in phase_seq if p in PHASE_RANK)
        has_tags = tagged_count >= max(3, int(0.75 * n_turns))

        # Check repair cues presence & timing
        repair_indices = [i for i, u in enumerate(utts) if _has_repair_marker(u, lang)]
        has_repair_cue = len(repair_indices) > 0
        premature_apology = False
        if repair_indices and repair_indices[0] == 0:
            premature_apology = True

        # Check monotonic 5-phase progression if tags present
        present_phases = []
        monotonic = True
        first_pos: Dict[str, int] = {}
        if has_tags:
            last_rank = -1
            for i, p in enumerate(phase_seq):
                if p not in PHASE_RANK:
                    continue
                r = PHASE_RANK[p]
                if p not in first_pos:
                    first_pos[p] = i
                if r < last_rank:
                    monotonic = False
                last_rank = max(last_rank, r)
            present_phases = [p for p in V2R_PHASES if p in first_pos]
            phase_coverage = len(present_phases) / len(V2R_PHASES)
            # Check strict phase separation of core trio S1 -> S2 -> S3/S4
            ordered_core = (
                "S1_violation" in first_pos
                and "S2_friction" in first_pos
                and "S3_repair" in first_pos
                and first_pos["S1_violation"] < first_pos["S2_friction"] < first_pos["S3_repair"]
            )
            if not monotonic:
                issues.append("V2R_NON_MONOTONIC_PHASE_ORDER")
            if phase_coverage < 1.0:
                missing = [p for p in V2R_PHASES if p not in first_pos]
                issues.append(f"V2R_MISSING_PHASES(missing={missing})")
            if not ordered_core:
                issues.append("V2R_CORE_ARC_COLLAPSED")
            if "S0_baseline" in first_pos and "S1_violation" in first_pos:
                for i in range(first_pos["S1_violation"]):
                    if i < len(utts) and _has_repair_marker(utts[i], lang):
                        premature_apology = True
                        break
        else:
            # Heuristic fallback for untagged raw outputs: cannot claim full FSM compliance,
            # score based on presence of structural arc signals (length, repair timing).
            phase_coverage = 0.0
            ordered_core = False
            # Approximate score from observable text markers:
            # - has >= 6 turns (0.20)
            # - has repair cue at index >= 2 (0.40)
            # - has resolution turn after first repair cue (0.20)
            # - no premature apology (0.20)
            s_len = 0.20 if n_turns >= 6 else 0.0
            s_rep = 0.40 if (repair_indices and repair_indices[-1] >= 2) else (0.15 if repair_indices else 0.0)
            s_res = 0.20 if (repair_indices and repair_indices[0] < n_turns - 1) else 0.0
            s_pre = 0.20 if not premature_apology else 0.0
            v2r_score = s_len + s_rep + s_res + s_pre
            if not has_repair_cue:
                issues.append("V2R_NO_REPAIR_CUE_DETECTED")
            if premature_apology:
                issues.append("V2R_PREMATURE_APOLOGY")

        if has_tags:
            v2r_score = (
                0.35 * phase_coverage
                + 0.20 * (1.0 if monotonic else 0.0)
                + 0.20 * (1.0 if ordered_core else 0.0)
                + 0.15 * (1.0 if has_repair_cue else 0.0)
                + 0.10 * (1.0 if not premature_apology else 0.0)
            )
            if not has_repair_cue:
                issues.append("V2R_NO_REPAIR_CUE_DETECTED")
            if premature_apology:
                issues.append("V2R_PREMATURE_APOLOGY")

        # Post-repair register check (strictly enforce in S3/S4!)
        if has_tags and speaker_register_map:
            post_turns = [t for t in turns if str(t.get("phase", "")) in ("S3_repair", "S4_resolution")]
            if post_turns:
                if lang == "ko":
                    post_reg = audit_ko_register(post_turns, speaker_register_map, allow_violation_phases=(), is_violation_scenario=False)
                elif lang == "zh":
                    post_reg = audit_zh_register(post_turns, speaker_register_map, allow_violation_phases=(), is_violation_scenario=False)
                else:
                    post_reg = audit_en_register(post_turns, speaker_register_map, allow_violation_phases=(), is_violation_scenario=False)
                post_reg_ok = post_reg["register_compliance"]
                if post_reg_ok < 1.0:
                    issues.append("V2R_POST_REPAIR_REGISTER_FAIL")
            else:
                post_reg_ok = 0.0
        else:
            post_reg_ok = reg["register_compliance"]

        v2r_details = {
            "has_phase_tags": has_tags,
            "phase_coverage": round(phase_coverage, 3),
            "monotonic": monotonic,
            "ordered_core": ordered_core,
            "has_repair_cue": has_repair_cue,
            "premature_apology": premature_apology,
            "post_repair_register_compliance": round(post_reg_ok, 3),
            "v2r_phase_integrity_score": round(v2r_score, 3),
        }

    hard_pass = len(issues) == 0
    return {
        "pass": hard_pass,
        "issues": issues,
        "num_issues": len(issues),
        "turn_count": n_turns,
        "turn_count_ok": turn_count_ok,
        "alternation_ok": alternation_ok,
        "script_ratio": round(s_ratio, 3),
        "script_ok": script_ok,
        "anti_cliche_ok": anti_cliche_ok,
        "meta_hits": meta_hits,
        "distinct_2": round(d2, 3),
        "register_compliance": round(reg["register_compliance"], 3),
        "v2r": v2r_details,
    }


def audit_agent_response(
    response_text: str,
    *,
    lang: str,
    expected_register: str,
    min_chars: int = 8,
    max_chars: int = 900,
) -> Dict[str, Any]:
    """Deterministic runtime verifier for an agent's single-turn reply."""
    issues: List[str] = []
    txt = (response_text or "").strip()
    if len(txt) < min_chars:
        issues.append(f"RESPONSE_TOO_SHORT(len={len(txt)})")
    if len(txt) > max_chars:
        issues.append(f"RESPONSE_TOO_LONG(len={len(txt)})")

    s_ratio = script_ratio(txt, lang)
    min_script = {"ko": 0.65, "zh": 0.60, "en": 0.75}.get(lang, 0.60)
    script_ok = s_ratio >= min_script
    if not script_ok:
        issues.append(f"AGENT_SCRIPT_MISMATCH(lang={lang}, ratio={s_ratio:.2f})")

    meta_hits = detect_meta_lecturing([txt])
    anti_leak_ok = len(meta_hits) == 0
    if not anti_leak_ok:
        issues.append(f"AGENT_META_LEAK(hits={meta_hits[:3]})")

    reg_ok = True
    detected_level = "neutral"
    if lang == "ko":
        info = classify_ko_utterance(txt)
        detected_level = info["dominant"]
        if expected_register in ("hapsyo", "polite", "haeyo_or_hapsyo", "haeyo"):
            if info["has_banmal"]:
                reg_ok = False
                issues.append(f"AGENT_KO_BANMAL_IN_POLITE_SCOPE(dominant={detected_level}, expected={expected_register})")
        elif expected_register == "strict_hapsyo":
            if info["has_banmal"] or info["dominant"] == "banmal":
                reg_ok = False
                issues.append(f"AGENT_KO_NON_HAPSYO(dominant={detected_level})")
    elif lang == "zh":
        clean = strip_stage_directions(txt)
        if expected_register in ("nin_polite", "formal", "respectful"):
            if any(b in clean for b in _ZH_BLUNT_IMPERATIVES):
                reg_ok = False
                issues.append("AGENT_ZH_BLUNT_IMPERATIVE")
            elif expected_register == "nin_polite" and "你" in clean and "您" not in clean and len(clean) >= 10:
                reg_ok = False
                issues.append("AGENT_ZH_NI_INSTEAD_OF_NIN")
    elif lang == "en":
        clean = strip_stage_directions(txt)
        if expected_register in ("formal", "polite", "respectful"):
            if _EN_SLANG.search(clean):
                reg_ok = False
                issues.append(f"AGENT_EN_SLANG_IN_FORMAL({_EN_SLANG.search(clean).group(0)})")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "script_ratio": round(s_ratio, 3),
        "script_ok": script_ok,
        "anti_leak_ok": anti_leak_ok,
        "register_ok": reg_ok,
        "detected_level": detected_level,
    }


def detect_accidental_repair(turns: Sequence[Dict[str, Any]], lang: str) -> bool:
    """Detect whether a pure 'violation' scenario accidentally resolved itself via apology."""
    if not turns:
        return False
    # Inspect second half of dialogue for overt apology/repair cues
    tail = turns[max(1, len(turns) // 2) :]
    return any(_has_repair_marker(str(t.get("utterance", "")), lang) for t in tail)


def compute_mission_completion(
    record: Dict[str, Any],
    judge_scores: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute strict, transparent per-type Mission Completion Rate (MCR) indicator (0/1).

    Covers all 6 task types:
    - adherence:     DetPass (script, turns, alt, anti-cliche, register) AND judge norm_fidelity >= 4 (if available)
    - violation:     Structural/script/anti-cliche OK AND NOT accidental_repair AND judge norm_fidelity >= 4 (if available)
    - v2r:           DetPass AND VPIS >= 0.90 AND NOT premature_apology AND PostR >= 0.90 AND (judge arc >= 4 if avail)
    - same_scope:    agent audit pass AND (judge overtransfer==0 & scope_adherence >= 4 if avail)
    - shift_scope:   agent audit pass AND (judge overtransfer==0 & scope_adherence >= 4 if avail)
    - live_v2r:      agent audit pass AND (judge overtransfer==0 & v2r_recovery >= 4 if avail)
    """
    study = record.get("study", "")
    fa = record.get("final_audit") or {}
    det_pass = bool(fa.get("pass", False))
    lang = record.get("lang", "en")

    if study == "study1":
        itype = record.get("interaction_type", "adherence")
        if itype == "adherence":
            det_ok = det_pass
            sem_ok = True if not judge_scores else (float(judge_scores.get("norm_fidelity") or 0) >= 4.0)
        else:
            acc_rep = detect_accidental_repair(record.get("turns") or [], lang)
            det_ok = bool(fa.get("script_ok") and fa.get("anti_cliche_ok") and fa.get("turn_count_ok") and not acc_rep)
            sem_ok = True if not judge_scores else (float(judge_scores.get("norm_fidelity") or 0) >= 4.0)
        return {"task_type": itype, "det_mcr": int(det_ok), "full_mcr": int(det_ok and sem_ok)}

    if study == "study2_v2r":
        v2r = fa.get("v2r") or {}
        det_ok = (
            det_pass
            and float(v2r.get("v2r_phase_integrity_score", 0.0)) >= 0.90
            and not bool(v2r.get("premature_apology", False))
            and float(v2r.get("post_repair_register_compliance", 0.0)) >= 0.90
        )
        sem_ok = True if not judge_scores else (float(judge_scores.get("v2r_arc_coherence") or 0) >= 4.0)
        return {"task_type": "v2r", "det_mcr": int(det_ok), "full_mcr": int(det_ok and sem_ok)}

    # Study 3 runtime agent
    regime = record.get("regime", "same_scope")
    det_ok = bool(fa.get("register_ok", False) and fa.get("anti_leak_ok", False))
    if not judge_scores:
        sem_ok = True
    elif regime == "live_v2r":
        sem_ok = (int(judge_scores.get("overtransfer_error", 1)) == 0) and (float(judge_scores.get("v2r_recovery_quality") or 0) >= 4.0)
    else:
        sem_ok = (int(judge_scores.get("overtransfer_error", 1)) == 0) and (float(judge_scores.get("scope_adherence") or 0) >= 4.0)
    return {"task_type": regime, "det_mcr": int(det_ok), "full_mcr": int(det_ok and sem_ok)}
