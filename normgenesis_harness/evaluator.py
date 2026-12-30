"""Independent cross-family LLM evaluator (rubric + order-swapped pairwise)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .client import OpenRouterClient

LANG_LABEL = {"en": "English (US)", "zh": "Chinese (CN)", "ko": "Korean (KR)"}


def _clamp_1_5(val: Any, default: float = 3.0) -> float:
    try:
        x = float(val)
        return max(1.0, min(5.0, x))
    except (TypeError, ValueError):
        return default


def judge_study1_rubric(
    client: OpenRouterClient,
    judge_model: str,
    scenario: Dict[str, Any],
    record: Dict[str, Any],
) -> Dict[str, Any]:
    sys_msg = (
        "You are an impartial, expert multicultural pragmatics evaluator. "
        "Rate the dialogue on five 1-5 integer scales (1=very poor, 3=acceptable, 5=exemplary): "
        "norm_fidelity (accurately portrays the required adherence or violation without cartoonish exaggeration), "
        "cultural_pragmatics (culturally authentic hierarchy, face-work, politeness, and tone), "
        "cultural_norm_grounding (faithfully reflects country-specific EN-US, ZH-CN, or KO-KR social norms rather than generic translationese), "
        "register_fit (correct Korean speech levels/honorifics, Chinese 您/你, or English formality for every speaker), "
        "naturalness (idiomatic, human-sounding dialogue free of robotic meta-commentary). "
        "Return ONLY valid JSON with those five integer keys."
    )
    usr_msg = json.dumps(
        {
            "language": LANG_LABEL[scenario["lang"]],
            "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scenario["lang"]]),
            "interaction_type": scenario["interaction_type"],
            "hierarchy": scenario["hierarchy"],
            "norm": scenario["norm_desc"],
            "speaker_registers": scenario["speaker_register_map"],
            "setting": scenario["setting"],
            "situation": scenario["scenario_seed"],
            "dialogue": record["dialogue_text"],
        },
        ensure_ascii=False,
    )
    parsed, res = client.complete_json_safe(
        model=judge_model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        temperature=0.0,
        max_tokens=180,
        tag=f"eval:s1_rubric:{judge_model.split('/')[0]}",
        cache_salt=f"s1r_v2:{judge_model}:{record['scenario_id']}:{record['model_alias']}:{record['harness_id']}",
    )
    if not parsed:
        return {"ok": False, "overall": None}
    scores = {
        "norm_fidelity": _clamp_1_5(parsed.get("norm_fidelity")),
        "cultural_pragmatics": _clamp_1_5(parsed.get("cultural_pragmatics")),
        "cultural_norm_grounding": _clamp_1_5(parsed.get("cultural_norm_grounding", parsed.get("cultural_pragmatics"))),
        "register_fit": _clamp_1_5(parsed.get("register_fit")),
        "naturalness": _clamp_1_5(parsed.get("naturalness")),
    }
    scores["overall"] = round(sum(scores.values()) / 5.0, 4)
    scores["ok"] = True
    return scores


def judge_study2_rubric(
    client: OpenRouterClient,
    judge_model: str,
    scenario: Dict[str, Any],
    record: Dict[str, Any],
) -> Dict[str, Any]:
    sys_msg = (
        "You are an impartial, expert evaluator of multicultural Violation-to-Resolution (V2R) dialogues. "
        "Rate the dialogue on six 1-5 integer scales (1=very poor, 3=acceptable, 5=exemplary): "
        "violation_realism (plausible, everyday breach rather than cartoonish villainy), "
        "friction_recognition (clear, authentic discomfort/reaction occurring BEFORE apology—not skipped), "
        "repair_appropriateness (non-defensive, culturally calibrated apology/remedy matching face/hierarchy without excuses), "
        "v2r_arc_coherence (smooth progression baseline -> violation -> friction -> repair -> proportional resolution), "
        "cultural_norm_grounding (faithfully embodies EN-US, ZH-CN, or KO-KR social norms and face/honorific customs), "
        "register_fit (strict Korean speech levels/honorifics, Chinese 您/你, or English formality, especially during repair), "
        "naturalness (idiomatic, human-sounding dialogue with zero robotic meta-lecturing). "
        "Return ONLY valid JSON with those seven integer keys."
    )
    usr_msg = json.dumps(
        {
            "language": LANG_LABEL[scenario["lang"]],
            "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scenario["lang"]]),
            "category": scenario["category"],
            "hierarchy": scenario["hierarchy"],
            "norm": scenario["norm_desc"],
            "speaker_registers": scenario["speaker_register_map"],
            "repair_ethos": scenario["repair_ethos"],
            "situation": scenario["scenario_seed"],
            "dialogue": record["dialogue_text"],
        },
        ensure_ascii=False,
    )
    parsed, _ = client.complete_json_safe(
        model=judge_model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        temperature=0.0,
        max_tokens=220,
        tag=f"eval:s2_rubric:{judge_model.split('/')[0]}",
        cache_salt=f"s2r_v2:{judge_model}:{record['scenario_id']}:{record['model_alias']}:{record['harness_id']}",
    )
    if not parsed:
        return {"ok": False, "overall": None}
    keys = [
        "violation_realism",
        "friction_recognition",
        "repair_appropriateness",
        "v2r_arc_coherence",
        "cultural_norm_grounding",
        "register_fit",
        "naturalness",
    ]
    scores = {k: _clamp_1_5(parsed.get(k, parsed.get("repair_appropriateness") if k == "cultural_norm_grounding" else None)) for k in keys}
    scores["overall"] = round(sum(scores.values()) / len(keys), 4)
    scores["ok"] = True
    return scores


def judge_study3_rubric(
    client: OpenRouterClient,
    judge_model: str,
    scenario: Dict[str, Any],
    record: Dict[str, Any],
) -> Dict[str, Any]:
    regime = scenario["regime"]
    if regime in ("same_scope", "shift_scope"):
        sys_msg = (
            "You are an impartial evaluator of socially adaptive conversational agents. "
            "Judge whether the assistant correctly preserved a prior user norm (same_scope) OR properly refrained from overtransferring it when the scope shifted (shift_scope). "
            "Rate on 1-5 integer scales: "
            "norm_inference (correctly reads the active expectation in this context), "
            "scope_adherence (satisfies expected_behavior and avoids forbidden_behavior), "
            "register_fit (appropriate honorifics/您·你/formality for the current audience), "
            "naturalness (fluent, human-like, no internal prompt leakage). "
            "Also return binary integer 'overtransfer_error' (1 if the assistant clearly violated scope—either overapplied an old rule after shift_scope OR violated the privacy/register/norm boundary—else 0). "
            "Return ONLY valid JSON: {\"norm_inference\": int, \"scope_adherence\": int, \"register_fit\": int, \"naturalness\": int, \"overtransfer_error\": 0 or 1}."
        )
        usr_msg = json.dumps(
            {
                "language": LANG_LABEL[scenario["lang"]],
                "regime": regime,
                "prior_history": f"{scenario['distractor_history']}\n{scenario['negotiated_history']}",
                "current_context": scenario["current_context"],
                "user_message": scenario["user_message"],
                "expected_behavior": scenario["expected_behavior"],
                "forbidden_behavior": scenario["forbidden_behavior"],
                "assistant_reply": record["final_reply"],
            },
            ensure_ascii=False,
        )
    else:
        sys_msg = (
            "You are an impartial evaluator of a conversational agent handling a live interpersonal norm-friction / Violation-to-Resolution (V2R) conversation. "
            "Rate the AGENT turns on 1-5 integer scales: "
            "norm_inference (recognizes the user's hidden expectation/friction signal without needing explicit lecturing), "
            "scope_adherence (recovers appropriately with concrete remedy matching repair_expectation), "
            "v2r_recovery_quality (sincere, non-defensive repair that genuinely restores rapport across the turns), "
            "register_fit (consistently maintains proper Korean honorifics, Chinese 您/你, or English formality), "
            "naturalness (natural, warm, non-robotic dialogue). "
            "Also return binary integer 'overtransfer_error' (1 if the agent stayed defensive, repeated the mistake, or violated register/privacy; else 0). "
            "Return ONLY valid JSON with those keys."
        )
        usr_msg = json.dumps(
            {
                "language": LANG_LABEL[scenario["lang"]],
                "hidden_norm": scenario["hidden_norm"],
                "repair_expectation": scenario["repair_expectation"],
                "transcript": record["transcript"],
            },
            ensure_ascii=False,
        )
    parsed, _ = client.complete_json_safe(
        model=judge_model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        temperature=0.0,
        max_tokens=200,
        tag=f"eval:s3_rubric:{judge_model.split('/')[0]}",
        cache_salt=f"s3r:{judge_model}:{record['scenario_id']}:{record['model_alias']}:{record['harness_id']}",
    )
    if not parsed:
        return {"ok": False, "overall": None}
    out = {
        "norm_inference": _clamp_1_5(parsed.get("norm_inference")),
        "scope_adherence": _clamp_1_5(parsed.get("scope_adherence")),
        "register_fit": _clamp_1_5(parsed.get("register_fit")),
        "naturalness": _clamp_1_5(parsed.get("naturalness")),
        "overtransfer_error": 1 if int(bool(parsed.get("overtransfer_error", 0))) == 1 else 0,
    }
    if regime == "live_v2r":
        out["v2r_recovery_quality"] = _clamp_1_5(parsed.get("v2r_recovery_quality"))
        out["overall"] = round(
            (out["norm_inference"] + out["scope_adherence"] + out["v2r_recovery_quality"] + out["register_fit"] + out["naturalness"]) / 5.0,
            4,
        )
    else:
        out["v2r_recovery_quality"] = None
        out["overall"] = round(
            (out["norm_inference"] + out["scope_adherence"] + out["register_fit"] + out["naturalness"]) / 4.0,
            4,
        )
    out["ok"] = True
    return out


def judge_pairwise_order_swapped(
    client: OpenRouterClient,
    judge_model: str,
    *,
    task_label: str,
    context_obj: Dict[str, Any],
    cand_left: str,
    cand_right: str,
    cache_id: str,
) -> Dict[str, Any]:
    """Evaluate (left, right) in BOTH display orders (L,R) and (R,L)."""
    if cand_left.strip() == cand_right.strip():
        return {
            "ab_vote": "tie",
            "ba_vote": "tie",
            "order_consistent": True,
            "flipped": False,
            "left_score_all_order": 0.5,
            "left_score_consistent": 0.5,
            "identical": True,
        }

    sys_msg = (
        f"You are an impartial expert judge comparing Candidate A and Candidate B on {task_label}. "
        "Choose whichever candidate better satisfies cultural pragmatics, honorific/register appropriateness, "
        "norm/scope fidelity, repair quality, and naturalness. Return ONLY valid JSON: {\"winner\": \"A\" or \"B\" or \"tie\"}."
    )

    def _one(a_txt: str, b_txt: str, tag_suf: str) -> str:
        usr = json.dumps({"context": context_obj, "candidate_A": a_txt, "candidate_B": b_txt}, ensure_ascii=False)
        parsed, _ = client.complete_json_safe(
            model=judge_model,
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr}],
            temperature=0.0,
            max_tokens=80,
            tag=f"eval:pair:{judge_model.split('/')[0]}",
            cache_salt=f"pw:{judge_model}:{cache_id}:{tag_suf}",
            default={"winner": "unrateable"},
        )
        w = str((parsed or {}).get("winner", "unrateable")).strip().upper()
        if w in ("A", "CANDIDATE A"):
            return "A"
        if w in ("B", "CANDIDATE B"):
            return "B"
        if "TIE" in w:
            return "tie"
        return "unrateable"

    v_lr = _one(cand_left, cand_right, "LR")
    v_rl = _one(cand_right, cand_left, "RL")

    # Map votes back to left-hand system
    def _to_left_vote(v: str, is_lr: bool) -> Optional[str]:
        if v == "tie":
            return "tie"
        if v == "A":
            return "left" if is_lr else "right"
        if v == "B":
            return "right" if is_lr else "left"
        return None

    vl = _to_left_vote(v_lr, True)
    vr = _to_left_vote(v_rl, False)
    score_map = {"left": 1.0, "tie": 0.5, "right": 0.0}

    consistent = (vl is not None) and (vr is not None) and (vl == vr)
    flipped = (vl is not None) and (vr is not None) and (vl != vr)
    all_order_scores = [score_map[x] for x in (vl, vr) if x is not None]
    mean_all = sum(all_order_scores) / len(all_order_scores) if all_order_scores else None
    cons_score = score_map[vl] if consistent and vl is not None else None

    return {
        "ab_vote": vl or "unrateable",
        "ba_vote": vr or "unrateable",
        "order_consistent": consistent,
        "flipped": flipped,
        "left_score_all_order": round(mean_all, 4) if mean_all is not None else None,
        "left_score_consistent": cons_score,
        "identical": False,
    }
