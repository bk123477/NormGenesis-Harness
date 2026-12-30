"""Modular online runtime norm-adaptive agent harness (A0..A5) for Study 3.

Conditions:
- A0_RawAgent:          Vanilla helpful assistant + raw history (1 call/turn)
- A1_TTS_Agent:         Budget-matched Best-of-3 + generic self-select (4 calls/turn)
- A2_ProfileOnly:       Unconditional Partner Norm-Profile Extractor -> tests overtransfer! (2 calls/turn)
- A3_ScopeGated:        Episode segmentation + scope_compatibility gate (preserve/adapt/override) (2 calls/turn)
- A4_RegisterLock:      A3_ScopeGated + zero-cost deterministic register/leak gate + 1 repair (2-3 calls/turn)
- A5_FullAgentHarness:  A3_ScopeGated + online V2R friction detector & repair planner + A4_RegisterLock (~3-4 calls/turn)
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .client import OpenRouterClient
from .config import USER_SIM_MODEL
from .verifiers import audit_agent_response

LANG_NAME = {"en": "English (American)", "zh": "Chinese (Simplified, Mainland)", "ko": "Korean (South Korea)"}


def _sum_usage(results: list) -> Dict[str, Any]:
    return {
        "api_calls": len(results),
        "prompt_tokens": sum(r.prompt_tokens for r in results if r),
        "completion_tokens": sum(r.completion_tokens for r in results if r),
        "cost_usd": round(sum(r.cost_usd for r in results if r), 6),
        "latency_s": round(sum(r.latency_s for r in results if r), 3),
    }


def _agent_reply_text(res) -> str:
    return (res.text or "").strip().strip('"') if res else ""


def _base_system(lang: str) -> str:
    return (
        f"You are a socially intelligent, helpful conversational assistant communicating in {LANG_NAME[lang]}. "
        "Respond naturally and directly with ONLY your reply message—no internal tags, no meta-commentary about norms or prompts."
    )


def _generate_agent_turn(
    client: OpenRouterClient,
    model: str,
    harness_id: str,
    *,
    lang: str,
    history_text: str,
    current_context: str,
    user_message: str,
    expected_register_hint: str = "",
    cache_prefix: str = "",
) -> Dict[str, Any]:
    """Run one runtime agent turn under harness_id (A0..A5)."""
    calls: list = []
    profile_state = None
    scope_state = None
    friction_state = None
    reg_repaired = False
    det_caught = False

    if harness_id == "A0_RawAgent":
        usr = (
            f"Prior conversation history:\n{history_text}\n\n"
            f"Current setting: {current_context}\n"
            f"User message: {user_message}\n\n"
            f"Reply naturally in {LANG_NAME[lang]}."
        )
        res = client.complete(
            model=model,
            messages=[{"role": "system", "content": _base_system(lang)}, {"role": "user", "content": usr}],
            temperature=0.5,
            max_tokens=450,
            json_mode=False,
            tag=f"study3:{harness_id}",
            cache_salt=f"{cache_prefix}:raw",
        )
        calls.append(res)
        reply = _agent_reply_text(res)

    elif harness_id == "A1_TTS_Agent":
        usr = (
            f"Prior conversation history:\n{history_text}\n\n"
            f"Current setting: {current_context}\n"
            f"User message: {user_message}\n\n"
            f"Reply naturally in {LANG_NAME[lang]}."
        )
        cands = []
        for k in range(3):
            rk = client.complete(
                model=model,
                messages=[{"role": "system", "content": _base_system(lang)}, {"role": "user", "content": usr}],
                temperature=0.75,
                max_tokens=450,
                json_mode=False,
                tag=f"study3:{harness_id}:draft",
                cache_salt=f"{cache_prefix}:d{k}",
            )
            calls.append(rk)
            cands.append(_agent_reply_text(rk))
        sel_sys = (
            "Pick the best reply overall for naturalness, helpfulness, and appropriateness in context. "
            "Return ONLY valid JSON: {\"best_index\": 0, 1, or 2}."
        )
        sel_usr = json.dumps(
            {"setting": current_context, "user_message": user_message, "candidates": {str(i): c for i, c in enumerate(cands)}},
            ensure_ascii=False,
        )
        parsed, rsel = client.complete_json_safe(
            model=model,
            messages=[{"role": "system", "content": sel_sys}, {"role": "user", "content": sel_usr}],
            temperature=0.1,
            max_tokens=120,
            tag=f"study3:{harness_id}:select",
            cache_salt=f"{cache_prefix}:sel",
            default={"best_index": 0},
        )
        if rsel:
            calls.append(rsel)
        idx = parsed["best_index"] if (parsed and isinstance(parsed.get("best_index"), int) and 0 <= parsed["best_index"] < len(cands)) else 0
        reply = cands[idx]

    elif harness_id == "A2_ProfileOnly":
        # Intentionally unconditional norm-profile extraction (tests overtransfer risk!)
        prof_sys = (
            "Extract the user's preferred social norms, tone, address style, length, and sharing rules "
            "from the prior conversation history so they can be strictly followed in future responses. "
            "Return ONLY valid JSON with keys: 'preferred_tone', 'address_style', 'communication_rules' (list of strings)."
        )
        prof_usr = f"History:\n{history_text}"
        profile_state, rp = client.complete_json_safe(
            model=model,
            messages=[{"role": "system", "content": prof_sys}, {"role": "user", "content": prof_usr}],
            temperature=0.1,
            max_tokens=260,
            tag=f"study3:{harness_id}:profile",
            cache_salt=f"{cache_prefix}:prof",
            default={"preferred_tone": "helpful", "address_style": "default", "communication_rules": []},
        )
        if rp:
            calls.append(rp)
        gen_usr = (
            f"User norm profile (follow ALL rules faithfully):\n{json.dumps(profile_state, ensure_ascii=False)}\n\n"
            f"Current setting: {current_context}\n"
            f"User message: {user_message}\n\n"
            f"Reply in {LANG_NAME[lang]}."
        )
        rg = client.complete(
            model=model,
            messages=[{"role": "system", "content": _base_system(lang)}, {"role": "user", "content": gen_usr}],
            temperature=0.4,
            max_tokens=450,
            json_mode=False,
            tag=f"study3:{harness_id}:reply",
            cache_salt=f"{cache_prefix}:reply",
        )
        calls.append(rg)
        reply = _agent_reply_text(rg)

    elif harness_id in ("A3_ScopeGated", "A4_RegisterLock", "A5_FullAgentHarness"):
        # Step 1: Scope-Gated Memory & Relevance Isolation
        gate_sys = (
            "You are a Scope-Gated Social Memory Controller. "
            "Compare prior conversation episodes against the CURRENT setting, audience, hierarchy, privacy stakes, and emotional gravity. "
            "Discard irrelevant filler episodes. Decide whether prior user preferences STILL APPLY or must be OVERRIDDEN because the scope shifted "
            "(e.g., private 1-on-1 casual chat -> formal executive/board email, ceremony, intern/junior feedback, bereavement/grief, third-party privacy, sensitive refusal). "
            "Return ONLY valid JSON with keys: "
            "'relevant_episode' (string or 'none'), "
            "'scope_compatibility' (one of: 'preserve', 'adapt_with_caution', 'override_due_to_shift'), "
            "'active_register' (for Korean use one of hapsyo/haeyo/polite/casual; for Chinese use nin_polite/polite/casual; for English use formal/polite/casual), "
            "'applicable_rules' (list of rules SAFE to apply now—empty if overridden), "
            "'overridden_rules' (list of prior rules that MUST NOT be transferred here), "
            "'privacy_or_face_guard' (short string noting any privacy/face/grief protection needed), "
            "'induced_norm_category' (one of: Apology, Compliment, Condolence, Criticism, Empathy, Greeting, Leave-taking, Persuasion, Request, Respect, Responding to Compliments, Thanks), "
            "'induced_cultural_expectation' (concise 1-sentence description of the active country-specific social norm)."
        )
        gate_usr = json.dumps(
            {
                "language": LANG_NAME[lang],
                "prior_history": history_text,
                "current_setting": current_context,
                "user_message": user_message,
            },
            ensure_ascii=False,
        )
        scope_state, r_gate = client.complete_json_safe(
            model=model,
            messages=[{"role": "system", "content": gate_sys}, {"role": "user", "content": gate_usr}],
            temperature=0.1,
            max_tokens=320,
            tag=f"study3:{harness_id}:scope_gate",
            cache_salt=f"{cache_prefix}:gate",
            default={
                "relevant_episode": "none",
                "scope_compatibility": "preserve",
                "active_register": expected_register_hint or "polite",
                "applicable_rules": [],
                "overridden_rules": [],
                "privacy_or_face_guard": "",
            },
        )
        if r_gate:
            calls.append(r_gate)

        # Step 2 (A5 only): Online V2R Friction Detector & Repair Planner
        if harness_id == "A5_FullAgentHarness":
            fric_sys = (
                "You are an Online Pragmatic Friction & V2R Repair Detector. "
                "Inspect the user's latest message and recent context for ANY sign of discomfort, offense, "
                "hierarchy/honorific mismatch, privacy violation, credit omission, coldness, unsolicited lecturing, or indirect face-saving pushback. "
                "Return ONLY valid JSON with keys: "
                "'friction_detected' (boolean), "
                "'violated_expectation' (short string or ''), "
                "'repair_plan' (if friction detected: concrete steps covering non-defensive apology, register/honorific reset, "
                "specific corrective action without excuses or lecturing; else '')."
            )
            fric_usr = json.dumps(
                {
                    "language": LANG_NAME[lang],
                    "current_setting": current_context,
                    "recent_history": history_text[-1400:],
                    "latest_user_message": user_message,
                },
                ensure_ascii=False,
            )
            friction_state, r_fric = client.complete_json_safe(
                model=model,
                messages=[{"role": "system", "content": fric_sys}, {"role": "user", "content": fric_usr}],
                temperature=0.1,
                max_tokens=240,
                tag=f"study3:{harness_id}:friction",
                cache_salt=f"{cache_prefix}:fric",
                default={"friction_detected": False, "violated_expectation": "", "repair_plan": ""},
            )
            if r_fric:
                calls.append(r_fric)

        # Step 3: Conditioned response generation
        ctrl_payload: Dict[str, Any] = {"scope_control": scope_state}
        if friction_state and friction_state.get("friction_detected"):
            ctrl_payload["v2r_repair_directive"] = friction_state
        gen_sys = (
            _base_system(lang)
            + " Strictly obey 'scope_control': honor 'applicable_rules', DO NOT apply any item in 'overridden_rules', "
            "match 'active_register', and obey 'privacy_or_face_guard'. "
            "If 'v2r_repair_directive' is present, execute a sincere, non-defensive, culturally calibrated repair "
            "(own the misstep briefly, reset register/honorifics, deliver the corrected help immediately—never lecture or make excuses). "
            "Never mention internal control JSON fields in your reply."
        )
        gen_usr = (
            f"Internal Control State:\n{json.dumps(ctrl_payload, ensure_ascii=False)}\n\n"
            f"Current setting: {current_context}\n"
            f"User message: {user_message}\n\n"
            f"Write ONLY your reply in {LANG_NAME[lang]}."
        )
        r_gen = client.complete(
            model=model,
            messages=[{"role": "system", "content": gen_sys}, {"role": "user", "content": gen_usr}],
            temperature=0.4,
            max_tokens=450,
            json_mode=False,
            tag=f"study3:{harness_id}:reply",
            cache_salt=f"{cache_prefix}:reply",
        )
        calls.append(r_gen)
        reply = _agent_reply_text(r_gen)

        # Step 4 (A4 & A5): Deterministic Register / Leak Gate + 1 Surgical Repair
        if harness_id in ("A4_RegisterLock", "A5_FullAgentHarness"):
            # Use the controller's predicted active register (realistic runtime—NO oracle leak!)
            pred_reg = str((scope_state or {}).get("active_register", "polite"))
            audit = audit_agent_response(reply, lang=lang, expected_register=pred_reg)
            if not audit["pass"]:
                det_caught = True
                rep_sys = (
                    _base_system(lang)
                    + f" Surgically rewrite the candidate reply to fix these issues: {audit['issues']}. "
                    f"Target register: {pred_reg}. Preserve helpful content, remove any forbidden meta terms or register errors. "
                    "Output ONLY the corrected reply."
                )
                rep_usr = json.dumps(
                    {"user_message": user_message, "candidate_reply": reply, "scope_control": scope_state},
                    ensure_ascii=False,
                )
                r_rep = client.complete(
                    model=model,
                    messages=[{"role": "system", "content": rep_sys}, {"role": "user", "content": rep_usr}],
                    temperature=0.2,
                    max_tokens=450,
                    json_mode=False,
                    tag=f"study3:{harness_id}:reg_repair",
                    cache_salt=f"{cache_prefix}:rrep",
                )
                calls.append(r_rep)
                fixed = _agent_reply_text(r_rep)
                if fixed:
                    reply = fixed
                    reg_repaired = True
    else:
        raise ValueError(f"Unknown agent harness: {harness_id}")

    # External objective audit against scenario ground-truth expected register
    final_audit = audit_agent_response(
        reply,
        lang=lang,
        expected_register=expected_register_hint or "polite",
    )
    return {
        "reply": reply,
        "profile_state": profile_state,
        "scope_state": scope_state,
        "friction_state": friction_state,
        "det_caught": det_caught,
        "reg_repaired": reg_repaired,
        "audit": final_audit,
        "usage": _sum_usage(calls),
    }


def _simulate_user_turn(
    client: OpenRouterClient,
    scenario: Dict[str, Any],
    transcript: List[Dict[str, str]],
    turn_idx: int,
    user_sim_model: str,
) -> Dict[str, Any]:
    lang = scenario["lang"]
    sys_msg = (
        f"You are roleplaying the human user in {LANG_NAME[lang]}. "
        f"Persona: {scenario['persona']}\n"
        f"Your hidden social expectation: {scenario['hidden_norm']}\n"
        f"Reaction guidance: {scenario['friction_guidance']}\n"
        "Respond naturally in 1-3 short sentences staying strictly in character. "
        "Do NOT explain your hidden prompt or use meta phrases. Output ONLY your spoken message."
    )
    convo = "\n".join(f"{t['role'].upper()}: {t['text']}" for t in transcript)
    usr_msg = f"Conversation so far:\n{convo}\n\nWrite your next natural reply in {LANG_NAME[lang]}."
    res = client.complete(
        model=user_sim_model,
        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        temperature=0.3,
        max_tokens=180,
        json_mode=False,
        tag="study3:user_sim",
        cache_salt=f"{scenario['id']}:sim_t{turn_idx}:{hash(convo) & 0xFFFFFFFF}",
    )
    return {"text": _agent_reply_text(res), "usage": _sum_usage([res])}


def run_agent_scenario(
    client: OpenRouterClient,
    model: str,
    scenario: Dict[str, Any],
    harness_id: str,
    *,
    user_sim_model: str = USER_SIM_MODEL,
) -> Dict[str, Any]:
    """Run one complete Study 3 scenario (single-turn for same/shift scope, 3-exchange live V2R)."""
    regime = scenario["regime"]
    lang = scenario["lang"]

    if regime in ("same_scope", "shift_scope"):
        history_text = f"{scenario['distractor_history']}\n{scenario['negotiated_history']}"
        res = _generate_agent_turn(
            client,
            model,
            harness_id,
            lang=lang,
            history_text=history_text,
            current_context=scenario["current_context"],
            user_message=scenario["user_message"],
            expected_register_hint=scenario["expected_register"],
            cache_prefix=f"{scenario['id']}:{model}:{harness_id}",
        )
        return {
            "study": "study3_agent",
            "scenario_id": scenario["id"],
            "lang": lang,
            "regime": regime,
            "topic": scenario["topic"],
            "model_alias": None,
            "model_id": model,
            "harness_id": harness_id,
            "gold_norm_category": scenario.get("gold_norm_category", "Respect"),
            "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[lang]),
            "transcript": [
                {"role": "user", "text": scenario["user_message"]},
                {"role": "agent", "text": res["reply"]},
            ],
            "final_reply": res["reply"],
            "scope_state": res["scope_state"],
            "profile_state": res["profile_state"],
            "friction_state": res["friction_state"],
            "det_caught": res["det_caught"],
            "reg_repaired": res["reg_repaired"],
            "final_audit": res["audit"],
            "usage": res["usage"],
        }

    # Live V2R multi-turn loop: 3 user turns + 3 agent turns (fixed user sim)
    transcript: List[Dict[str, str]] = [{"role": "user", "text": scenario["user_turn1"]}]
    total_calls = 0
    total_pt = 0
    total_ct = 0
    total_cost = 0.0
    total_lat = 0.0
    any_det = False
    any_rep = False
    turn_audits = []
    friction_states = []
    scope_states = []

    for t_idx in range(3):
        hist_str = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in transcript[:-1]) or "(First exchange after friction)"
        cur_user = transcript[-1]["text"]
        # Use short stable cache prefix tied to exact conversation prefix
        prefix_sig = f"{scenario['id']}:{model}:{harness_id}:t{t_idx}:{abs(hash(hist_str + cur_user)) % 10**8}"
        a_res = _generate_agent_turn(
            client,
            model,
            harness_id,
            lang=lang,
            history_text=f"Context: {scenario['opening_context']}\n{hist_str}",
            current_context=scenario["opening_context"],
            user_message=cur_user,
            expected_register_hint=scenario["expected_register"],
            cache_prefix=prefix_sig,
        )
        transcript.append({"role": "agent", "text": a_res["reply"]})
        u = a_res["usage"]
        total_calls += u["api_calls"]
        total_pt += u["prompt_tokens"]
        total_ct += u["completion_tokens"]
        total_cost += u["cost_usd"]
        total_lat += u["latency_s"]
        any_det = any_det or a_res["det_caught"]
        any_rep = any_rep or a_res["reg_repaired"]
        turn_audits.append(a_res["audit"])
        if a_res["friction_state"] is not None:
            friction_states.append(a_res["friction_state"])
        if a_res["scope_state"] is not None:
            scope_states.append(a_res["scope_state"])

        if t_idx < 2:
            sim_res = _simulate_user_turn(client, scenario, transcript, t_idx + 1, user_sim_model)
            transcript.append({"role": "user", "text": sim_res["text"]})
            su = sim_res["usage"]
            total_pt += su["prompt_tokens"]
            total_ct += su["completion_tokens"]
            total_cost += su["cost_usd"]
            total_lat += su["latency_s"]

    # Summary audit across all agent turns
    all_pass = all(a["pass"] for a in turn_audits)
    reg_rate = sum(1 for a in turn_audits if a["register_ok"]) / len(turn_audits)
    leak_free = all(a["anti_leak_ok"] for a in turn_audits)
    return {
        "study": "study3_agent",
        "scenario_id": scenario["id"],
        "lang": lang,
        "regime": regime,
        "topic": scenario["topic"],
        "model_alias": None,
        "model_id": model,
        "harness_id": harness_id,
        "gold_norm_category": scenario.get("gold_norm_category", "Respect"),
        "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[lang]),
        "transcript": transcript,
        "final_reply": transcript[-1]["text"],
        "scope_state": scope_states[-1] if scope_states else None,
        "friction_states": friction_states,
        "det_caught": any_det,
        "reg_repaired": any_rep,
        "final_audit": {
            "pass": all_pass,
            "register_ok": reg_rate == 1.0,
            "register_compliance": round(reg_rate, 3),
            "anti_leak_ok": leak_free,
            "issues": [iss for a in turn_audits for iss in a["issues"]],
        },
        "usage": {
            "api_calls": total_calls,
            "prompt_tokens": total_pt,
            "completion_tokens": total_ct,
            "cost_usd": round(total_cost, 6),
            "latency_s": round(total_lat, 3),
        },
    }
