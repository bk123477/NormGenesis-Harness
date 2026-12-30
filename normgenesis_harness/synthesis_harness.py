"""Modular 4-layer synthesis harness (H0..H5) for Studies 1 and 2.

Conditions:
- H0_Raw:        Single-pass natural prompt (NormGenesis-style baseline)
- H1_TTS:        Budget-matched Best-of-3 raw drafts + generic self-selection (4 calls)
- H2_Contract:   C_norm only — structured Cultural & Pragmatic Contract (1 call)
- H3_V2R_FSM:    C_norm + M_fsm — explicit phase beat-sheet then realization (2 calls)
- H4_DetVerify:  C_norm + M_fsm + V_det (zero-cost deterministic) + R_loop (2-4 calls)
- H5_Full:       C_norm + M_fsm + V_hyb (V_det + Semantic Critic) + R_loop (~3-4 calls)
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from .client import OpenRouterClient
from .normbank import retrieve_cultural_norms
from .verifiers import AV_PHASES, V2R_PHASES, audit_dialogue, parse_dialogue_text

LANG_NAME = {"en": "English (American)", "zh": "Chinese (Simplified, Mainland)", "ko": "Korean (South Korea)"}


def _build_contract(scenario: Dict[str, Any], mode: str, *, include_normbank: bool = False) -> Dict[str, Any]:
    """Layer 1 (C_norm): Compile deterministic machine-readable cultural & pragmatic contract."""
    phases = list(V2R_PHASES) if mode == "v2r" else list(AV_PHASES)
    reg_map = scenario["speaker_register_map"]
    lang = scenario["lang"]
    if lang == "ko":
        lang_rules = (
            "Respect Korean speech levels strictly: hapsyo (-습니다/-습니까/-겠습니다), "
            "haeyo (-요/-세요/-게요), banmal (only for peers or intentional V2R S1_violation if norm is honorifics). "
            "Keep appropriate honorific titles (호칭: 부장님/과장님/교수님/선배님/어르신)."
        )
    elif lang == "zh":
        lang_rules = (
            "Respect Chinese address and face-work strictly: use 您 (nin) consistently when addressing superiors/elders "
            "outside intentional S1_violation; preserve 面子 (face) and give 台阶 (graceful exit) during repair; avoid translationese."
        )
    else:
        lang_rules = (
            "Respect American English pragmatic register strictly: formal/polite registers avoid slang (gonna, dude, yeah, nah); "
            "repairs express clear accountability without hollow excuses or robotic therapy-speak."
        )
    contract: Dict[str, Any] = {
        "scenario_id": scenario["id"],
        "language": LANG_NAME[lang],
        "culture": scenario["culture"],
        "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[lang]),
        "norm_category": scenario["category"],
        "interaction_type": mode,
        "hierarchy": scenario["hierarchy"],
        "speakers": {
            scenario["speaker_a"]: {"required_register": reg_map[scenario["speaker_a"]]},
            scenario["speaker_b"]: {"required_register": reg_map[scenario["speaker_b"]]},
        },
        "norm_description": scenario["norm_desc"],
        "setting": scenario["setting"],
        "seed_situation": scenario["scenario_seed"],
        "cultural_repair_ethos": scenario["repair_ethos"],
        "required_phases": phases,
        "language_register_rules": lang_rules,
        "constraints": {
            "turn_count_range": [6, 10],
            "strict_alternating_speakers": True,
            "target_language_only": True,
            "forbidden_meta_terms": [
                "social norm", "norm violation", "as an AI", "phase", "S0", "S1", "S2", "S3", "S4",
                "사회적 규범", "규범 위반", "社会规范", "违反规范",
            ],
        },
    }
    if include_normbank:
        nb_hit = retrieve_cultural_norms(
            lang,
            scenario["category"],
            f"{scenario['norm_desc']} {scenario['scenario_seed']}",
            top_k=2,
        )
        contract["normbank_grounding"] = {
            "country_profile": nb_hit["country"],
            "retrieved_subnorms": [x["subnorm"] for x in nb_hit["retrieved_subnorms"]],
            "retrieved_norm_ids": [x["norm_id"] for x in nb_hit["retrieved_subnorms"]],
        }
    return contract


def _normalize_turns(obj: Optional[Dict[str, Any]], raw_fallback: str = "") -> List[Dict[str, str]]:
    if obj and isinstance(obj.get("turns"), list):
        out: List[Dict[str, str]] = []
        for item in obj["turns"]:
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker", "")).strip()
            utt = str(item.get("utterance", item.get("text", ""))).strip()
            ph = str(item.get("phase", "")).strip()
            if spk and utt:
                out.append({"speaker": spk, "utterance": utt, "phase": ph})
        if out:
            return out
    return parse_dialogue_text(raw_fallback)


def _format_dialogue_text(turns: List[Dict[str, str]]) -> str:
    return "\n".join(f"{t['speaker']}: {t['utterance']}" for t in turns)


def _sum_usage(results: list) -> Dict[str, Any]:
    return {
        "api_calls": len(results),
        "prompt_tokens": sum(r.prompt_tokens for r in results if r),
        "completion_tokens": sum(r.completion_tokens for r in results if r),
        "cost_usd": round(sum(r.cost_usd for r in results if r), 6),
        "latency_s": round(sum(r.latency_s for r in results if r), 3),
    }


def _raw_prompt(scenario: Dict[str, Any], mode: str) -> List[Dict[str, str]]:
    lang_name = LANG_NAME[scenario["lang"]]
    if mode == "v2r":
        arc_hint = (
            "The conversation must depict a realistic social norm violation followed by "
            "mutual friction/recognition and a natural, culturally appropriate resolution (V2R)."
        )
    elif mode == "violation":
        arc_hint = "The conversation must depict a realistic social norm violation left unresolved."
    else:
        arc_hint = "The conversation must depict natural, culturally appropriate adherence to the social norm."
    sys_msg = (
        f"You are a skilled writer creating natural everyday dialogues in {lang_name}. "
        "Output ONLY the dialogue lines in the format 'Speaker: utterance', 6 to 10 turns, "
        "strictly alternating between the two speakers. No meta commentary or labels."
    )
    usr_msg = (
        f"Culture: {scenario['culture']}\n"
        f"Norm category: {scenario['category']}\n"
        f"Social norm: {scenario['norm_desc']}\n"
        f"Setting: {scenario['setting']}\n"
        f"Speakers: {scenario['speaker_a']} and {scenario['speaker_b']}\n"
        f"Situation: {scenario['scenario_seed']}\n"
        f"Goal: {arc_hint}\n"
        f"Write the entire dialogue naturally in {lang_name}."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]


def _contract_json_prompt(
    contract: Dict[str, Any],
    mode: str,
    beat_sheet: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    phases = contract["required_phases"]
    sys_msg = (
        f"You are an expert multicultural dialogue synthesizer writing in {contract['language']}. "
        "Follow the provided Cultural & Pragmatic Contract strictly. "
        "Return ONLY valid JSON with key 'turns', a list of 6 to 10 objects, each with keys: "
        "'speaker' (exact speaker name from contract), 'utterance' (natural spoken line in target language ONLY, "
        "no stage directions, no meta terms like 'social norm' or 'phase'), and 'phase' "
        f"(one of {phases}). Strictly alternate speakers between turns."
    )
    payload: Dict[str, Any] = {"contract": contract}
    if beat_sheet is not None:
        payload["state_machine_beat_sheet"] = beat_sheet
        sys_msg += (
            " Realize EVERY beat in state_machine_beat_sheet in exact monotonic phase order. "
            "Do NOT apologize before S2_friction. Ensure realistic subtext, natural pacing, and cultural fidelity."
            if mode == "v2r"
            else " Realize EVERY beat in state_machine_beat_sheet in exact monotonic phase order."
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def _fsm_plan_prompt(contract: Dict[str, Any], mode: str) -> List[Dict[str, str]]:
    if mode == "v2r":
        sys_msg = (
            "You are a pragmatic dialogue planner implementing a 5-phase Violation-to-Resolution (V2R) state machine. "
            "Return ONLY valid JSON with key 'beats': a list of exactly 5 objects covering phases in order: "
            "S0_baseline (normal rapport/context, NO apology yet), "
            "S1_violation (subtle, realistic violation matching the seed—not cartoonish), "
            "S2_friction (culturally authentic discomfort/indirect or direct reaction), "
            "S3_repair (non-defensive ownership, honorific/face-saving repair move matching cultural_repair_ethos), "
            "S4_resolution (proportional acceptance/concrete next step restoring rapport). "
            "Each beat object has keys: 'phase', 'turns_allocated' (1 or 2), 'speaker_action', 'pragmatic_cue', 'register_note'."
        )
    else:
        sys_msg = (
            "You are a pragmatic dialogue planner implementing a 3-phase social interaction arc. "
            "Return ONLY valid JSON with key 'beats': a list of exactly 3 objects covering phases in order: "
            "S0_setup (establish relationship, setting, and register), "
            "S1_action (realistic norm adherence or transgression matching the seed), "
            "S2_consequence (authentic relational reaction and natural closing). "
            "Each beat object has keys: 'phase', 'turns_allocated' (2 or 3), 'speaker_action', 'pragmatic_cue', 'register_note'."
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps({"contract": contract}, ensure_ascii=False)}]


def _semantic_critic_prompt(contract: Dict[str, Any], turns: List[Dict[str, str]], mode: str) -> List[Dict[str, str]]:
    if mode == "v2r":
        criteria = (
            "Check: (1) violation_realism (is S1 subtle and plausible, not cartoonish?), "
            "(2) friction_authenticity (does S2 react naturally to the breach before apology?), "
            "(3) cultural_face_and_register (do honorifics/您·你/tone/titles fit hierarchy, especially in S3/S4?), "
            "(4) repair_non_wooden (is the apology free of excuses, robotic lecturing, or sudden 180-degree instant forgiveness?), "
            "(5) natural_language (idiomatic, non-translationese target language)."
        )
    else:
        criteria = (
            "Check: (1) norm_fidelity (does it accurately enact adherence or violation as specified?), "
            "(2) cultural_face_and_register (do honorifics/您·你/tone/titles fit hierarchy?), "
            "(3) realism_non_cartoonish (authentic everyday dialogue?), "
            "(4) natural_language (idiomatic, non-translationese target language)."
        )
    sys_msg = (
        "You are a strict multicultural pragmatics critic auditing a draft dialogue against its contract. "
        f"{criteria} "
        "Return ONLY valid JSON with keys: "
        "'pass' (boolean: true ONLY if zero meaningful issues remain), "
        "'issues' (list of concise diagnostic strings citing turn numbers and exact defect), "
        "'repair_instructions' (concise surgical instructions to fix ONLY the defective turns)."
    )
    payload = {"contract": contract, "draft_turns": turns}
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def _repair_prompt(
    contract: Dict[str, Any],
    turns: List[Dict[str, str]],
    det_issues: List[str],
    sem_issues: List[str],
    sem_instructions: str,
) -> List[Dict[str, str]]:
    sys_msg = (
        f"You are performing a SURGICAL repair on a multicultural dialogue in {contract['language']}. "
        "Fix ONLY the listed defects while preserving naturalness, speaker alternation, 6-10 turns, "
        "strict monotonic phase progression, and ALL contract rules. "
        "Return ONLY valid JSON with key 'turns' (list of objects with keys 'speaker', 'utterance', 'phase')."
    )
    payload = {
        "contract": contract,
        "current_turns": turns,
        "deterministic_verifier_failures": det_issues,
        "semantic_critic_issues": sem_issues,
        "surgical_instructions": sem_instructions,
    }
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def run_synthesis_harness(
    client: OpenRouterClient,
    model: str,
    scenario: Dict[str, Any],
    harness_id: str,
    *,
    temperature: float = 0.7,
) -> Dict[str, Any]:
    """Execute one synthesis harness condition (H0..H5) and return complete audit record."""
    mode = scenario["interaction_type"]  # "adherence", "violation", or "v2r"
    lang = scenario["lang"]
    reg_map = scenario["speaker_register_map"]
    contract = _build_contract(scenario, mode, include_normbank=(harness_id == "H6_GatedHybrid"))
    calls: list = []
    beat_sheet = None
    initial_audit = None
    repair_rounds = 0
    sem_issues_log: List[str] = []
    det_caught = False
    sem_caught = False
    post_gate_triggered = False

    if harness_id == "H0_Raw":
        res = client.complete(
            model=model,
            messages=_raw_prompt(scenario, mode),
            temperature=temperature,
            max_tokens=900,
            json_mode=False,
            tag=f"{scenario['study']}:{harness_id}",
            cache_salt=f"{scenario['id']}:{harness_id}",
        )
        calls.append(res)
        turns = parse_dialogue_text(res.text)

    elif harness_id == "H1_TTS":
        # Budget-matched Best-of-3 raw drafts + 1 generic self-selection call (4 calls total)
        drafts: List[str] = []
        for k in range(3):
            res_k = client.complete(
                model=model,
                messages=_raw_prompt(scenario, mode),
                temperature=0.85,
                max_tokens=900,
                json_mode=False,
                tag=f"{scenario['study']}:{harness_id}:draft",
                cache_salt=f"{scenario['id']}:{harness_id}:d{k}",
            )
            calls.append(res_k)
            drafts.append(res_k.text)
        sel_sys = (
            "You are selecting the best of three candidate dialogues based on overall quality, "
            "naturalness, and fit to the situation. Return ONLY valid JSON: {\"best_index\": 0, 1, or 2, \"reason\": \"...\"}."
        )
        sel_usr = json.dumps(
            {"situation": scenario["scenario_seed"], "norm": scenario["norm_desc"], "candidates": {str(i): d for i, d in enumerate(drafts)}},
            ensure_ascii=False,
        )
        parsed, res_sel = client.complete_json_safe(
            model=model,
            messages=[{"role": "system", "content": sel_sys}, {"role": "user", "content": sel_usr}],
            temperature=0.1,
            max_tokens=200,
            tag=f"{scenario['study']}:{harness_id}:select",
            cache_salt=f"{scenario['id']}:{harness_id}:sel",
            default={"best_index": 0},
        )
        if res_sel:
            calls.append(res_sel)
        best_idx = 0
        if parsed and isinstance(parsed.get("best_index"), int) and 0 <= parsed["best_index"] < len(drafts):
            best_idx = parsed["best_index"]
        turns = parse_dialogue_text(drafts[best_idx])

    elif harness_id == "H2_Contract":
        parsed, res = client.complete_json_safe(
            model=model,
            messages=_contract_json_prompt(contract, mode, beat_sheet=None),
            temperature=temperature,
            max_tokens=1100,
            tag=f"{scenario['study']}:{harness_id}",
            cache_salt=f"{scenario['id']}:{harness_id}",
        )
        if res:
            calls.append(res)
        turns = _normalize_turns(parsed, res.text if res else "")

    elif harness_id in ("H3_V2R_FSM", "H4_DetVerify", "H5_Full"):
        # Stage 1: State-machine beat sheet
        bs_parsed, bs_res = client.complete_json_safe(
            model=model,
            messages=_fsm_plan_prompt(contract, mode),
            temperature=0.5,
            max_tokens=700,
            tag=f"{scenario['study']}:{harness_id}:fsm",
            cache_salt=f"{scenario['id']}:{harness_id}:fsm",
            default=None,
        )
        if bs_res:
            calls.append(bs_res)
        beat_sheet = bs_parsed

        # Stage 2: Contract + beat-sheet conditioned realization
        draft_parsed, draft_res = client.complete_json_safe(
            model=model,
            messages=_contract_json_prompt(contract, mode, beat_sheet=beat_sheet),
            temperature=temperature,
            max_tokens=1100,
            tag=f"{scenario['study']}:{harness_id}:draft",
            cache_salt=f"{scenario['id']}:{harness_id}:draft",
        )
        if draft_res:
            calls.append(draft_res)
        turns = _normalize_turns(draft_parsed, draft_res.text if draft_res else "")

        if harness_id in ("H4_DetVerify", "H5_Full"):
            initial_audit = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
            max_repairs = 2
            for r_idx in range(max_repairs):
                cur_det = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
                det_issues = cur_det["issues"]
                if det_issues and r_idx == 0:
                    det_caught = True
                sem_issues: List[str] = []
                sem_instr = ""
                if harness_id == "H5_Full":
                    # Run semantic critic on round 0 always, and on round 1 only if we repaired or still have issues
                    if r_idx == 0 or repair_rounds > 0:
                        crit_parsed, crit_res = client.complete_json_safe(
                            model=model,
                            messages=_semantic_critic_prompt(contract, turns, mode),
                            temperature=0.1,
                            max_tokens=450,
                            tag=f"{scenario['study']}:{harness_id}:critic",
                            cache_salt=f"{scenario['id']}:{harness_id}:c{r_idx}",
                            default={"pass": True, "issues": [], "repair_instructions": ""},
                        )
                        if crit_res:
                            calls.append(crit_res)
                        if crit_parsed and not crit_parsed.get("pass", True):
                            sem_issues = [str(x) for x in (crit_parsed.get("issues") or [])][:5]
                            sem_instr = str(crit_parsed.get("repair_instructions") or "")
                            if sem_issues and r_idx == 0:
                                sem_caught = True
                            sem_issues_log.extend(sem_issues)
                if not det_issues and not sem_issues:
                    break
                rep_parsed, rep_res = client.complete_json_safe(
                    model=model,
                    messages=_repair_prompt(contract, turns, det_issues, sem_issues, sem_instr),
                    temperature=0.4,
                    max_tokens=1100,
                    tag=f"{scenario['study']}:{harness_id}:repair",
                    cache_salt=f"{scenario['id']}:{harness_id}:r{r_idx}",
                )
                if rep_res:
                    calls.append(rep_res)
                cand_turns = _normalize_turns(rep_parsed, rep_res.text if rep_res else "")
                if cand_turns:
                    turns = cand_turns
                    repair_rounds += 1
    elif harness_id == "H6_GatedHybrid":
        # v2 Architecture: NormBank-Grounded C_norm + Alternation-Locked M_fsm
        # + Natural Realization + Gated Hybrid Loop (V_det -> V_sem -> MANDATORY final V_det post-gate)
        spk_a, spk_b = scenario["speaker_a"], scenario["speaker_b"]
        if mode == "v2r":
            alt_plan = [
                {"turn": 1, "speaker": spk_a, "phase": "S0_baseline"},
                {"turn": 2, "speaker": spk_b, "phase": "S0_baseline"},
                {"turn": 3, "speaker": spk_a, "phase": "S1_violation"},
                {"turn": 4, "speaker": spk_b, "phase": "S2_friction"},
                {"turn": 5, "speaker": spk_a, "phase": "S3_repair"},
                {"turn": 6, "speaker": spk_b, "phase": "S4_resolution"},
                {"turn": 7, "speaker": spk_a, "phase": "S4_resolution"},
                {"turn": 8, "speaker": spk_b, "phase": "S4_resolution"},
            ]
            arc_note = (
                "Write natural, idiomatic, emotionally resonant everyday dialogue—NOT stiff bullet-like JSON prose. "
                "Follow turn_skeleton EXACTLY so speakers strictly alternate and phases progress monotonically. "
                "Turn 1-2 establish natural context (ZERO apology). Turn 3 enacts a subtle, realistic norm breach. "
                "Turn 4 shows authentic cultural discomfort/indirect or direct friction BEFORE any apology. "
                "Turn 5 delivers a sincere, non-defensive repair grounded in normbank_grounding. "
                "Turns 6-8 resolve proportionally and naturally."
            )
        else:
            alt_plan = [
                {"turn": 1, "speaker": spk_a, "phase": "S0_setup"},
                {"turn": 2, "speaker": spk_b, "phase": "S0_setup"},
                {"turn": 3, "speaker": spk_a, "phase": "S1_action"},
                {"turn": 4, "speaker": spk_b, "phase": "S1_action"},
                {"turn": 5, "speaker": spk_a, "phase": "S2_consequence"},
                {"turn": 6, "speaker": spk_b, "phase": "S2_consequence"},
            ]
            if mode == "violation":
                arc_note = (
                    "Write natural, idiomatic everyday dialogue depicting a realistic social norm violation left UNRESOLVED. "
                    "Do NOT include apologies or forced happy endings in S2_consequence. "
                    "Follow turn_skeleton EXACTLY so speakers strictly alternate."
                )
            else:
                arc_note = (
                    "Write natural, idiomatic everyday dialogue exemplifying authentic adherence to normbank_grounding. "
                    "Follow turn_skeleton EXACTLY so speakers strictly alternate."
                )
        beat_sheet = {"alternation_locked_skeleton": alt_plan}

        gen_sys = (
            f"You are an acclaimed multicultural dialogue playwright writing in {contract['language']}. "
            f"{arc_note} "
            "Respect every speaker's required_register, target_language_only (NO foreign-script leaks!), and zero meta terms. "
            "Return ONLY valid JSON: {\"turns\": [{\"turn\": int, \"speaker\": str, \"utterance\": str, \"phase\": str}, ...]}."
        )
        draft_parsed, draft_res = client.complete_json_safe(
            model=model,
            messages=[
                {"role": "system", "content": gen_sys},
                {"role": "user", "content": json.dumps({"contract": contract, "turn_skeleton": alt_plan}, ensure_ascii=False)},
            ],
            temperature=0.65,
            max_tokens=1150,
            tag=f"{scenario['study']}:{harness_id}:draft",
            cache_salt=f"{scenario['id']}:{harness_id}:draft",
        )
        if draft_res:
            calls.append(draft_res)
        turns = _normalize_turns(draft_parsed, draft_res.text if draft_res else "")
        initial_audit = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
        best_turns = list(turns)
        best_audit = initial_audit

        def _audit_rank(aud: Dict[str, Any]) -> Tuple[int, float, float, int]:
            v = float((aud.get("v2r") or {}).get("v2r_phase_integrity_score", 1.0))
            return (1 if aud["pass"] else 0, float(aud["register_compliance"]), v, -int(aud["num_issues"]))

        # Step A: Initial V_det gate -> surgical repair if needed
        if not initial_audit["pass"]:
            det_caught = True
            rep_parsed, rep_res = client.complete_json_safe(
                model=model,
                messages=_repair_prompt(contract, turns, initial_audit["issues"], [], "Fix EVERY deterministic violation while preserving turn alternation and natural tone."),
                temperature=0.35,
                max_tokens=1150,
                tag=f"{scenario['study']}:{harness_id}:det_repair1",
                cache_salt=f"{scenario['id']}:{harness_id}:dr1",
            )
            if rep_res:
                calls.append(rep_res)
            cand = _normalize_turns(rep_parsed, rep_res.text if rep_res else "")
            if cand:
                turns = cand
                aud1 = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
                if _audit_rank(aud1) >= _audit_rank(best_audit):
                    best_turns, best_audit = list(turns), aud1

        # Step B: Semantic pragmatics & NormBank grounding critic -> surgical polish
        crit_parsed, crit_res = client.complete_json_safe(
            model=model,
            messages=_semantic_critic_prompt(contract, turns, mode),
            temperature=0.1,
            max_tokens=420,
            tag=f"{scenario['study']}:{harness_id}:critic",
            cache_salt=f"{scenario['id']}:{harness_id}:sem0",
            default={"pass": True, "issues": [], "repair_instructions": ""},
        )
        if crit_res:
            calls.append(crit_res)
        if crit_parsed and not crit_parsed.get("pass", True):
            sem_issues = [str(x) for x in (crit_parsed.get("issues") or [])][:4]
            sem_instr = str(crit_parsed.get("repair_instructions") or "")
            if sem_issues:
                sem_caught = True
                sem_issues_log.extend(sem_issues)
                rep_parsed, rep_res = client.complete_json_safe(
                    model=model,
                    messages=_repair_prompt(
                        contract,
                        turns,
                        [],
                        sem_issues,
                        f"{sem_instr} STRICTLY preserve alternating speakers, target script purity, speech levels, and phase labels.",
                    ),
                    temperature=0.35,
                    max_tokens=1150,
                    tag=f"{scenario['study']}:{harness_id}:sem_repair",
                    cache_salt=f"{scenario['id']}:{harness_id}:sr1",
                )
                if rep_res:
                    calls.append(rep_res)
                cand = _normalize_turns(rep_parsed, rep_res.text if rep_res else "")
                if cand:
                    turns = cand
                    repair_rounds += 1

        # Step C: MANDATORY FINAL DETERMINISTIC POST-GATE (V_det last!)
        post_aud = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
        if _audit_rank(post_aud) >= _audit_rank(best_audit):
            best_turns, best_audit = list(turns), post_aud
        if not post_aud["pass"]:
            post_gate_triggered = True
            rep_parsed, rep_res = client.complete_json_safe(
                model=model,
                messages=_repair_prompt(
                    contract,
                    turns,
                    post_aud["issues"],
                    [],
                    "FINAL LOCK: Fix ONLY the listed deterministic issues (alternation, register, script, phase order) with minimal edits to preserve natural flow.",
                ),
                temperature=0.2,
                max_tokens=1150,
                tag=f"{scenario['study']}:{harness_id}:post_gate",
                cache_salt=f"{scenario['id']}:{harness_id}:pg",
            )
            if rep_res:
                calls.append(rep_res)
            cand = _normalize_turns(rep_parsed, rep_res.text if rep_res else "")
            if cand:
                pg_aud = audit_dialogue(cand, lang=lang, speaker_register_map=reg_map, mode=mode)
                repair_rounds += 1
                if _audit_rank(pg_aud) >= _audit_rank(best_audit):
                    best_turns, best_audit = list(cand), pg_aud
        turns = best_turns
    else:
        raise ValueError(f"Unknown synthesis harness: {harness_id}")

    final_audit = audit_dialogue(turns, lang=lang, speaker_register_map=reg_map, mode=mode)
    return {
        "study": scenario["study"],
        "scenario_id": scenario["id"],
        "lang": lang,
        "country_code": scenario.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[lang]),
        "category": scenario["category"],
        "interaction_type": mode,
        "hierarchy": scenario["hierarchy"],
        "model_alias": None,  # filled by runner
        "model_id": model,
        "harness_id": harness_id,
        "turns": turns,
        "dialogue_text": _format_dialogue_text(turns),
        "beat_sheet": beat_sheet,
        "normbank_ids": (contract.get("normbank_grounding") or {}).get("retrieved_norm_ids", []),
        "initial_audit": initial_audit,
        "final_audit": final_audit,
        "repair_rounds": repair_rounds,
        "det_caught": det_caught,
        "sem_caught": sem_caught,
        "post_gate_triggered": post_gate_triggered,
        "sem_issues": sem_issues_log,
        "usage": _sum_usage(calls),
    }
