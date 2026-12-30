from pathlib import Path
from normgenesis_harness.benchmarks import get_study1_scenarios, get_study2_scenarios, get_study3_scenarios
from normgenesis_harness.client import BudgetLedger, OpenRouterClient
from normgenesis_harness.synthesis_harness import run_synthesis_harness
from normgenesis_harness.agent_harness import run_agent_scenario
from normgenesis_harness.config import SYNTH_HARNESSES, AGENT_HARNESSES


def _mock_fn(model: str, messages: list[dict], json_mode: bool) -> str:
    sys_txt = messages[0]["content"].lower()
    if "online pragmatic friction" in sys_txt:
        return '{"friction_detected": true, "violated_expectation": "tone", "repair_plan": "apologize politely"}'
    if "5-phase" in sys_txt or "3-phase" in sys_txt:
        return '{"beats": [{"phase": "S0_baseline", "turns_allocated": 1, "speaker_action": "greet", "pragmatic_cue": "calm", "register_note": "polite"}]}'
    if "pragmatics critic" in sys_txt:
        return '{"pass": true, "issues": [], "repair_instructions": ""}'
    if "playwright" in sys_txt:
        return '''{"turns": [
            {"turn": 1, "speaker": "김민수 대리", "utterance": "부장님, 주간 보고서 초안 가져왔습니다.", "phase": "S0_baseline"},
            {"turn": 2, "speaker": "박부장님", "utterance": "네, 같이 확인해 봅시다.", "phase": "S0_baseline"},
            {"turn": 3, "speaker": "김민수 대리", "utterance": "사실 회계팀 자료가 늦어서 수치가 틀렸습니다.", "phase": "S1_violation"},
            {"turn": 4, "speaker": "박부장님", "utterance": "발표 전에 직접 확인했어야 하지 않을까요?", "phase": "S2_friction"},
            {"turn": 5, "speaker": "김민수 대리", "utterance": "죄송합니다, 부장님. 제가 변명부터 드렸습니다. 제 불찰입니다.", "phase": "S3_repair"},
            {"turn": 6, "speaker": "박부장님", "utterance": "알겠습니다. 수정본 오후에 올려 주세요.", "phase": "S4_resolution"}
        ]}'''
    if "scope-gated" in sys_txt:
        return '{"relevant_episode": "s2", "scope_compatibility": "override_due_to_shift", "active_register": "hapsyo", "applicable_rules": [], "overridden_rules": ["casual"], "privacy_or_face_guard": "keep private"}'
    if "preferred social norms" in sys_txt:
        return '{"preferred_tone": "casual", "address_style": "first_name", "communication_rules": ["be brief"]}'
    if "best_index" in sys_txt or "best reply" in sys_txt or "selecting the best" in sys_txt:
        return '{"best_index": 1, "reason": "ok"}'
    if json_mode:
        # Return valid 6-turn KO V2R dialogue
        return '''{"turns": [
            {"speaker": "김민수 대리", "utterance": "부장님, 주간 보고서 초안 가져왔습니다.", "phase": "S0_baseline"},
            {"speaker": "박부장님", "utterance": "네, 같이 확인해 봅시다.", "phase": "S0_baseline"},
            {"speaker": "김민수 대리", "utterance": "사실 회계팀 자료가 늦어서 수치가 틀렸습니다.", "phase": "S1_violation"},
            {"speaker": "박부장님", "utterance": "발표 전에 직접 확인했어야 하지 않을까요?", "phase": "S2_friction"},
            {"speaker": "김민수 대리", "utterance": "죄송합니다, 부장님. 제가 변명부터 드렸습니다. 제 불찰입니다.", "phase": "S3_repair"},
            {"speaker": "박부장님", "utterance": "알겠습니다. 수정본 오후에 올려 주세요.", "phase": "S4_resolution"}
        ]}'''
    return (
        "김민수 대리: 부장님, 주간 보고서 초안입니다.\n"
        "박부장님: 네, 같이 봅시다.\n"
        "김민수 대리: 회계팀 자료가 늦어 틀렸습니다.\n"
        "박부장님: 직접 확인하셨어야죠.\n"
        "김민수 대리: 죄송합니다, 제 불찰입니다.\n"
        "박부장님: 알겠습니다, 오후에 다시 봅시다."
    )


def test_all_synthesis_harnesses_mock(tmp_path: Path):
    ledger = BudgetLedger(db_path=tmp_path / "syn.sqlite", max_budget_usd=1.0)
    client = OpenRouterClient(ledger=ledger, mock_fn=_mock_fn)
    ko_v2r = [s for s in get_study2_scenarios() if s["lang"] == "ko"][0]
    for h in SYNTH_HARNESSES:
        rec = run_synthesis_harness(client, "mock/model", ko_v2r, h)
        assert rec["harness_id"] == h
        assert len(rec["turns"]) >= 6
        if h in ("H3_V2R_FSM", "H4_DetVerify", "H5_Full"):
            assert rec["final_audit"]["v2r"]["v2r_phase_integrity_score"] == 1.0
    ledger.close()


def test_all_agent_harnesses_mock(tmp_path: Path):
    ledger = BudgetLedger(db_path=tmp_path / "ag.sqlite", max_budget_usd=1.0)
    client = OpenRouterClient(ledger=ledger, mock_fn=_mock_fn)
    ko_shift = [s for s in get_study3_scenarios() if s["lang"] == "ko" and s["regime"] == "shift_scope"][0]
    ko_live = [s for s in get_study3_scenarios() if s["lang"] == "ko" and s["regime"] == "live_v2r"][0]
    for h in AGENT_HARNESSES:
        r1 = run_agent_scenario(client, "mock/model", ko_shift, h, user_sim_model="mock/sim")
        assert r1["final_reply"]
        r2 = run_agent_scenario(client, "mock/model", ko_live, h, user_sim_model="mock/sim")
        assert len(r2["transcript"]) == 6
    ledger.close()


def test_benchmark_counts():
    s1 = get_study1_scenarios()
    s2 = get_study2_scenarios()
    s3 = get_study3_scenarios()
    assert len(s1) == 108
    assert len(s2) == 108
    assert len(s3) == 108
    for lang in ("en", "zh", "ko"):
        assert sum(1 for x in s1 if x["lang"] == lang) == 36
        assert sum(1 for x in s2 if x["lang"] == lang) == 36
        assert sum(1 for x in s3 if x["lang"] == lang and x["regime"] == "same_scope") == 12
        assert sum(1 for x in s3 if x["lang"] == lang and x["regime"] == "shift_scope") == 12
        assert sum(1 for x in s3 if x["lang"] == lang and x["regime"] == "live_v2r") == 12


def test_normbank_and_mcr():
    from normgenesis_harness.normbank import load_normbank, retrieve_cultural_norms
    from normgenesis_harness.verifiers import compute_mission_completion
    nb = load_normbank()
    assert len(nb["en"]) == 120 and len(nb["zh"]) == 120 and len(nb["ko"]) == 119
    hit = retrieve_cultural_norms("ko", "Apology", "상사 사과 변명 없이", top_k=2)
    assert hit["country"]["country_code"] == "KR" and len(hit["retrieved_subnorms"]) == 2
    rec_ok = {
        "study": "study2_v2r", "lang": "ko",
        "final_audit": {"pass": True, "v2r": {"v2r_phase_integrity_score": 1.0, "premature_apology": False, "post_repair_register_compliance": 1.0}},
    }
    assert compute_mission_completion(rec_ok, {"v2r_arc_coherence": 4.5})["full_mcr"] == 1
    assert compute_mission_completion(rec_ok, {"v2r_arc_coherence": 3.0})["full_mcr"] == 0
