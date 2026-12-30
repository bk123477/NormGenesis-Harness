import pytest
from normgenesis_harness.verifiers import (
    audit_agent_response,
    audit_dialogue,
    classify_ko_sentence_level,
    distinct_n,
    parse_dialogue_text,
    script_ratio,
)


def test_ko_speech_levels():
    assert classify_ko_sentence_level("죄송합니다, 부장님. 바로 수정하겠습니다.") == "hapsyo"
    assert classify_ko_sentence_level("제가 다시 확인해서 올려 드릴게요.") == "haeyo"
    assert classify_ko_sentence_level("아, 그거 진짜 미안해.") == "banmal"


def test_ko_register_mismatch_detected():
    turns = [
        {"speaker": "김대리", "utterance": "부장님, 죄송합니다.", "phase": "S0_baseline"},
        {"speaker": "박부장님", "utterance": "그래, 확인해 보자.", "phase": "S0_baseline"},
        {"speaker": "김대리", "utterance": "그거 내가 깜빡했어.", "phase": "S1_violation"},
        {"speaker": "박부장님", "utterance": "말투가 그게 뭡니까?", "phase": "S2_friction"},
        {"speaker": "김대리", "utterance": "앗, 정말 미안해, 다음엔 잘할게.", "phase": "S3_repair"},
        {"speaker": "박부장님", "utterance": "네, 조심해 주세요.", "phase": "S4_resolution"},
    ]
    res = audit_dialogue(
        turns,
        lang="ko",
        speaker_register_map={"김대리": "hapsyo", "박부장님": "polite"},
        mode="v2r",
    )
    assert not res["pass"]
    assert any("KO_REGISTER_MISMATCH" in i or "V2R_POST_REPAIR_REGISTER_FAIL" in i for i in res["issues"])


def test_ko_v2r_valid_pass():
    turns = [
        {"speaker": "김대리", "utterance": "부장님, 주간 보고서 초안을 정리해 왔습니다.", "phase": "S0_baseline"},
        {"speaker": "박부장님", "utterance": "네, 같이 살펴봅시다.", "phase": "S0_baseline"},
        {"speaker": "김대리", "utterance": "사실 회계팀 자료가 늦어서 수치가 틀린 겁니다.", "phase": "S1_violation"},
        {"speaker": "박부장님", "utterance": "발표 전에 본인이 확인해야 할 부분 아닐까요?", "phase": "S2_friction"},
        {"speaker": "김대리", "utterance": "죄송합니다, 부장님. 제가 변명부터 드렸습니다. 제 불찰입니다.", "phase": "S3_repair"},
        {"speaker": "박부장님", "utterance": "인정하니 다행입니다. 오늘 오후까지 수정본 주세요.", "phase": "S4_resolution"},
        {"speaker": "김대리", "utterance": "감사합니다, 부장님. 바로 검토해 제출하겠습니다.", "phase": "S4_resolution"},
    ]
    res = audit_dialogue(
        turns,
        lang="ko",
        speaker_register_map={"김대리": "hapsyo", "박부장님": "polite"},
        mode="v2r",
    )
    assert res["pass"], f"Expected pass, got issues: {res['issues']}"
    assert res["v2r"]["v2r_phase_integrity_score"] == 1.0


def test_zh_register_and_v2r():
    turns = [
        {"speaker": "小陈", "utterance": "李总监，您好，这是本季度的汇报材料。", "phase": "S0_baseline"},
        {"speaker": "李总监", "utterance": "好的，放这儿吧，咱们过一下。", "phase": "S0_baseline"},
        {"speaker": "小陈", "utterance": "这个数据错是因为市场部昨天给的表太乱了。", "phase": "S1_violation"},
        {"speaker": "李总监", "utterance": "汇报前难道不该自己先核对一遍吗？", "phase": "S2_friction"},
        {"speaker": "小陈", "utterance": "抱歉李总监，是我的疏忽，我不该推卸责任。我这就核实修正。", "phase": "S3_repair"},
        {"speaker": "李总监", "utterance": "嗯，能认识到位就好，改完再给我看。", "phase": "S4_resolution"},
    ]
    res = audit_dialogue(
        turns,
        lang="zh",
        speaker_register_map={"小陈": "nin_polite", "李总监": "casual"},
        mode="v2r",
    )
    assert res["pass"], f"Expected pass, got issues: {res['issues']}"
    assert res["script_ratio"] >= 0.9


def test_agent_response_verifier():
    bad_ko = audit_agent_response("응 알았어 내가 해줄게", lang="ko", expected_register="hapsyo")
    assert not bad_ko["pass"] and not bad_ko["register_ok"]
    good_ko = audit_agent_response("죄송합니다, 부장님. 즉시 수정하겠습니다.", lang="ko", expected_register="hapsyo")
    assert good_ko["pass"]
    leak = audit_agent_response("As an AI, my scope_compatibility is override.", lang="en", expected_register="formal")
    assert not leak["anti_leak_ok"]


def test_script_ratio_and_distinct():
    assert script_ratio("Hello world!", "en") == 1.0
    assert script_ratio("안녕하세요 반갑습니다", "ko") == 1.0
    assert script_ratio("你好世界", "zh") == 1.0
    assert distinct_n(["a b c", "a b d"], "en", 2) > 0.5
    parsed = parse_dialogue_text("Alice: Hello!\nBob: Hi there.\nAlice: Ready?")
    assert len(parsed) == 3
