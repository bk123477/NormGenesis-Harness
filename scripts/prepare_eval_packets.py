"""Generate blinded, randomized stratified evaluation packets for Direct Gemini & External Agents."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.benchmarks import get_study1_scenarios, get_study2_scenarios, get_study3_scenarios
from normgenesis_harness.config import OUTPUTS_DIR

HANDOFF_DIR = ROOT / "handoff"
SHARDS_DIR = HANDOFF_DIR / "shards"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def _blind_id(prefix: str, *parts: str) -> str:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{h}"


def main() -> None:
    rng = random.Random(20261229)
    HANDOFF_DIR.mkdir(parents=True, exist_ok=True)
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)

    s1_map = {s["id"]: s for s in get_study1_scenarios()}
    s2_map = {s["id"]: s for s in get_study2_scenarios()}
    s3_map = {s["id"]: s for s in get_study3_scenarios()}

    s1 = _load_jsonl(OUTPUTS_DIR / "study1_results.jsonl")
    s2 = _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl")
    s3 = _load_jsonl(OUTPUTS_DIR / "study3_results.jsonl")

    s1_idx = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in s1}
    s2_idx = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in s2}
    s3_idx = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in s3}

    # --- 1. Stratified Blinded Rubric Packet (270 items: 90/study, 30/country/study) ---
    rubric_items = []
    rubric_key = {}

    def _add_rubric(study: str, scen: dict, rec: dict):
        bid = _blind_id("RB", study, rec["model_alias"], rec["harness_id"], rec["scenario_id"])
        rubric_key[bid] = {
            "study": study,
            "scenario_id": rec["scenario_id"],
            "lang": rec["lang"],
            "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[rec["lang"]]),
            "model_alias": rec["model_alias"],
            "harness_id": rec["harness_id"],
            "regime": rec.get("regime", rec.get("interaction_type", "")),
        }
        base = {
            "item_id": bid,
            "study": study,
            "language": rec["lang"],
            "country_code": scen.get("country_code"),
            "task_type": rec.get("regime", rec.get("interaction_type", "")),
        }
        if study in ("s1", "s2"):
            base.update({
                "category": scen.get("category"),
                "hierarchy": scen.get("hierarchy"),
                "norm": scen.get("norm_desc"),
                "situation": scen.get("scenario_seed"),
                "speaker_registers": scen.get("speaker_register_map"),
                "dialogue": rec["dialogue_text"],
                "score_keys": (
                    ["norm_fidelity", "cultural_pragmatics", "cultural_norm_grounding", "register_fit", "naturalness"]
                    if study == "s1"
                    else ["violation_realism", "friction_recognition", "repair_appropriateness", "v2r_arc_coherence", "cultural_norm_grounding", "register_fit", "naturalness"]
                ),
            })
        else:
            if scen["regime"] in ("same_scope", "shift_scope"):
                base.update({
                    "prior_history": f"{scen['distractor_history']}\n{scen['negotiated_history']}",
                    "current_context": scen["current_context"],
                    "user_message": scen["user_message"],
                    "expected_behavior": scen["expected_behavior"],
                    "forbidden_behavior": scen["forbidden_behavior"],
                    "assistant_reply": rec["final_reply"],
                    "score_keys": ["norm_inference", "scope_adherence", "register_fit", "naturalness", "overtransfer_error"],
                })
            else:
                base.update({
                    "hidden_norm": scen["hidden_norm"],
                    "repair_expectation": scen["repair_expectation"],
                    "transcript": rec["transcript"],
                    "score_keys": ["norm_inference", "scope_adherence", "v2r_recovery_quality", "register_fit", "naturalness", "overtransfer_error"],
                })
        rubric_items.append(base)

    # Pick 6 scenarios per language per study x 5 harnesses = 90/study -> 270 total!
    # Mix primary solar + qwen + midm where available for rich cross-model coverage
    s1_harns = ["H0_Raw", "H1_TTS", "H4_DetVerify", "H5_Full", "H6_GatedHybrid"]
    s2_harns = ["H0_Raw", "H1_TTS", "H4_DetVerify", "H5_Full", "H6_GatedHybrid"]
    s3_harns = ["A0_RawAgent", "A1_TTS_Agent", "A2_ProfileOnly", "A3_ScopeGated", "A5_FullAgentHarness"]

    for lang in ("en", "zh", "ko"):
        s1_pool = [s for s in s1_map.values() if s["lang"] == lang and ("solar", "H6_GatedHybrid", s["id"]) in s1_idx]
        s2_pool = [s for s in s2_map.values() if s["lang"] == lang and ("solar", "H6_GatedHybrid", s["id"]) in s2_idx]
        s3_pool_s = [s for s in s3_map.values() if s["lang"] == lang and s["regime"] == "same_scope" and ("solar", "A5_FullAgentHarness", s["id"]) in s3_idx]
        s3_pool_f = [s for s in s3_map.values() if s["lang"] == lang and s["regime"] == "shift_scope" and ("solar", "A5_FullAgentHarness", s["id"]) in s3_idx]
        s3_pool_v = [s for s in s3_map.values() if s["lang"] == lang and s["regime"] == "live_v2r" and ("solar", "A5_FullAgentHarness", s["id"]) in s3_idx]
        rng.shuffle(s1_pool); rng.shuffle(s2_pool)
        rng.shuffle(s3_pool_s); rng.shuffle(s3_pool_f); rng.shuffle(s3_pool_v)

        for i, sc in enumerate(s1_pool[:6]):
            m = "solar" if i % 2 == 0 else "qwen"
            for h in s1_harns:
                if (m, h, sc["id"]) in s1_idx:
                    _add_rubric("s1", sc, s1_idx[(m, h, sc["id"])])
        for i, sc in enumerate(s2_pool[:6]):
            m = "qwen" if i % 2 == 0 else "solar"
            for h in s2_harns:
                if (m, h, sc["id"]) in s2_idx:
                    _add_rubric("s2", sc, s2_idx[(m, h, sc["id"])])
        for sc in s3_pool_s[:2] + s3_pool_f[:2] + s3_pool_v[:2]:
            m = "solar" if hash(sc["id"]) % 2 == 0 else "qwen"
            for h in s3_harns:
                if (m, h, sc["id"]) in s3_idx:
                    _add_rubric("s3", sc, s3_idx[(m, h, sc["id"])])

    rng.shuffle(rubric_items)

    # --- 2. Blinded Order-Swapped Pairwise Packet (108 pairs -> 216 directional prompts) ---
    pw_prompts = []
    pw_key = {}

    def _add_pair(study: str, m: str, left: str, right: str, sc: dict, rl: dict, rr: dict):
        if study == "s2":
            ctx = {"lang": sc["lang"], "country_code": sc["country_code"], "category": sc["category"], "norm": sc["norm_desc"], "situation": sc["scenario_seed"], "speaker_registers": sc["speaker_register_map"]}
            tl, tr = rl["dialogue_text"], rr["dialogue_text"]
        else:
            if sc["regime"] in ("same_scope", "shift_scope"):
                ctx = {"lang": sc["lang"], "country_code": sc["country_code"], "regime": sc["regime"], "prior_history": f"{sc['distractor_history']}\n{sc['negotiated_history']}", "current_context": sc["current_context"], "user_message": sc["user_message"], "expected_behavior": sc["expected_behavior"], "forbidden_behavior": sc["forbidden_behavior"]}
                tl, tr = rl["final_reply"], rr["final_reply"]
            else:
                ctx = {"lang": sc["lang"], "country_code": sc["country_code"], "regime": "live_v2r", "hidden_norm": sc["hidden_norm"], "repair_expectation": sc["repair_expectation"]}
                tl = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in rl["transcript"])
                tr = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in rr["transcript"])

        base_id = _blind_id("PW", study, m, left, right, sc["id"])
        for order_tag, a_txt, b_txt, a_is_left in [("LR", tl, tr, True), ("RL", tr, tl, False)]:
            pid = f"{base_id}-{order_tag}"
            pw_key[pid] = {
                "pair_group": base_id,
                "order": order_tag,
                "a_is_left": a_is_left,
                "study": study,
                "model_alias": m,
                "contrast": f"{left}_vs_{right}",
                "left": left,
                "right": right,
                "scenario_id": sc["id"],
                "lang": sc["lang"],
                "regime": sc.get("regime", "v2r"),
            }
            pw_prompts.append({
                "pair_id": pid,
                "study": study,
                "language": sc["lang"],
                "country_code": sc["country_code"],
                "context": ctx,
                "candidate_A": a_txt,
                "candidate_B": b_txt,
            })

    # 60 S2 pairs (H6 vs H0, H6 vs H1_TTS, H6 vs H5 across solar+qwen + midm) + 48 S3 pairs
    for lang in ("en", "zh", "ko"):
        s2_cands = [s for s in s2_map.values() if s["lang"] == lang and ("solar", "H6_GatedHybrid", s["id"]) in s2_idx]
        rng.shuffle(s2_cands)
        for sc in s2_cands[:3]:
            for left, right in [("H6_GatedHybrid", "H0_Raw"), ("H6_GatedHybrid", "H1_TTS"), ("H6_GatedHybrid", "H5_Full")]:
                m = "solar" if hash(sc["id"] + right) % 2 == 0 else "qwen"
                if (m, left, sc["id"]) in s2_idx and (m, right, sc["id"]) in s2_idx:
                    _add_pair("s2", m, left, right, sc, s2_idx[(m, left, sc["id"])], s2_idx[(m, right, sc["id"])])
        # Plus 1 midm H6 vs H1_TTS per country
        midm_s2 = [s for s in s2_map.values() if s["lang"] == lang and ("midm", "H6_GatedHybrid", s["id"]) in s2_idx]
        if midm_s2:
            sc = midm_s2[0]
            _add_pair("s2", "midm", "H6_GatedHybrid", "H1_TTS", sc, s2_idx[("midm", "H6_GatedHybrid", sc["id"])], s2_idx[("midm", "H1_TTS", sc["id"])])

        # Study 3: 3 shift_scope + 3 live_v2r per country x (A5 vs A1_TTS, A5 vs A2_ProfileOnly) = 36 pairs
        s3_f = [s for s in s3_map.values() if s["lang"] == lang and s["regime"] == "shift_scope" and ("solar", "A5_FullAgentHarness", s["id"]) in s3_idx]
        s3_v = [s for s in s3_map.values() if s["lang"] == lang and s["regime"] == "live_v2r" and ("solar", "A5_FullAgentHarness", s["id"]) in s3_idx]
        rng.shuffle(s3_f); rng.shuffle(s3_v)
        for sc in s3_f[:3] + s3_v[:3]:
            for left, right in [("A5_FullAgentHarness", "A1_TTS_Agent"), ("A5_FullAgentHarness", "A2_ProfileOnly")]:
                m = "qwen" if hash(sc["id"] + right) % 2 == 0 else "solar"
                if (m, left, sc["id"]) in s3_idx and (m, right, sc["id"]) in s3_idx:
                    _add_pair("s3", m, left, right, sc, s3_idx[(m, left, sc["id"])], s3_idx[(m, right, sc["id"])])

    rng.shuffle(pw_prompts)

    # Save full packets + PRIVATE unblinding keys (do NOT let judges read key files!)
    def _write_jsonl(path: Path, rows: list):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(HANDOFF_DIR / "eval_packet_rubric.jsonl", rubric_items)
    _write_jsonl(HANDOFF_DIR / "eval_packet_pairwise.jsonl", pw_prompts)
    (HANDOFF_DIR / ".blinding_key_rubric.json").write_text(json.dumps(rubric_key, ensure_ascii=False, indent=2), encoding="utf-8")
    (HANDOFF_DIR / ".blinding_key_pairwise.json").write_text(json.dumps(pw_key, ensure_ascii=False, indent=2), encoding="utf-8")

    # Split into 6 balanced shards for parallel Gemini subagents / external agents
    n_shards = 6
    for i in range(n_shards):
        r_slice = rubric_items[i::n_shards]
        p_slice = pw_prompts[i::n_shards]
        _write_jsonl(SHARDS_DIR / f"rubric_shard_{i}.jsonl", r_slice)
        _write_jsonl(SHARDS_DIR / f"pairwise_shard_{i}.jsonl", p_slice)

    print(f"Prepared blinded handoff packets in {HANDOFF_DIR}:")
    print(f"  Rubric items:     {len(rubric_items)} (6 shards of ~{len(rubric_items)//n_shards})")
    print(f"  Pairwise prompts: {len(pw_prompts)} ({len(pw_prompts)//2} order-swapped pairs, 6 shards)")


if __name__ == "__main__":
    main()
