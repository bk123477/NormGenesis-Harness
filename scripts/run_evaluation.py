"""Run Tier-2 independent cross-family LLM evaluation (v2 ACL scale, budget-guarded).

Strategy:
- Judge A (nvidia/nemotron-3.5-lightning, ultra-cheap): ALL 7,218 rubric items + ALL order-swapped pairwise pairs.
- Judge B (anthropic/claude-haiku-5.5): ALL core/stratified rubric items (primary solar+qwen full 108 scenarios on anchor harnesses H0, H1, H4, H5, H6 / A0, A1, A2, A3, A5 + cross/midm anchor subset) + ALL key order-swapped pairwise pairs, strictly respecting $5.20 soft cap!
- Judge C (Direct Google Gemini via Antigravity subagents, $0 OpenRouter cost): handled by handoff packets + scripts/merge_external_judges.py.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from normgenesis_harness.benchmarks import (
    get_study1_scenarios,
    get_study2_scenarios,
    get_study3_scenarios,
)
from normgenesis_harness.client import BudgetLedger, OpenRouterClient
from normgenesis_harness.config import (
    CROSS_MODELS,
    JUDGE_MODELS,
    KOREAN_SOVEREIGN_MODEL,
    OUTPUTS_DIR,
    PRIMARY_MODELS,
)
from normgenesis_harness.evaluator import (
    judge_pairwise_order_swapped,
    judge_study1_rubric,
    judge_study2_rubric,
    judge_study3_rubric,
)

SOFT_CAP_USD = 5.15


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_rubrics(client: OpenRouterClient, ledger: BudgetLedger) -> None:
    s1_map = {s["id"]: s for s in get_study1_scenarios()}
    s2_map = {s["id"]: s for s in get_study2_scenarios()}
    s3_map = {s["id"]: s for s in get_study3_scenarios()}

    s1_recs = _load_jsonl(OUTPUTS_DIR / "study1_results.jsonl")
    s2_recs = _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl")
    s3_recs = _load_jsonl(OUTPUTS_DIR / "study3_results.jsonl")

    jobs = []
    # Nemotron: ALL 7,218 items (cheap, ~$0.30 total!)
    j_nemo = JUDGE_MODELS["nemotron"]
    for r in s1_recs:
        jobs.append(("s1", "nemotron", j_nemo, s1_map[r["scenario_id"]], r))
    for r in s2_recs:
        jobs.append(("s2", "nemotron", j_nemo, s2_map[r["scenario_id"]], r))
    for r in s3_recs:
        jobs.append(("s3", "nemotron", j_nemo, s3_map[r["scenario_id"]], r))

    # Haiku: ALL core 36/54/54 balanced scenarios across primary (solar+qwen) + midm + gemma/deepseek anchors (~2,750 rubrics, ~$0.40!)
    j_haiku = JUDGE_MODELS["haiku"]
    s1_core_ids = {s["id"] for s in get_study1_scenarios(include_ext=False)}
    s2_core_ids = {s["id"] for s in get_study2_scenarios(include_ext=False)}
    s3_core_ids = {s["id"] for s in get_study3_scenarios(include_ext=False)}

    for r in s1_recs:
        if r["scenario_id"] in s1_core_ids and (
            r["model_alias"] in PRIMARY_MODELS
            or r["model_alias"] == KOREAN_SOVEREIGN_MODEL
            or r["harness_id"] in ("H0_Raw", "H6_GatedHybrid")
        ):
            jobs.append(("s1", "haiku", j_haiku, s1_map[r["scenario_id"]], r))
    for r in s2_recs:
        if r["scenario_id"] in s2_core_ids and (
            r["model_alias"] in PRIMARY_MODELS
            or r["model_alias"] == KOREAN_SOVEREIGN_MODEL
            or r["harness_id"] in ("H0_Raw", "H6_GatedHybrid")
        ):
            jobs.append(("s2", "haiku", j_haiku, s2_map[r["scenario_id"]], r))
    for r in s3_recs:
        if r["scenario_id"] in s3_core_ids and (
            r["model_alias"] in PRIMARY_MODELS
            or r["model_alias"] == KOREAN_SOVEREIGN_MODEL
            or r["harness_id"] in ("A0_RawAgent", "A5_FullAgentHarness")
        ):
            jobs.append(("s3", "haiku", j_haiku, s3_map[r["scenario_id"]], r))

    print(f"Rubric Eval v2: {len(jobs)} judgments queued (Nemotron=full, Haiku=primary+midm+cross-core) | Spend: ${ledger.total_spend_usd():.4f}")
    t0 = time.monotonic()
    out_rows = []
    errors = 0

    def _exec(study: str, j_alias: str, j_model: str, scen: dict, rec: dict) -> dict:
        if ledger.total_spend_usd() >= SOFT_CAP_USD:
            raise RuntimeError("Soft cap reached for rubrics")
        if study == "s1":
            sc = judge_study1_rubric(client, j_model, scen, rec)
        elif study == "s2":
            sc = judge_study2_rubric(client, j_model, scen, rec)
        else:
            sc = judge_study3_rubric(client, j_model, scen, rec)
        return {
            "study": study,
            "judge": j_alias,
            "judge_model": j_model,
            "scenario_id": rec["scenario_id"],
            "lang": rec["lang"],
            "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[rec["lang"]]),
            "model_alias": rec["model_alias"],
            "harness_id": rec["harness_id"],
            "regime": rec.get("regime", rec.get("interaction_type", "")),
            "scores": sc,
        }

    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(_exec, *j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                out_rows.append(fut.result())
            except Exception as exc:
                errors += 1
                if errors <= 10:
                    print(f"  [ERR] rubric: {exc}")
            if done % 800 == 0 or done == len(jobs):
                print(
                    f"  Rubrics {done}/{len(jobs)} | err={errors} | spend=${ledger.total_spend_usd():.4f} | "
                    f"cache_hits={client.cache_hits} live={client.live_calls} | elapsed={time.monotonic()-t0:.1f}s"
                )

    out_path = OUTPUTS_DIR / "eval_rubrics.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(out_rows)} rubric judgments to {out_path}")


def run_pairwise(client: OpenRouterClient, ledger: BudgetLedger) -> None:
    s2_core = {s["id"]: s for s in get_study2_scenarios(include_ext=False)}
    s3_core = {s["id"]: s for s in get_study3_scenarios(include_ext=False)}
    s2_recs = _load_jsonl(OUTPUTS_DIR / "study2_results.jsonl")
    s3_recs = _load_jsonl(OUTPUTS_DIR / "study3_results.jsonl")

    s2_idx = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in s2_recs}
    s3_idx = {(r["model_alias"], r["harness_id"], r["scenario_id"]): r for r in s3_recs}

    jobs = []
    # Study 2 V2R key contrasts (core 54 balanced EN-US/ZH-CN/KO-KR scenarios)
    for m in PRIMARY_MODELS:
        contrasts = [
            ("H6_GatedHybrid", "H0_Raw"),
            ("H6_GatedHybrid", "H1_TTS"),
            ("H6_GatedHybrid", "H4_DetVerify"),
            ("H6_GatedHybrid", "H5_Full"),
        ]
        for left, right in contrasts:
            for sid, scen in s2_core.items():
                rl = s2_idx.get((m, left, sid)); rr = s2_idx.get((m, right, sid))
                if rl and rr:
                    jobs.append(("s2", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "nemotron", JUDGE_MODELS["nemotron"]))
                    if right in ("H0_Raw", "H1_TTS", "H5_Full"):
                        jobs.append(("s2", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "haiku", JUDGE_MODELS["haiku"]))
    for m in CROSS_MODELS + [KOREAN_SOVEREIGN_MODEL]:
        for left, right in [("H6_GatedHybrid", "H1_TTS"), ("H6_GatedHybrid", "H0_Raw")]:
            for sid, scen in s2_core.items():
                rl = s2_idx.get((m, left, sid)); rr = s2_idx.get((m, right, sid))
                if rl and rr:
                    jobs.append(("s2", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "nemotron", JUDGE_MODELS["nemotron"]))
                    if right == "H1_TTS" or m == KOREAN_SOVEREIGN_MODEL:
                        jobs.append(("s2", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "haiku", JUDGE_MODELS["haiku"]))

    # Study 3 Agent key contrasts (core 54 scenarios)
    for m in PRIMARY_MODELS:
        contrasts = [
            ("A5_FullAgentHarness", "A0_RawAgent"),
            ("A5_FullAgentHarness", "A1_TTS_Agent"),
            ("A5_FullAgentHarness", "A2_ProfileOnly"),
        ]
        for left, right in contrasts:
            for sid, scen in s3_core.items():
                rl = s3_idx.get((m, left, sid)); rr = s3_idx.get((m, right, sid))
                if rl and rr:
                    jobs.append(("s3", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "nemotron", JUDGE_MODELS["nemotron"]))
                    if right in ("A1_TTS_Agent", "A2_ProfileOnly"):
                        jobs.append(("s3", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, "haiku", JUDGE_MODELS["haiku"]))
    for m in [KOREAN_SOVEREIGN_MODEL]:
        for left, right in [("A5_FullAgentHarness", "A1_TTS_Agent"), ("A5_FullAgentHarness", "A2_ProfileOnly") if False else ("A5_FullAgentHarness", "A1_TTS_Agent")]:
            for sid, scen in s3_core.items():
                rl = s3_idx.get((m, left, sid)); rr = s3_idx.get((m, right, sid))
                if rl and rr:
                    for j_alias, j_model in JUDGE_MODELS.items():
                        jobs.append(("s3", m, f"{left}_vs_{right}", left, right, sid, scen, rl, rr, j_alias, j_model))

    print(f"Pairwise Order-Swapped Eval v2: {len(jobs)} pairs ({len(jobs)*2} directional votes) | Spend: ${ledger.total_spend_usd():.4f}")
    t0 = time.monotonic()
    out_rows = []
    errors = 0

    def _exec(job):
        if ledger.total_spend_usd() >= SOFT_CAP_USD:
            raise RuntimeError("Soft cap reached for pairwise")
        study, m, contrast, left, right, sid, scen, rl, rr, j_alias, j_model = job
        if study == "s2":
            ctx = {
                "lang": scen["lang"],
                "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scen["lang"]]),
                "category": scen["category"],
                "hierarchy": scen["hierarchy"],
                "norm": scen["norm_desc"],
                "situation": scen["scenario_seed"],
                "repair_ethos": scen["repair_ethos"],
                "speaker_registers": scen["speaker_register_map"],
            }
            c_l, c_r = rl["dialogue_text"], rr["dialogue_text"]
            label = "multicultural V2R dialogue quality"
        else:
            if scen["regime"] in ("same_scope", "shift_scope"):
                ctx = {
                    "lang": scen["lang"],
                    "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scen["lang"]]),
                    "regime": scen["regime"],
                    "prior_history": f"{scen['distractor_history']}\n{scen['negotiated_history']}",
                    "current_context": scen["current_context"],
                    "user_message": scen["user_message"],
                    "expected_behavior": scen["expected_behavior"],
                    "forbidden_behavior": scen["forbidden_behavior"],
                }
                c_l, c_r = rl["final_reply"], rr["final_reply"]
            else:
                ctx = {
                    "lang": scen["lang"],
                    "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scen["lang"]]),
                    "regime": "live_v2r",
                    "hidden_norm": scen["hidden_norm"],
                    "repair_expectation": scen["repair_expectation"],
                }
                c_l = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in rl["transcript"])
                c_r = "\n".join(f"{x['role'].upper()}: {x['text']}" for x in rr["transcript"])
            label = "socially adaptive conversational agent response quality"
        res = judge_pairwise_order_swapped(
            client,
            j_model,
            task_label=label,
            context_obj=ctx,
            cand_left=c_l,
            cand_right=c_r,
            cache_id=f"{study}:{m}:{contrast}:{sid}",
        )
        return {
            "study": study,
            "model_alias": m,
            "contrast": contrast,
            "left": left,
            "right": right,
            "scenario_id": sid,
            "lang": scen["lang"],
            "country_code": scen.get("country_code", {"en": "US", "zh": "CN", "ko": "KR"}[scen["lang"]]),
            "regime": scen.get("regime", "v2r"),
            "judge": j_alias,
            **res,
        }

    with ThreadPoolExecutor(max_workers=20) as ex:
        futs = [ex.submit(_exec, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                out_rows.append(fut.result())
            except Exception as exc:
                errors += 1
                if errors <= 10:
                    print(f"  [ERR] pairwise: {exc}")
            if done % 300 == 0 or done == len(jobs):
                print(
                    f"  Pairwise {done}/{len(jobs)} | err={errors} | spend=${ledger.total_spend_usd():.4f} | "
                    f"cache_hits={client.cache_hits} live={client.live_calls} | elapsed={time.monotonic()-t0:.1f}s"
                )

    out_path = OUTPUTS_DIR / "eval_pairwise.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(out_rows)} order-swapped pairwise results to {out_path}")


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    ledger = BudgetLedger()
    client = OpenRouterClient(ledger=ledger)
    if mode in ("all", "rubrics"):
        run_rubrics(client, ledger)
    if mode in ("all", "pairwise"):
        run_pairwise(client, ledger)
    print(f"EVAL v2 COMPLETE | Total spend: ${ledger.total_spend_usd():.4f} / ${ledger.max_budget_usd:.2f}")
    ledger.close()


if __name__ == "__main__":
    main()
